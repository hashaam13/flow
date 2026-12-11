"""Shared helpers for Discrete Guidance Matching (DGM) on the fly-brain CNN DFM.

Run all scripts from your project root (/home/hmuhammad/flow) so that
`dna_model.py` (CNNModel) and `models.py` (WrappedModel) are importable.

Label conventions (same as your training script):
  * data labels y0      : argmax of the multi-hot label, 0-based      (classifier index)
  * DFM / "class" label : y0 + 1, with 0 reserved for the null class  (what you pass as `label`)
"""
import pickle

import numpy as np
import torch
import torch.nn.functional as F

from dna_model import CNNModel
from flow_matching.utils import ModelWrapper


# ----------------------------------------------------------------------------
# data
# ----------------------------------------------------------------------------
def load_split(data_path, split):
    """Return (x [N, L] long tokens, y0 [N] long 0-based class) for split in {train, valid, test}."""
    with open(data_path, "rb") as f:
        d = pickle.load(f)
    x = torch.from_numpy(np.asarray(d[f"{split}_data"])).argmax(-1).long()
    y0 = torch.from_numpy(np.asarray(d[f"y_{split}"])).argmax(-1).long()
    return x, y0


# ----------------------------------------------------------------------------
# models
# ----------------------------------------------------------------------------
def load_base_dfm(ckpt, device, vocab_size=4, hidden_dim=128, num_cnn_stacks=4, num_classes=81):
    model = CNNModel(
        vocab_size=vocab_size, hidden_dim=hidden_dim, num_cnn_stacks=num_cnn_stacks,
        p_dropout=0.0, num_classes=num_classes, cls_free_guidance=True,
    ).to(device)
    ck = torch.load(ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ck["model_state_dict"])
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def build_guidance_net(vocab_size=4, hidden_dim=128, num_cnn_stacks=4, p_dropout=0.1, num_classes=81):
    """Same CNN as the DFM, read as log h(token | x_t, t, y). Last conv is zero-initialised so h == 1 at start."""
    net = CNNModel(
        vocab_size=vocab_size, hidden_dim=hidden_dim, num_cnn_stacks=num_cnn_stacks,
        p_dropout=p_dropout, num_classes=num_classes, cls_free_guidance=True,
    )
    last = net.final_conv[-1]
    torch.nn.init.zeros_(last.weight)
    torch.nn.init.zeros_(last.bias)
    return net


def load_guidance_net(ckpt, device):
    ck = torch.load(ckpt, map_location=device, weights_only=False)
    a = ck["args"]
    net = build_guidance_net(
        vocab_size=4, hidden_dim=a["h_hidden"], num_cnn_stacks=a["h_stacks"],
        p_dropout=0.0, num_classes=a["num_classes"],
    ).to(device)
    net.load_state_dict(ck["model_state_dict"])
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return net, ck


def load_classifier(ckpt, device, hidden_dim=128, num_cnn_stacks=1, num_classes=81):
    """Clean-data CNN classifier (Lightning checkpoint, keys prefixed 'model.')."""
    clf = CNNModel(
        vocab_size=4, hidden_dim=hidden_dim, num_cnn_stacks=num_cnn_stacks,
        p_dropout=0.0, num_classes=num_classes, classifier=True, clean_data=True,
    ).to(device)
    ck = torch.load(ckpt, map_location=device, weights_only=False)
    sd = ck.get("state_dict", ck)
    sd = {(k[len("model."):] if k.startswith("model.") else k): v for k, v in sd.items()}
    clf.load_state_dict(sd)
    clf.eval()
    for p in clf.parameters():
        p.requires_grad_(False)
    return clf


@torch.no_grad()
def classifier_outputs(clf, x, device, bs=2048):
    """Return (logits [N, K], embeddings [N, d]) on CPU."""
    logits, embs = [], []
    for i in range(0, len(x), bs):
        xb = x[i:i + bs].to(device)
        lg, em = clf(xb, return_embedding=True)
        logits.append(lg.float().cpu())
        embs.append(em.float().cpu())
    return torch.cat(logits), torch.cat(embs)


def true_class_prob(logits, y0, T=1.0):
    return F.softmax(logits / T, dim=-1).gather(1, y0[:, None]).squeeze(1)


# ----------------------------------------------------------------------------
# guided model: q(z | x_t) ∝ h(z, x_t)^alpha * p_{1|t}(z | x_t, y)
# ----------------------------------------------------------------------------
class GuidedModel(ModelWrapper):
    """Drop-in replacement for WrappedModel in MixtureDiscreteEulerSolver.sample(..., label=y).

    alpha = 1 is the exact guidance of Theorem 1 for the gamma h was trained with.
    alpha = 0 recovers the plain conditional model. 0 < alpha < 1 is a heuristic interpolation
    (E[r^alpha] != E[r]^alpha), so only alpha = 1 should be reported as "exact".
    """

    def __init__(self, base, guide, alpha=1.0, logit_clip=10.0):
        super().__init__(base)
        self.guide = guide
        self.alpha = alpha
        self.logit_clip = logit_clip

    @torch.no_grad()
    def forward(self, x, t, label, **kwargs):
        p = torch.softmax(self.model(x, t, cls=label).float(), dim=-1)
        if self.alpha == 0:
            return p
        f = self.guide(x, t, cls=label).float().clamp(-self.logit_clip, self.logit_clip)
        q = p * torch.exp(self.alpha * f)
        return q / q.sum(dim=-1, keepdim=True)


# ----------------------------------------------------------------------------
# Frechet distance
# ----------------------------------------------------------------------------
def fbd_legacy(real_embs, gen_embs, eps=1e-6):
    """Exactly the function in your original FBD script (symmetrises Sigma1 @ Sigma2, which biases FBD upward).
    Use this column when comparing against the numbers already in your tables."""
    def sqrtm_torch(mat):
        mat = (mat + mat.T) / 2
        eigvals, eigvecs = torch.linalg.eigh(mat)
        eigvals = torch.clamp(eigvals, min=eps)
        return (eigvecs * torch.sqrt(eigvals).unsqueeze(0)) @ eigvecs.T

    mu1, mu2 = real_embs.mean(0), gen_embs.mean(0)
    s1, s2 = torch.cov(real_embs.T), torch.cov(gen_embs.T)
    diff = mu1 - mu2
    covmean = sqrtm_torch(s1 @ s2)
    return (diff.dot(diff) + torch.trace(s1) + torch.trace(s2) - 2 * torch.trace(covmean)).item()


def fbd_fixed(real_embs, gen_embs):
    """Standard FBD. Tr sqrt(S1 S2) is computed as the sum of sqrt-eigenvalues of S1^(1/2) S2 S1^(1/2)
    (symmetric PSD, same trace), in float64. Matches scipy.linalg.sqrtm to ~1e-10."""
    r, g = real_embs.double(), gen_embs.double()
    mu1, mu2 = r.mean(0), g.mean(0)
    s1, s2 = torch.cov(r.T), torch.cov(g.T)
    w, V = torch.linalg.eigh(s1)
    root = (V * w.clamp(min=0).sqrt()) @ V.T
    tr = torch.linalg.eigvalsh(root @ s2 @ root).clamp(min=0).sqrt().sum()
    return ((mu1 - mu2).pow(2).sum() + s1.trace() + s2.trace() - 2 * tr).item()