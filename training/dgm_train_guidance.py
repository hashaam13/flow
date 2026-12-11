"""Step 1: train the guidance network h (Discrete Guidance Matching, Wan et al., ICLR 2026, Eq. 11).

Target distribution (what classifier-free guidance with scale gamma aims at):
    q(x|y)  ∝  p(x) p(y|x)^gamma  ∝  p(x|y) * p(y|x)^(gamma-1)
Source distribution p1 = p(x|y) (the class-conditional DFM). Density ratio r(x1, y) = p(y|x1)^(gamma-1) / Z_y.

h^d_t(z, x) = E[ r(x1) | x1^d = z, x_t = x ] is learned with the Bregman loss
    sum_d  h^d(x1^d, x_t) - r(x1) * log h^d(x1^d, x_t)           (x1 ~ class-y data, x_t ~ path)
which needs only data samples, so no base-model checkpoint is required here. At sampling time (dgm_sample.py):
    q^d(z | x_t)  ∝  h^d(z, x_t) * p^d_{1|t}(z | x_t, y).

  python training/dgm_train_guidance.py --clf_ckpt <classifier .ckpt> --gamma 3 --out checkpoints/dgm_h_gamma3.pth
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # repo root, so `architectures`, `utils`, `sampling` import
import argparse
import time

import numpy as np
import torch

from flow_matching.path import MixtureDiscreteProbPath
from flow_matching.path.scheduler import PolynomialConvexScheduler

from utils.dgm_utils import (build_guidance_net, classifier_outputs, load_classifier, load_split, true_class_prob)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_path", default="data/DeepFlyBrain_data.pkl")
    ap.add_argument("--clf_ckpt", default=None, help="classifier whose p(y|x) defines the tilt (unless --r_probs)")
    ap.add_argument("--r_probs", default=None,
                    help="out-of-fold true-class probabilities from dgm_crossfit_classifier.py (recommended)")
    ap.add_argument("--clf_hidden", type=int, default=128)
    ap.add_argument("--clf_stacks", type=int, default=1)
    ap.add_argument("--clf_T", type=float, default=1.0, help="classifier temperature (see dgm_diagnose.py)")
    ap.add_argument("--num_classes", type=int, default=81)
    ap.add_argument("--classes", type=int, nargs="+", default=[1, 2, 3, 4, 5], help="DFM labels (= 0-based class + 1)")
    ap.add_argument("--all_classes", action="store_true",
                    help="train h on ALL classes (~8x more sequences). h is class-conditioned, so this is usually "
                         "the better use of the data even when you only sample a few classes.")
    ap.add_argument("--gamma", type=float, default=2.0, help="CFG-equivalent scale; tilt is p(y|x)^(gamma-1)")
    ap.add_argument("--r_clip", type=float, default=0.0, help="optional cap on normalised r (0 = off)")
    ap.add_argument("--synthetic_reward", default=None,
                    help="DEBUG/positive control: build r from the sequence itself instead of a classifier. "
                         "'gc' = GC fraction, 'kmer:ACGTAC' = count of that k-mer. Both are token-decomposable, so "
                         "E[r | x1^d=z, x_t] has an obvious z-dependence and a working h MUST learn a large spread. "
                         "If h stays flat here, the failure is mechanical, not statistical.")
    ap.add_argument("--synth_beta", type=float, default=2.0, help="r = exp(beta * z-scored statistic)")
    ap.add_argument("--h_hidden", type=int, default=128)
    ap.add_argument("--h_stacks", type=int, default=4)
    ap.add_argument("--h_dropout", type=float, default=0.1)
    ap.add_argument("--init_base", default=None, help="optional DFM checkpoint to warm-start h from (same CNN dims)")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--epsilon", type=float, default=1e-3)
    ap.add_argument("--t_power", type=float, default=1.0,
                    help="sample t = u^(1/k) instead of u ~ U(0,1), concentrating training near t=1 where "
                         "E[r | x1^d, x_t] actually carries signal (at small t the optimum really is ~1). The "
                         "Bregman loss decomposes over t and h is fitted pointwise in t, so this reallocates "
                         "capacity without changing the optimum. Try 3-5.")
    ap.add_argument("--logit_clip", type=float, default=10.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    if a.all_classes:
        a.classes = list(range(1, a.num_classes + 1))
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = a.device
    vocab = 4  # uniform source: no extra mask token

    path = MixtureDiscreteProbPath(scheduler=PolynomialConvexScheduler(n=2))
    assert a.clf_ckpt or a.r_probs or a.synthetic_reward, "give --r_probs, --clf_ckpt or --synthetic_reward"
    P = torch.load(a.r_probs, weights_only=False) if (a.r_probs and not a.synthetic_reward) else None
    clf = (load_classifier(a.clf_ckpt, dev, a.clf_hidden, a.clf_stacks, a.num_classes)
           if (P is None and not a.synthetic_reward) else None)

    def synthetic_statistic(x):
        if a.synthetic_reward == "gc":
            return ((x == 1) | (x == 2)).float().mean(1)            # C=1, G=2
        if a.synthetic_reward.startswith("kmer:"):
            enc = torch.tensor([{"A": 0, "C": 1, "G": 2, "T": 3}[ch] for ch in a.synthetic_reward.split(":", 1)[1].upper()])
            return (x.unfold(1, len(enc), 1) == enc).all(-1).float().sum(1)
        raise ValueError(f"unknown --synthetic_reward {a.synthetic_reward}")

    # ---- data restricted to the classes we will guide ------------------------------------------------------------
    def prep(split, class_means=None):
        x, y0 = load_split(a.data_path, split)
        keep = torch.isin(y0 + 1, torch.tensor(a.classes))
        if a.synthetic_reward:
            x, y0 = x[keep], y0[keep]
            v = synthetic_statistic(x)
            r = torch.exp(a.synth_beta * (v - v.mean()) / (v.std() + 1e-8))
        else:
            if P is not None:
                assert len(P[split]) == len(keep), f"--r_probs[{split}] does not match the dataset size"
                p = P[split][keep]
                x, y0 = x[keep], y0[keep]
            else:
                x, y0 = x[keep], y0[keep]
                logits, _ = classifier_outputs(clf, x, dev)
                p = true_class_prob(logits, y0, a.clf_T)
            r = p ** (a.gamma - 1.0)
        means = {} if class_means is None else class_means
        for c in a.classes:
            m = y0 == c - 1
            if class_means is None:
                means[c] = r[m].mean().item()
            r[m] = r[m] / means[c]
        if a.r_clip > 0:
            r = r.clamp(max=a.r_clip)
        return x, y0 + 1, r, means

    x_tr, y_tr, r_tr, means = prep("train")
    x_va, y_va, r_va, _ = prep("valid", class_means=means)  # same normalisers as train
    x_tr, y_tr, r_tr = x_tr.to(dev), y_tr.to(dev), r_tr.to(dev)
    x_va, y_va, r_va = x_va.to(dev), y_va.to(dev), r_va.to(dev)
    print(f"train seqs {len(x_tr)}, valid seqs {len(x_va)}, classes {a.classes}")
    print(f"r (train): mean {r_tr.mean():.3f}  max {r_tr.max():.1f}   r (valid): mean {r_va.mean():.3f}  max {r_va.max():.1f}")

    # ---- network ---------------------------------------------------------------------------------------------------
    h = build_guidance_net(vocab, a.h_hidden, a.h_stacks, a.h_dropout, a.num_classes)
    if a.init_base:  # optional warm start: copy the DFM trunk, keep the zero-initialised output layer
        sd = torch.load(a.init_base, map_location="cpu", weights_only=False)["model_state_dict"]
        h.load_state_dict(sd)
        torch.nn.init.zeros_(h.final_conv[-1].weight)
        torch.nn.init.zeros_(h.final_conv[-1].bias)
        print(f"warm-started h from {a.init_base} (requires h_hidden/h_stacks == base dims)")
    h = h.to(dev)
    print(f"guidance net parameters: {sum(p.numel() for p in h.parameters()) / 1e6:.2f}M")
    opt = torch.optim.AdamW(h.parameters(), lr=a.lr)

    def sample_t(n):
        u = torch.rand(n, device=dev)
        return (u ** (1.0 / a.t_power) if a.t_power != 1.0 else u) * (1.0 - a.epsilon)

    def bregman(x1, y, r):
        t = sample_t(x1.shape[0])
        x0 = torch.randint(0, vocab, x1.shape, device=dev)
        ps = path.sample(t=t, x_0=x0, x_1=x1)
        f = h(x=ps.x_t, t=ps.t, cls=y).float().clamp(-a.logit_clip, a.logit_clip)
        f_true = f.gather(-1, x1.unsqueeze(-1)).squeeze(-1)  # log h at the true token, [B, L]
        return (torch.exp(f_true) - r[:, None] * f_true).mean()  # per-token mean of h - r log h

    va_idx = torch.randperm(len(x_va), device=dev)[:min(len(x_va), 4096)]

    @torch.no_grad()
    def monitor():
        """What matters for sampling is the spread of f across the 4 tokens at UNREVEALED positions (x_t^d != x1^d):
        those are the only queries the guided rate actually uses, and the only ones the loss supervises off-token.
          spread  mean sd over z of f^d(z, x_t) at unrevealed positions. spread ~ 0 => guidance is exactly a no-op.
          gap     mean f(true token) - mean_z f(z) at unrevealed positions; should be positive if h favours x1.
          corr_w  within-class correlation between h at the true token and r (pooled corr is inflated by
                  between-class differences in r, so it is reported only for reference).
        Note 1 - t^2 is the fraction of unrevealed positions, so very large t leaves almost nothing supervised."""
        h.eval()
        x1, y, r = x_va[va_idx], y_va[va_idx], r_va[va_idx]
        lines = []
        for tv in (0.3, 0.5, 0.7, 0.9):
            t = torch.full((len(x1),), tv, device=dev)
            ps = path.sample(t=t, x_0=torch.randint(0, vocab, x1.shape, device=dev), x_1=x1)
            f = h(x=ps.x_t, t=ps.t, cls=y).float().clamp(-a.logit_clip, a.logit_clip)
            f_true = f.gather(-1, x1.unsqueeze(-1)).squeeze(-1)
            unrev = (ps.x_t != x1).float()
            n_unrev = unrev.sum().clamp(min=1)
            spread = (f.std(dim=-1) * unrev).sum() / n_unrev
            gap = ((f_true - f.mean(-1)) * unrev).sum() / n_unrev
            hv = torch.exp(f_true).mean(1)
            num = dh2 = dr2 = 0.0
            for c in y.unique():
                m = y == c
                if m.sum() < 2:
                    continue
                dh, dr = hv[m] - hv[m].mean(), r[m] - r[m].mean()
                num = num + (dh * dr).sum()
                dh2, dr2 = dh2 + (dh * dh).sum(), dr2 + (dr * dr).sum()
            cw = (num / (dh2.sqrt() * dr2.sqrt())).item() if torch.as_tensor(dh2) > 0 else float("nan")
            lines.append(f"t={tv} (unrev {unrev.mean():.0%}): spread={spread:.4f} gap={gap:+.4f} "
                         f"h={hv.mean():.3f}/sd {hv.std():.3f} (r sd {r.std():.3f}) corr_w={cw:+.2f}")
        h.train()
        return "\n          ".join(lines)

    # ---- train -----------------------------------------------------------------------------------------------------
    n_iter, t0 = 0, time.time()
    for epoch in range(a.epochs):
        h.train()
        perm = torch.randperm(len(x_tr), device=dev)
        tot, nb = 0.0, 0
        for i in range(0, len(perm), a.batch_size):
            idx = perm[i:i + a.batch_size]
            n_iter += 1
            if a.warmup > 0:
                for g in opt.param_groups:
                    g["lr"] = a.lr * min(n_iter / a.warmup, 1.0)
            loss = bregman(x_tr[idx], y_tr[idx], r_tr[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(h.parameters(), 1.0)
            opt.step()
            tot += loss.item()
            nb += 1
        if epoch % 5 == 0 or epoch == a.epochs - 1:
            print(f"epoch {epoch + 1}/{a.epochs} loss {tot / nb:.4f} ({time.time() - t0:.0f}s)")
            print("   valid:", monitor())
        if (epoch + 1) % 10 == 0 or epoch == a.epochs - 1:
            torch.save({"model_state_dict": h.state_dict(), "args": vars(a), "class_means": means, "epoch": epoch + 1}, a.out)
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()