"""Decisive check before spending more GPU time on h: can ANY network predict the tilt r from the CLEAN sequence?

r(x1) = p(y|x1)^(gamma-1) is a deterministic function of x1 (via the cross-fitted classifier), so the optimum of
the Bregman loss on clean sequences is exactly f* = log r. This script fits that regression directly: no noising,
no per-token structure, no base model. It is the easiest version of what h has to learn.

  held-out corr ~ 0       -> the tilt is not learnable from sequence at this gamma; exact guidance cannot work here
                             (and neither can any classifier-based guidance that distils the same signal)
  held-out corr decent    -> the signal exists, so a flat h is an optimisation/data problem in the noised per-token
                             setting: train h on --all_classes, raise gamma, or give h more capacity/epochs

  python evaluation/dgm_ceiling.py --r_probs checkpoints/oof_probs.pt --classes 3 5 9 13 69 --gamma 2 --r_clip 10
  python evaluation/dgm_ceiling.py --r_probs checkpoints/oof_probs.pt --all_classes --gamma 2 --r_clip 10
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # repo root, so `architectures`, `utils`, `sampling` import
import argparse
import time

import numpy as np
import torch

from architectures.dna_model import CNNModel
from utils.dgm_utils import load_split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_path", default="data/DeepFlyBrain_data.pkl")
    ap.add_argument("--r_probs", required=True)
    ap.add_argument("--num_classes", type=int, default=81)
    ap.add_argument("--classes", type=int, nargs="+", default=[3, 5, 9, 13, 69])
    ap.add_argument("--all_classes", action="store_true")
    ap.add_argument("--gamma", type=float, default=2.0)
    ap.add_argument("--r_clip", type=float, default=10.0)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--stacks", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    if a.all_classes:
        a.classes = list(range(1, a.num_classes + 1))
    torch.manual_seed(a.seed)
    dev = a.device

    P = torch.load(a.r_probs, weights_only=False)

    def prep(split, means=None):
        x, y0 = load_split(a.data_path, split)
        keep = torch.isin(y0 + 1, torch.tensor(a.classes))
        p = P[split][keep]
        x, y0 = x[keep], y0[keep]
        r = p ** (a.gamma - 1.0)
        out_means = {} if means is None else means
        for c in a.classes:
            m = y0 == c - 1
            if not m.any():
                continue
            if means is None:
                out_means[c] = r[m].mean().item()
            r[m] = r[m] / out_means[c]
        if a.r_clip > 0:
            r = r.clamp(max=a.r_clip)
        return x.to(dev), (y0 + 1).to(dev), r.to(dev), out_means

    x_tr, y_tr, r_tr, means = prep("train")
    x_va, y_va, r_va, _ = prep("valid", means)
    print(f"{len(x_tr)} train / {len(x_va)} valid sequences, {len(a.classes)} classes, gamma={a.gamma}")
    print(f"r train mean {r_tr.mean():.3f} sd {r_tr.std():.3f} max {r_tr.max():.1f} | "
          f"valid mean {r_va.mean():.3f} sd {r_va.std():.3f}")

    net = CNNModel(vocab_size=4, hidden_dim=a.hidden, num_cnn_stacks=a.stacks, p_dropout=a.dropout,
                   num_classes=1, classifier=True, clean_data=True).to(dev)
    print(f"regressor parameters: {sum(q.numel() for q in net.parameters()) / 1e6:.2f}M")
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr)

    def within(pred, r, y):
        num = dp2 = dr2 = 0.0
        for c in y.unique():
            m = y == c
            if m.sum() < 2:
                continue
            dp, dr = pred[m] - pred[m].mean(), r[m] - r[m].mean()
            num = num + (dp * dr).sum()
            dp2, dr2 = dp2 + (dp * dp).sum(), dr2 + (dr * dr).sum()
        return (num / (dp2.sqrt() * dr2.sqrt())).item() if torch.as_tensor(dp2) > 0 else float("nan")

    t0 = time.time()
    for ep in range(a.epochs):
        net.train()
        perm = torch.randperm(len(x_tr), device=dev)
        tot = nb = 0
        for i in range(0, len(perm), a.batch_size):
            b = perm[i:i + a.batch_size]
            f = net(x_tr[b]).squeeze(-1).float().clamp(-10, 10)
            loss = (torch.exp(f) - r_tr[b] * f).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            tot += loss.item()
            nb += 1
        if ep % 5 == 0 or ep == a.epochs - 1:
            net.eval()
            with torch.no_grad():
                f = torch.cat([net(x_va[i:i + 1024]).squeeze(-1).float() for i in range(0, len(x_va), 1024)]).clamp(-10, 10)
            hv = torch.exp(f)
            pooled = torch.corrcoef(torch.stack([hv, r_va]))[0, 1].item()
            print(f"epoch {ep + 1:>3}/{a.epochs} train loss {tot / nb:.4f} | valid: pred mean {hv.mean():.3f} sd {hv.std():.3f} "
                  f"(r sd {r_va.std():.3f}) corr_within {within(hv, r_va, y_va):+.3f} pooled {pooled:+.3f} ({time.time() - t0:.0f}s)")
    print("\nRead the LAST corr_within: that is the ceiling for h at this gamma on this data.")


if __name__ == "__main__":
    main()