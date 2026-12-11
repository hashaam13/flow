"""Why exact guidance has no leverage here: measure the per-token signal it can possibly carry, in log units,
against the per-token signal CFG works with.

Exact guidance multiplies the jump rate by h^d(z, x_t) = E[r(x1) | x1^d = z, x_t]. Its effect on sampling comes
only from how much that varies ACROSS the 4 tokens z at one position. Upper bound for that variation: take real
sequences, substitute each base at a position, and see how much log r moves. A sequence-level classifier over
500 bp barely notices one substitution, so this is expected to be tiny.

For scale, the same spread is measured for the base DFM's own per-token log-probabilities, which is the quantity
CFG extrapolates. The ratio says how much leverage exact guidance has relative to the mechanism CFG uses.

  python evaluation/dgm_token_sensitivity.py --clf_ckpt <classifier .ckpt> --base_ckpt checkpoints/cond_uniform_flybrain_epoch_2000.pth \\
      --classes 3 5 9 13 69 --gamma 2
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # repo root, so `architectures`, `utils`, `sampling` import
import argparse

import numpy as np
import torch
import torch.nn.functional as F

from flow_matching.path import MixtureDiscreteProbPath
from flow_matching.path.scheduler import PolynomialConvexScheduler

from utils.dgm_utils import load_base_dfm, load_classifier, load_split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_path", default="data/DeepFlyBrain_data.pkl")
    ap.add_argument("--clf_ckpt", default="checkpoints/classifiers/clsDNAclean_cnn_1stack_2023-12-30_15-01-30/epoch=15-step=10480.ckpt")
    ap.add_argument("--clf_hidden", type=int, default=128)
    ap.add_argument("--clf_stacks", type=int, default=1)
    ap.add_argument("--base_ckpt", required=True)
    ap.add_argument("--base_hidden", type=int, default=128)
    ap.add_argument("--base_stacks", type=int, default=4)
    ap.add_argument("--num_classes", type=int, default=81)
    ap.add_argument("--classes", type=int, nargs="+", default=[3, 5, 9, 13, 69])
    ap.add_argument("--gamma", type=float, default=2.0, help="r = p(y|x)^(gamma-1)")
    ap.add_argument("--n_seqs", type=int, default=128, help="sequences per class")
    ap.add_argument("--n_pos", type=int, default=16, help="positions probed per sequence")
    ap.add_argument("--ts", type=float, nargs="+", default=[0.3, 0.5, 0.7, 0.9])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    dev = a.device
    torch.manual_seed(a.seed)
    rs = np.random.RandomState(a.seed)

    clf = load_classifier(a.clf_ckpt, dev, a.clf_hidden, a.clf_stacks, a.num_classes)
    base = load_base_dfm(a.base_ckpt, dev, 4, a.base_hidden, a.base_stacks, a.num_classes)
    path = MixtureDiscreteProbPath(scheduler=PolynomialConvexScheduler(n=2))
    x_tr, y0 = load_split(a.data_path, "test")

    print(f"{'class':>5} {'tilt spread (log units)':>26} {'DFM logit spread':>18} {'ratio':>8}")
    print(f"{'':>5} {'mean      p90      max':>26} {'(mean over t)':>18}")
    all_tilt, all_dfm = [], []
    for c in a.classes:
        idx = np.where(y0.numpy() == c - 1)[0]
        if len(idx) == 0:
            continue
        idx = idx[rs.permutation(len(idx))[:a.n_seqs]]
        x = x_tr[idx].to(dev)
        L = x.shape[1]

        # ---- tilt: sd over the 4 bases of log r, at randomly chosen positions -----------------------------------
        sds = []
        with torch.no_grad():
            for d in rs.permutation(L)[:a.n_pos]:
                lp = []
                for z in range(4):
                    xm = x.clone()
                    xm[:, d] = z
                    lg = torch.cat([clf(xm[i:i + 512]).float() for i in range(0, len(xm), 512)])
                    lp.append(F.log_softmax(lg, -1)[:, c - 1])
                lp = torch.stack(lp, -1) * (a.gamma - 1.0)   # log r up to the per-class constant
                sds.append(lp.std(-1))
        sds = torch.cat(sds)

        # ---- base DFM: sd over the 4 tokens of its own log-probs, at unrevealed positions ------------------------
        dfm_sds = []
        with torch.no_grad():
            for tv in a.ts:
                t = torch.full((len(x),), tv, device=dev)
                ps = path.sample(t=t, x_0=torch.randint(0, 4, x.shape, device=dev), x_1=x)
                lg = base(ps.x_t, ps.t, cls=torch.full((len(x),), c, dtype=torch.long, device=dev)).float()
                sd = F.log_softmax(lg, -1).std(-1)
                unrev = ps.x_t != x
                dfm_sds.append(sd[unrev].mean())
        dfm = torch.stack(dfm_sds).mean()

        m, p90, mx = sds.mean().item(), sds.quantile(0.9).item(), sds.max().item()
        print(f"{c:>5} {m:>9.4f} {p90:>8.4f} {mx:>8.4f} {dfm.item():>18.3f} {dfm.item() / max(m, 1e-9):>8.0f}x")
        all_tilt.append(m)
        all_dfm.append(dfm.item())

    if all_tilt:
        mt, md = float(np.mean(all_tilt)), float(np.mean(all_dfm))
        print(f"\nmean over classes: exact-guidance tilt spread {mt:.4f} log units vs DFM's own per-token spread "
              f"{md:.3f} -> {md / max(mt, 1e-9):.0f}x smaller")
        print("A tilt spread far below the DFM's own per-token spread means exact guidance cannot measurably move\n"
              "the sampler at any guidance weight: the exact posterior is almost token-independent, so it normalises\n"
              "away. CFG has leverage because it extrapolates the model's own logits instead of estimating E[r|.].")


if __name__ == "__main__":
    main()