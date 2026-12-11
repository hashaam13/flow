"""Step 0: is the guidance classifier informative enough for exact guidance to do anything?

Exact guidance tilts the conditional model by r(x1) = p(y|x1)^(gamma-1), normalised per class.
If p(y|x1) is ~1 for nearly every training sequence of class y (an over-confident classifier scored on
the sequences it was trained on), r is almost constant and h learns ~1, i.e. no guidance at all.

Prints, per class: accuracy and mean p(y|x) on train / valid / test, quantiles of p(y|x) on train,
and for each gamma-1 the effective sample size of r and its max. Also picks a temperature T on the
validation set (NLL) that you can pass to dgm_train_guidance.py via --clf_T.

  python evaluation/dgm_diagnose.py --data_path data/DeepFlyBrain_data.pkl --clf_ckpt <classifier .ckpt>
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # repo root, so `architectures`, `utils`, `sampling` import
import argparse

import numpy as np
import torch
import torch.nn.functional as F

from utils.dgm_utils import classifier_outputs, load_classifier, load_split, true_class_prob


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_path", default="data/DeepFlyBrain_data.pkl")
    ap.add_argument("--clf_ckpt", default="checkpoints/classifiers/clsDNAclean_cnn_1stack_2023-12-30_15-01-30/epoch=15-step=10480.ckpt")
    ap.add_argument("--clf_hidden", type=int, default=128)
    ap.add_argument("--clf_stacks", type=int, default=1)
    ap.add_argument("--num_classes", type=int, default=81)
    ap.add_argument("--classes", type=int, nargs="+", default=[78, 69, 64, 62, 57], help="DFM labels (= 0-based class + 1)")
    ap.add_argument("--gammas_minus_1", type=float, nargs="+", default=[1, 2, 4])
    ap.add_argument("--T", type=float, default=1.0)
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    clf = load_classifier(a.clf_ckpt, a.device, a.clf_hidden, a.clf_stacks, a.num_classes)
    logits, y0 = {}, {}
    for s in ("train", "valid", "test"):
        x, y = load_split(a.data_path, s)
        logits[s], _ = classifier_outputs(clf, x, a.device)
        y0[s] = y

    # temperature that minimises validation NLL (all classes)
    print("Validation NLL by temperature (all classes):")
    best_T, best_nll = 1.0, 1e9
    for T in (1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0):
        nll = F.cross_entropy(logits["valid"] / T, y0["valid"]).item()
        print(f"  T={T:<4}  NLL={nll:.4f}")
        if nll < best_nll:
            best_T, best_nll = T, nll
    print(f"  -> best T on valid = {best_T}\n")

    T = a.T
    q = [5, 25, 50, 75, 95]
    print(f"Using T={T}")
    print(f"{'class':>5} {'n_tr':>6} {'n_va':>5} {'n_te':>5} | {'acc tr/va/te':>20} | {'mean p tr/va/te':>20} | "
          f"p(y|x) train quantiles {q}")
    for c in a.classes:
        k = c - 1
        row = {}
        for s in ("train", "valid", "test"):
            m = y0[s] == k
            lg = logits[s][m]
            p = true_class_prob(lg, y0[s][m], T)
            acc = (lg.argmax(-1) == k).float().mean().item() if m.any() else float("nan")
            row[s] = (int(m.sum()), acc, p.mean().item() if m.any() else float("nan"), p)
        qs = np.percentile(row["train"][3].numpy(), q) if row["train"][0] else [float("nan")] * 5
        print(f"{c:>5} {row['train'][0]:>6} {row['valid'][0]:>5} {row['test'][0]:>5} | "
              f"{row['train'][1]:.2f}/{row['valid'][1]:.2f}/{row['test'][1]:.2f}".ljust(53)
              + f"| {row['train'][2]:.2f}/{row['valid'][2]:.2f}/{row['test'][2]:.2f}".ljust(23)
              + "| " + " ".join(f"{v:.2f}" for v in qs))

    print("\nEffective sample size fraction of r = p^(gamma-1) / mean (1.0 = flat weights, small = heavy tail), and max r:")
    print(f"{'class':>5} " + " ".join(f"{'gamma-1=' + format(g, 'g'):>12}: ESS%  max_r" for g in a.gammas_minus_1))
    for c in a.classes:
        k = c - 1
        m = y0["train"] == k
        p = true_class_prob(logits["train"][m], y0["train"][m], T)
        cells = []
        for g in a.gammas_minus_1:
            r = p ** g
            r = r / r.mean()
            ess = (r.sum() ** 2 / (r ** 2).sum() / len(r)).item()
            cells.append(f"{'':>13}{100 * ess:5.1f} {r.max().item():6.1f}")
        print(f"{c:>5} " + " ".join(cells))

    print("\nHow to read this: if 'mean p tr' is ~1.0 for a class and the train quantiles are all ~1, the tilt is flat for it.\n"
          "If train >> valid/test, the classifier is over-confident on its own training set: rerun with --T set to the\n"
          "best T above (or use a classifier trained on a different split) before training h.")


if __name__ == "__main__":
    main()