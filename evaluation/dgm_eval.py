"""Step 3: per-class FBD and class accuracy for everything listed in <out_dir>/manifest.csv.

Columns
  fbd_legacy   your original FBD function (use this to compare with the numbers already in your tables)
  fbd_fixed    standard FBD (symmetric-form trace of the matrix square root, float64)
  accA         fraction of generated sequences that classifier A assigns to the target class
  accB / fbdB  same with a second, independently trained classifier B (optional; recommended when the
               guidance used classifier A, so the metric is not computed by the network that guided)
Real reference = sequences of the class from the splits in --real_splits (default: test); real and generated sets
are subsampled to the same N. Classes with few sequences have only ~100 test rows, fewer than the 128 embedding
dimensions, which makes the covariance singular and FBD unreliable: use --real_splits valid test (and report the
--floor row). Use the same protocol for every model you compare.

  python evaluation/dgm_eval.py --manifest output_samples/dgm_exp/manifest.csv --clfA <original ckpt> [--clfB <second ckpt>]"""


import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # repo root, so `architectures`, `utils`, `sampling` import
import argparse
import csv
from collections import defaultdict

import numpy as np
import torch

from utils.dgm_utils import classifier_outputs, fbd_fixed, fbd_legacy, load_classifier, load_split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_path", default="data/DeepFlyBrain_data.pkl")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--clfA", required=True, help="classifier used for FBD embeddings in the paper")
    ap.add_argument("--clfB", default=None)
    ap.add_argument("--hiddenA", type=int, default=128)
    ap.add_argument("--stacksA", type=int, default=1)
    ap.add_argument("--stacksB", type=int, default=1)
    ap.add_argument("--hiddenB", type=int, default=128)
    ap.add_argument("--num_classes", type=int, default=81)
    ap.add_argument("--out_csv", default=None)
    ap.add_argument("--ref_csv", default=None,
                    help="write the per-class real-data floor and real-sequence accuracy here. "
                         "Defaults to <out_csv stem>_reference.csv when --out_csv is given. These "
                         "values are reported in the paper, so they belong in a file, not only stdout.")
    ap.add_argument("--real_splits", nargs="+", default=["test"], choices=["train", "valid", "test"],
                    help="splits pooled into the real reference set; small classes need 'valid test' (see docstring)")
    ap.add_argument("--floor", action="store_true", help="also print the valid-vs-test real-data FBD floor per class")
    ap.add_argument("--match_n", action="store_true",
                    help="evaluate every generated row at the SAME n as that class's floor. FBD falls with sample "
                         "size, so comparing generated rows at n=769 against a floor computed at n=371 is biased in "
                         "the generated set's favour. Required before claiming a model reaches the real-data floor. "
                         "Implies --floor.")
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    dev = a.device

    clfs = {"A": load_classifier(a.clfA, dev, a.hiddenA, a.stacksA, a.num_classes)}
    if a.clfB:
        clfs["B"] = load_classifier(a.clfB, dev, a.hiddenB, a.stacksB, a.num_classes)

    parts = [load_split(a.data_path, s) for s in a.real_splits]
    x_te, y_te = torch.cat([p[0] for p in parts]), torch.cat([p[1] for p in parts])  # real reference pool
    rows = list(csv.DictReader(open(a.manifest)))
    floors = {}
    if a.match_n:
        a.floor = True
    if a.floor:   # two INDEPENDENT unseen real samples: valid vs test, neither seen by classifier A
        x_va_f, y_va_f = load_split(a.data_path, "valid")
        x_te_f, y_te_f = load_split(a.data_path, "test")
        for c in sorted({int(r["cls"]) for r in rows}):
            va, te = x_va_f[y_va_f == c - 1], x_te_f[y_te_f == c - 1]
            m = min(len(va), len(te))
            if m < 2:
                continue
            _, em_va = classifier_outputs(clfs["A"], va[np.random.RandomState(1).permutation(len(va))[:m]], dev)
            _, em_te = classifier_outputs(clfs["A"], te[np.random.RandomState(2).permutation(len(te))[:m]], dev)
            floors[c] = (m, fbd_legacy(em_va, em_te), fbd_fixed(em_va, em_te))
    real_cache = {}
    out = []
    for r in rows:
        c = int(r["cls"])
        g = torch.from_numpy(np.asarray(np.load(r["file"])))
        if g.ndim == 3:          # one-hot [N, L, 4] from another codebase
            g = g.argmax(-1)
        g = g.long()
        g[g >= 4] = torch.randint(0, 4, (int((g >= 4).sum()),))  # mask tokens, if any
        if c not in real_cache:
            real = x_te[y_te == c - 1]
            real_cache[c] = {k: classifier_outputs(m, real, dev) for k, m in clfs.items()}
            real_cache[c]["n"] = len(real)
        rc = real_cache[c]
        n = min(rc["n"], len(g))
        if a.match_n and c in floors:
            n = min(n, floors[c][0])
        rs = np.random.RandomState(0)
        ri, gi = rs.permutation(rc["n"])[:n], rs.permutation(len(g))[:n]
        row = {"mode": r["mode"], "param": r["param"], "cls": c, "seed": int(r["seed"]), "n": n}
        for k, m in clfs.items():
            lg, em = classifier_outputs(m, g[gi], dev)
            real_lg, real_em = rc[k]
            row[f"acc{k}"] = (lg.argmax(-1) == c - 1).float().mean().item()
            if k == "A":
                row["fbd_legacy"] = fbd_legacy(real_em[ri], em)
                row["fbd_fixed"] = fbd_fixed(real_em[ri], em)
            else:
                row["fbdB"] = fbd_legacy(real_em[ri], em)
        out.append(row)

    keys = ["mode", "param", "cls", "seed", "n", "fbd_legacy", "fbd_fixed", "accA"] + (["fbdB", "accB"] if a.clfB else [])
    if a.out_csv:
        with open(a.out_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(out)
        print(f"wrote {a.out_csv}")

    # reference rows: real-data floor and real-sequence accuracy, per class
    ref_path = a.ref_csv or (a.out_csv.rsplit(".", 1)[0] + "_reference.csv" if a.out_csv else None)
    if ref_path and (floors or real_cache):
        ref_keys = (["cls", "n_floor", "fbd_legacy_floor", "fbd_fixed_floor",
                     "n_real", "real_splits", "matched_n"]
                    + [f"acc{k}_real" for k in clfs])
        ref_rows = []
        for c in sorted(set(floors) | set(real_cache)):
            fl = floors.get(c)
            rc = real_cache.get(c)
            row = {"cls": c,
                   "n_floor": fl[0] if fl else "",
                   "fbd_legacy_floor": f"{fl[1]:.6f}" if fl else "",
                   "fbd_fixed_floor": f"{fl[2]:.6f}" if fl else "",
                   "n_real": rc["n"] if rc else "",
                   "real_splits": "+".join(a.real_splits),
                   "matched_n": int(bool(a.match_n))}
            for k in clfs:
                row[f"acc{k}_real"] = (
                    f"{(rc[k][0].argmax(-1) == c - 1).float().mean().item():.6f}" if rc else "")
            ref_rows.append(row)
        with open(ref_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=ref_keys)
            w.writeheader()
            w.writerows(ref_rows)
        print(f"wrote {ref_path}")

    # real-data reference accuracy
    if floors:
        print("\nReal-data floor: FBD between the class's VALID and TEST sequences - two independent samples of real\n"
              "data, neither seen by classifier A. FBD falls with sample size and this uses n=min(n_valid, n_test),\n"
              "smaller than the n used for the generated rows unless --match_n is given, in which case every row is\n"
              "evaluated at this same n and the generated values are directly comparable with the floor.")
        for c, (m, fl, ff) in sorted(floors.items()):
            print(f"  class {c}: n={m}  fbd_legacy={fl:.2f}  fbd_fixed={ff:.2f}")
    print(f"\nReference ({'+'.join(a.real_splits)} split): classifier accuracy on REAL sequences of each class")
    for c, rc in sorted(real_cache.items()):
        print(f"  class {c}: n_real={rc['n']}  " + "  ".join(
            f"acc{k}={(rc[k][0].argmax(-1) == c - 1).float().mean().item():.2f}" for k in clfs))

    # aggregate over seeds
    grp = defaultdict(list)
    for r in out:
        grp[(r["cls"], r["mode"], r["param"])].append(r)
    print("\nMean ± std over sampling seeds")
    hdr = f"{'cls':>3} {'param':<14} {'seeds':>5} {'n':>5} {'fbd_legacy':>16} {'fbd_fixed':>16} {'accA':>12}" + (f" {'fbdB':>16} {'accB':>12}" if a.clfB else "")
    print(hdr)
    for (c, mode, param), rs in sorted(grp.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2])):
        def ms(k):
            v = np.array([r[k] for r in rs])
            return f"{v.mean():8.2f}±{v.std():5.2f}"
        line = f"{c:>3} {param:<14} {len(rs):>5} {rs[0]['n']:>5} {ms('fbd_legacy'):>16} {ms('fbd_fixed'):>16} {ms('accA'):>12}"
        if a.clfB:
            line += f" {ms('fbdB'):>16} {ms('accB'):>12}"
        print(line)


if __name__ == "__main__":
    main()