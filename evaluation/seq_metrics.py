"""Oracle-free sequence metrics, computed against BOTH references, for any manifest.

Why: FBD depends on a classifier that was trained on the training split, which makes it sensitive to the
choice of real reference (FBD between two sets of REAL sequences, train vs held-out, is 44-136 units on
fly brain). k-mer frequencies and GC content are computed directly from the sequence with no learned
feature extractor, so that asymmetry has no mechanism to act on them. This script tests that claim and
then uses those metrics to arbitrate which guidance scale is actually best.

Metrics, each computed against the train reference AND the held-out (valid+test) reference:
  kmer<k>   Pearson correlation between normalised k-mer frequency vectors (higher better)
  gc_js     Jensen-Shannon divergence (log base 2) between per-sequence GC-fraction histograms (lower better)
  ed        mean over generated sequences of the minimum edit distance to any reference sequence (lower better).
            NOTE ed is reference-sensitive BY CONSTRUCTION: a model that memorised training sequences scores
            ~0 against the train reference. Read held-out ed for quality, train ed as a memorisation check.

It also prints a REAL-vs-REAL diagnostic: the same metrics between real train and real held-out sequences of
each class. For k-mer and GC these should be at ceiling/floor (corr ~ 1, JS ~ 0). If they are, the reference
choice is immaterial for those metrics, and whichever gamma they select is not an artefact of the reference.

  python evaluation/seq_metrics.py --manifest output_samples/cfg_final/manifest.csv --out_csv cfg_seqmetrics.csv
  python evaluation/seq_metrics.py --manifest dirichlet_manifest.csv --out_csv dir_seqmetrics.csv --ks 4 6 8

Requires edlib for the edit distance (pip install edlib); pass --no_ed to skip it.
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # repo root, so `architectures`, `utils`, `sampling` import
import argparse
import csv
from collections import defaultdict

import numpy as np

from utils.dgm_utils import load_split

BASES = np.array(list("ACGT"))


def kmer_freq(x, k):
    """Normalised k-mer frequency vector of an [N, L] token array."""
    n, L = x.shape
    if L < k:
        return None
    idx = np.zeros((n, L - k + 1), dtype=np.int64)
    for i in range(k):
        idx = idx * 4 + x[:, i:L - k + 1 + i]
    c = np.bincount(idx.ravel(), minlength=4 ** k).astype(np.float64)
    return c / max(c.sum(), 1)


def gc_hist(x, bins):
    gc = ((x == 1) | (x == 2)).mean(1)
    h, _ = np.histogram(gc, bins=bins, range=(0.0, 1.0))
    h = h.astype(np.float64)
    return h / max(h.sum(), 1)


def js_divergence(p, q, eps=1e-12):
    """Jensen-Shannon divergence in bits (0 = identical, 1 = disjoint)."""
    m = 0.5 * (p + q)
    def kl(a, b):
        mask = a > 0
        return float(np.sum(a[mask] * np.log2(a[mask] / np.maximum(b[mask], eps))))
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def mean_min_ed(gen, ref, n_gen, rs):
    """Mean over a subsample of generated sequences of the min edit distance to any reference sequence."""
    import edlib
    g = ["".join(s) for s in BASES[gen[rs.permutation(len(gen))[:n_gen]]]]
    r = ["".join(s) for s in BASES[ref]]
    out = []
    for s in g:
        best = len(s) + 1
        for t in r:
            d = edlib.align(s, t, task="distance", k=best - 1)["editDistance"]
            if d != -1 and d < best:
                best = d
        out.append(best)
    return float(np.mean(out))


def load_tokens(path):
    a = np.asarray(np.load(path))
    if a.ndim == 3:
        a = a.argmax(-1)
    a = a.astype(np.int64)
    a[a >= 4] = np.random.RandomState(0).randint(0, 4, int((a >= 4).sum()))  # mask tokens, if any
    return a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_path", default="data/DeepFlyBrain_data.pkl")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--ks", type=int, nargs="+", default=[4, 6, 8])
    ap.add_argument("--gc_bins", type=int, default=50)
    ap.add_argument("--ed_n_gen", type=int, default=200, help="generated sequences subsampled for edit distance")
    ap.add_argument("--ed_n_ref", type=int, default=400, help="reference sequences subsampled for edit distance")
    ap.add_argument("--no_ed", action="store_true")
    ap.add_argument("--out_csv", default=None)
    a = ap.parse_args()

    x_tr, y_tr = load_split(a.data_path, "train")
    x_va, y_va = load_split(a.data_path, "valid")
    x_te, y_te = load_split(a.data_path, "test")
    x_tr, y_tr = x_tr.numpy(), y_tr.numpy()
    x_ho = np.concatenate([x_va.numpy(), x_te.numpy()])
    y_ho = np.concatenate([y_va.numpy(), y_te.numpy()])
    rs = np.random.RandomState(0)

    refs = {}   # (class, which) -> dict of precomputed reference quantities

    def get_ref(c, which):
        key = (c, which)
        if key not in refs:
            X, Y = (x_tr, y_tr) if which == "train" else (x_ho, y_ho)
            seqs = X[Y == c - 1]
            refs[key] = {"seqs": seqs,
                         "kmer": {k: kmer_freq(seqs, k) for k in a.ks},
                         "gc": gc_hist(seqs, a.gc_bins)}
        return refs[key]

    def metrics(gen, c, which):
        R = get_ref(c, which)
        out = {}
        for k in a.ks:
            gk = kmer_freq(gen, k)
            out[f"kmer{k}_{which}"] = float(np.corrcoef(gk, R["kmer"][k])[0, 1])
        out[f"gcjs_{which}"] = js_divergence(gc_hist(gen, a.gc_bins), R["gc"])
        if not a.no_ed:
            ref = R["seqs"]
            if len(ref) > a.ed_n_ref:
                ref = ref[np.random.RandomState(1).permutation(len(ref))[:a.ed_n_ref]]
            out[f"ed_{which}"] = mean_min_ed(gen, ref, a.ed_n_gen, rs)
        return out

    rows = list(csv.DictReader(open(a.manifest)))
    classes = sorted({int(r["cls"]) for r in rows})

    # ---- real vs real -------------------------------------------------------------------------------------
    print("REAL vs REAL: same metrics between real TRAIN and real HELD-OUT sequences of each class.")
    print("k-mer corr should be ~1.00 and GC JS ~0 if these metrics are insensitive to the reference split.")
    hdr = f"{'cls':>4} " + " ".join(f"{'kmer' + str(k):>10}" for k in a.ks) + f" {'gc_js':>9}"
    if not a.no_ed:
        hdr += f" {'ed':>8}"
    print(hdr)
    for c in classes:
        tr, ho = get_ref(c, "train")["seqs"], get_ref(c, "heldout")["seqs"]
        n = min(len(tr), len(ho))
        tr_s = tr[np.random.RandomState(2).permutation(len(tr))[:n]]
        line = f"{c:>4} " + " ".join(f"{np.corrcoef(kmer_freq(tr_s, k), kmer_freq(ho, k))[0, 1]:>10.4f}" for k in a.ks)
        line += f" {js_divergence(gc_hist(tr_s, a.gc_bins), gc_hist(ho, a.gc_bins)):>9.4f}"
        if not a.no_ed:
            line += f" {mean_min_ed(tr_s, ho[:a.ed_n_ref], min(a.ed_n_gen, n), rs):>8.1f}"
        print(line)

    # ---- generated ----------------------------------------------------------------------------------------
    out = []
    for i, r in enumerate(rows, 1):
        gen = load_tokens(r["file"])
        c = int(r["cls"])
        row = {"mode": r["mode"], "param": r["param"], "cls": c, "seed": int(r["seed"]), "n": len(gen)}
        for which in ("train", "heldout"):
            row.update(metrics(gen, c, which))
        out.append(row)
        print(f"  [{i}/{len(rows)}] cls {c} {r['param']} seed {r['seed']}", flush=True)

    keys = list(out[0].keys())
    if a.out_csv:
        with open(a.out_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(out)
        print(f"\nwrote {a.out_csv}")

    # ---- aggregate over seeds, and report the selected gamma per metric per reference ----------------------
    grp = defaultdict(list)
    for r in out:
        grp[(r["cls"], r["param"])].append(r)
    metric_names = [k for k in keys if k not in ("mode", "param", "cls", "seed", "n")]

    print("\nMean over seeds")
    print(f"{'cls':>4} {'param':>10} " + " ".join(f"{m:>16}" for m in metric_names))
    for (c, p), rs_ in sorted(grp.items(), key=lambda kv: (kv[0][0], float(kv[0][1]) if kv[0][1].replace('.', '', 1).isdigit() else 0)):
        print(f"{c:>4} {p:>10} " + " ".join(f"{np.mean([r[m] for r in rs_]):>16.4f}" for m in metric_names))

    print("\nSELECTED setting per metric (k-mer: max; GC JS and ED: min)")
    print(f"{'cls':>4} " + " ".join(f"{m:>16}" for m in metric_names))
    for c in classes:
        cells = []
        for m in metric_names:
            cand = [(np.mean([r[m] for r in rs_]), p) for (cc, p), rs_ in grp.items() if cc == c]
            best = max(cand)[1] if m.startswith("kmer") else min(cand)[1]
            cells.append(f"{best:>16}")
        print(f"{c:>4} " + " ".join(cells))
    print("\nIf the k-mer and GC columns pick the same setting under _train and _heldout, those metrics are\n"
          "reference-insensitive and can arbitrate the guidance scale. Compare what they pick with what FBD\n"
          "picks under each reference.")


if __name__ == "__main__":
    main()