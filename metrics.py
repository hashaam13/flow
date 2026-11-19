"""
Sequence-Level Generative Metrics
==================================
Complementary metrics to motif_analysis.py for evaluating generated DNA
sequences against a real (training) distribution:

  - GC content Wasserstein distance   (global compositional match)
  - k-mer spectrum shift (JS divergence)  (local sequence statistics match)
  - Diversity                          (within-set pairwise distance)
  - Uniqueness                         (duplicate rate in generated set)
  - Novelty / memorization             (nearest-neighbor distance to real set)

These are the standard set reported alongside motif enrichment in DNA
generative-model papers (e.g. regulatory-sequence diffusion/flow-matching
works): composition match (GC, k-mer) + generative-model health checks
(diversity, uniqueness, novelty).

Requirements
------------
- numpy, pandas, scipy
- (optional) python-Levenshtein for fast edit distance
    pip install python-levenshtein
  Falls back to a pure-python O(L^2) implementation if not installed
  (fine for "hamming" mode, which is what you want for fixed-length
  enhancers — edit distance is only needed for variable-length sets).

Usage
-----
Edit CONFIG section at the bottom and run:
    python sequence_metrics.py
"""

import os
import pickle
import csv
import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance
from scipy.spatial.distance import jensenshannon

try:
    import Levenshtein
    def edit_distance(a, b):
        return Levenshtein.distance(a, b)
    HAVE_LEV = True
except ImportError:
    HAVE_LEV = False
    def edit_distance(a, b):
        if a == b:
            return 0
        m, n = len(a), len(b)
        prev = list(range(n + 1))
        for i in range(1, m + 1):
            curr = [i] + [0] * n
            for j in range(1, n + 1):
                cost = 0 if a[i - 1] == b[j - 1] else 1
                curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
            prev = curr
        return prev[n]


# ============================================================
# Decoding / loading  (same convention as motif_analysis.py)
# ============================================================

INT_TO_NUC = {0: "A", 1: "C", 2: "G", 3: "T"}


def decode_sequences(arr):
    return ["".join(INT_TO_NUC.get(int(i), "N") for i in row) for row in arr]


def load_sequences(path, pkl_split="train_data", pkl_onehot=True):
    ext = os.path.splitext(path)[1].lower()
    if ext == ".npy":
        arr = np.load(path)
        arr = np.clip(arr, 0, 3)
        return decode_sequences(arr)
    elif ext == ".pkl":
        with open(path, "rb") as f:
            data = pickle.load(f)
        arr = data[pkl_split]
        if pkl_onehot and arr.ndim == 3:
            arr = np.argmax(arr, axis=-1)
        arr = np.clip(arr, 0, 3)
        return decode_sequences(arr)
    elif ext in (".fa", ".fasta"):
        seqs, current = [], []
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line.startswith(">"):
                    if current:
                        seqs.append("".join(current).upper())
                    current = []
                else:
                    current.append(line)
        if current:
            seqs.append("".join(current).upper())
        return seqs
    elif ext == ".txt":
        with open(path) as f:
            return [l.strip().upper() for l in f if l.strip()]
    else:
        raise ValueError(f"Unsupported file type: {ext}")


def make_random_sequences(n, length, seed=42):
    rng = np.random.default_rng(seed)
    nucs = np.array(["A", "C", "G", "T"])
    return ["".join(nucs[rng.integers(0, 4, size=length)]) for _ in range(n)]


# ============================================================
# GC content Wasserstein distance
# ============================================================

def gc_content(seq):
    if len(seq) == 0:
        return 0.0
    return (seq.count("G") + seq.count("C")) / len(seq)


def gc_content_wasserstein(real_seqs, gen_seqs):
    """
    Wasserstein-1 (earth-mover) distance between the GC-content
    distributions of real vs generated sequences. Lower = closer match.
    """
    gc_real = np.array([gc_content(s) for s in real_seqs])
    gc_gen = np.array([gc_content(s) for s in gen_seqs])
    return {
        "gc_wasserstein": wasserstein_distance(gc_real, gc_gen),
        "gc_mean_real": gc_real.mean(),
        "gc_mean_gen": gc_gen.mean(),
        "gc_std_real": gc_real.std(),
        "gc_std_gen": gc_gen.std(),
    }


# ============================================================
# k-mer spectrum shift (Jensen-Shannon divergence)
# ============================================================

def kmer_frequencies(seqs, k=6):
    """Normalized k-mer frequency dict pooled across a list of sequences."""
    counts = {}
    total = 0
    for seq in seqs:
        for i in range(len(seq) - k + 1):
            kmer = seq[i:i + k]
            if "N" in kmer:
                continue
            counts[kmer] = counts.get(kmer, 0) + 1
            total += 1
    if total == 0:
        return {}
    return {kmer: c / total for kmer, c in counts.items()}


def kmer_spectrum_shift(real_seqs, gen_seqs, k=6):
    """
    Jensen-Shannon divergence between real and generated k-mer frequency
    spectra (pooled across all sequences in each set). Bounded [0, 1]
    with base-2 log; lower = closer match. k=6 is a common default
    (captures short-motif-level composition without exploding vocab size).
    """
    freq_real = kmer_frequencies(real_seqs, k=k)
    freq_gen = kmer_frequencies(gen_seqs, k=k)

    all_kmers = sorted(set(freq_real) | set(freq_gen))
    p = np.array([freq_real.get(km, 0.0) for km in all_kmers])
    q = np.array([freq_gen.get(km, 0.0) for km in all_kmers])

    js_distance = jensenshannon(p, q, base=2)  # sqrt(JSD)
    return {
        f"kmer{k}_js_distance": js_distance,
        f"kmer{k}_js_divergence": js_distance ** 2,
        f"kmer{k}_vocab_size": len(all_kmers),
    }


# ============================================================
# Diversity (within-set) and uniqueness
# ============================================================

def diversity(seqs, n_pairs=2000, metric="hamming", seed=42):
    """
    Mean pairwise distance among a set of sequences, estimated from a
    random sample of pairs (normalized by length -> [0, 1]; higher =
    more diverse). Use "hamming" for fixed-length sets (fast); "edit"
    for variable-length sets (slower, needs Levenshtein).
    """
    rng = np.random.default_rng(seed)
    n = len(seqs)
    if n < 2:
        return {"diversity_mean": np.nan, "diversity_std": np.nan}

    max_pairs = n * (n - 1) // 2
    n_pairs = min(n_pairs, max_pairs)

    dists = []
    seen = set()
    while len(dists) < n_pairs:
        i, j = rng.integers(0, n, size=2)
        if i == j or (i, j) in seen or (j, i) in seen:
            continue
        seen.add((i, j))
        a, b = seqs[i], seqs[j]
        if metric == "hamming":
            L = min(len(a), len(b))
            d = sum(x != y for x, y in zip(a[:L], b[:L])) / L
        elif metric == "edit":
            d = edit_distance(a, b) / max(len(a), len(b))
        else:
            raise ValueError(f"Unknown metric: {metric}")
        dists.append(d)

    dists = np.array(dists)
    return {
        "diversity_mean": dists.mean(),
        "diversity_std": dists.std(),
        "diversity_n_pairs": len(dists),
        "diversity_metric": metric,
    }


def uniqueness(seqs):
    """Fraction of generated sequences that are not exact duplicates."""
    n = len(seqs)
    n_unique = len(set(seqs))
    return {
        "uniqueness": n_unique / n if n > 0 else np.nan,
        "n_unique": n_unique,
        "n_total": n,
    }


# ============================================================
# Novelty / memorization (relative to real / training set)
# ============================================================

def novelty(gen_seqs, real_seqs, n_gen_sample=500, n_real_sample=2000,
            metric="hamming", seed=42):
    """
    For a random sample of generated sequences, find the distance to the
    NEAREST real sequence (min over a subsample of the real set — full
    real sets can be 10k+, so this is capped for tractability).

    Returns:
      - novelty_nn_dist_mean/median : normalized nearest-neighbor distance
        (higher = more novel, i.e. less similar to anything in real set)
      - memorization_rate : fraction of sampled gen sequences that are
        EXACT string matches to a real (training) sequence — checked
        against the FULL real set, not the subsample, since exact-match
        lookup is cheap (O(1) via a set).
    """
    rng = np.random.default_rng(seed)

    idx_gen = rng.choice(len(gen_seqs), size=min(n_gen_sample, len(gen_seqs)),
                          replace=False)
    gen_sample = [gen_seqs[i] for i in idx_gen]

    real_full_set = set(real_seqs)  # exact-match / memorization check
    exact_matches = sum(1 for s in gen_sample if s in real_full_set)

    idx_real = rng.choice(len(real_seqs), size=min(n_real_sample, len(real_seqs)),
                           replace=False)
    real_sample = [real_seqs[i] for i in idx_real]

    nn_dists = []
    for s in gen_sample:
        if metric == "hamming":
            best = min(
                sum(x != y for x, y in zip(s, r[:len(s)])) / len(s)
                for r in real_sample
            )
        elif metric == "edit":
            best = min(edit_distance(s, r) / max(len(s), len(r)) for r in real_sample)
        else:
            raise ValueError(f"Unknown metric: {metric}")
        nn_dists.append(best)

    nn_dists = np.array(nn_dists)
    return {
        "novelty_nn_dist_mean": nn_dists.mean(),
        "novelty_nn_dist_median": float(np.median(nn_dists)),
        "memorization_rate": exact_matches / len(gen_sample),
        "novelty_n_gen_sampled": len(gen_sample),
        "novelty_n_real_sampled": len(real_sample),
        "novelty_metric": metric,
    }


# ============================================================
# Main — run all metrics for one or more datasets
# ============================================================

def run_sequence_metrics(datasets, out_dir="metrics_results",
                          n_subsample=5000, kmer_k=6,
                          diversity_pairs=2000,
                          novelty_gen_sample=500, novelty_real_sample=2000,
                          dist_metric="hamming"):
    """
    datasets : list of dicts with keys:
                 name, real_path, gen_path,
                 pkl_split (optional), pkl_onehot (optional)
    Computes GC Wasserstein, k-mer JS divergence, diversity (real & gen),
    uniqueness (gen), and novelty/memorization (gen vs real) for each
    dataset, plus the same GC/k-mer/diversity numbers for a random
    baseline (for reference, same convention as motif_analysis.py).
    """
    os.makedirs(out_dir, exist_ok=True)
    all_rows = []

    for ds in datasets:
        name = ds["name"]
        print(f"\n{'='*60}\nDataset: {name}\n{'='*60}")

        real_seqs = load_sequences(
            ds["real_path"],
            pkl_split=ds.get("pkl_split", "train_data"),
            pkl_onehot=ds.get("pkl_onehot", True),
        )
        gen_seqs = load_sequences(ds["gen_path"])

        seq_len = len(real_seqs[0])
        rand_seqs = make_random_sequences(min(n_subsample, len(real_seqs)), seq_len)

        np.random.seed(42)
        real_sub = [real_seqs[i] for i in
                    np.random.choice(len(real_seqs), min(n_subsample, len(real_seqs)),
                                      replace=False)]
        gen_sub = [gen_seqs[i] for i in
                   np.random.choice(len(gen_seqs), min(n_subsample, len(gen_seqs)),
                                     replace=False)]

        print(f"  Using {len(real_sub)} real, {len(gen_sub)} gen, "
              f"{len(rand_seqs)} random seqs")

        row = {"dataset": name}

        print("  Computing GC content Wasserstein distance ...")
        row.update(gc_content_wasserstein(real_sub, gen_sub))

        print(f"  Computing {kmer_k}-mer spectrum shift (JS divergence) ...")
        row.update(kmer_spectrum_shift(real_sub, gen_sub, k=kmer_k))

        print("  Computing diversity (real) ...")
        div_real = diversity(real_sub, n_pairs=diversity_pairs, metric=dist_metric)
        row.update({f"real_{k}": v for k, v in div_real.items()})

        print("  Computing diversity (generated) ...")
        div_gen = diversity(gen_sub, n_pairs=diversity_pairs, metric=dist_metric)
        row.update({f"gen_{k}": v for k, v in div_gen.items()})

        print("  Computing uniqueness (generated) ...")
        row.update(uniqueness(gen_seqs))  # full set, not subsampled

        print("  Computing novelty / memorization (generated vs real) ...")
        row.update(novelty(gen_seqs, real_seqs,
                            n_gen_sample=novelty_gen_sample,
                            n_real_sample=novelty_real_sample,
                            metric=dist_metric))

        # random baseline, for reference (same idea as random FASTA in motif_analysis.py)
        print("  Computing random-baseline GC/k-mer/diversity (reference) ...")
        gc_rand = gc_content_wasserstein(real_sub, rand_seqs)
        row["gc_wasserstein_random"] = gc_rand["gc_wasserstein"]
        km_rand = kmer_spectrum_shift(real_sub, rand_seqs, k=kmer_k)
        row[f"kmer{kmer_k}_js_divergence_random"] = km_rand[f"kmer{kmer_k}_js_divergence"]

        all_rows.append(row)

        print(f"\n  {name} summary:")
        for k, v in row.items():
            if k == "dataset":
                continue
            print(f"    {k}: {v}")

    df = pd.DataFrame(all_rows)
    summary_path = os.path.join(out_dir, "sequence_metrics_summary.csv")
    df.to_csv(summary_path, index=False)
    print(f"\nGlobal summary -> {summary_path}")
    return df


# ============================================================
# CONFIG
# ============================================================

if __name__ == "__main__":

    DATASETS = [
        {
            "name": "Melanoma Enhancer",
            "real_path": "/home/hmuhammad/flow/data/DeepMEL2_data.pkl",
            "gen_path": "/home/hmuhammad/flow/lstm_mel_uncond.npy",
            "pkl_split": "train_data",
            "pkl_onehot": True,
        },
        {
            "name": "Fly Brain Enhancer",
            "real_path": "/home/hmuhammad/flow/data/DeepFlyBrain_data.pkl",
            "gen_path": "/home/hmuhammad/flow/lstm_fb_uncond.npy",
            "pkl_split": "train_data",
            "pkl_onehot": True,
        },
    ]

    run_sequence_metrics(
        datasets=DATASETS,
        out_dir="metrics_results",
        n_subsample=5000,          # sequences per set for GC/k-mer/diversity
        kmer_k=6,                  # k-mer size for spectrum shift
        diversity_pairs=2000,      # pairs sampled for diversity estimate
        novelty_gen_sample=500,    # gen sequences sampled for novelty check
        novelty_real_sample=2000,  # real sequences compared against per gen seq
        dist_metric="hamming",     # "hamming" (fixed-length, fast) or "edit"
    )