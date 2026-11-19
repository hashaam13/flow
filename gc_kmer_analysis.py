"""
GC Content and K-mer Frequency Analysis
========================================
Compares real vs generated DNA sequences across:
  - GC content distributions
  - K-mer frequency distributions (k=1,2,3,4)

Usage
-----
Edit the CONFIG section at the bottom to point to your files,
then run:
    python gc_kmer_analysis.py

Inputs
------
Sequences can be supplied as:
  - .npy files  : integer arrays (0=A,1=C,2=G,3=T), shape (N, L)
  - .fasta files : standard FASTA
  - .txt files  : one sequence per line

Outputs
-------
  - gc_content_comparison.png
  - kmer_frequency_comparison.png
  - kmer_statistics.csv   (Jensen-Shannon divergence per k and dataset)
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from scipy.spatial.distance import jensenshannon
from scipy.stats import ks_2samp
from collections import Counter
from itertools import product
import csv
import pickle

# ============================================================
# Decoding
# ============================================================

INT_TO_NUC = {0: "A", 1: "C", 2: "G", 3: "T"}


def decode_sequences(arr):
    """Convert integer array (N, L) to list of strings."""
    sequences = []
    for row in arr:
        seq = "".join(INT_TO_NUC.get(int(i), "N") for i in row)
        sequences.append(seq)
    return sequences


# ============================================================
# Loading
# ============================================================

def load_sequences(path):
    """
    Load sequences from .npy, .fasta, or .txt file.
    Returns list of uppercase DNA strings.
    """
    ext = os.path.splitext(path)[1].lower()

    if ext == ".npy":
        arr = np.load(path)
        # clip any mask tokens (e.g. index 4) back to valid range
        arr = np.clip(arr, 0, 3)
        return decode_sequences(arr)

    if ext == ".pkl":
        with open(path, "rb") as f:            
            data = pickle.load(f) 
        return decode_sequences(np.argmax(data['train_data'],axis=-1)) 

    elif ext in (".fa", ".fasta"):
        seqs = []
        current = []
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


# ============================================================
# GC Content
# ============================================================

def gc_content(seq):
    """Fraction of G+C in a sequence."""
    if len(seq) == 0:
        return 0.0
    gc = sum(1 for c in seq if c in "GC")
    return gc / len(seq)


def compute_gc_list(sequences):
    return [gc_content(s) for s in sequences]


# ============================================================
# K-mer frequencies
# ============================================================

def kmer_freq(sequences, k):
    """
    Compute normalised k-mer frequency vector over all sequences.
    Returns (vocab list, frequency array).
    """
    vocab = ["".join(p) for p in product("ACGT", repeat=k)]
    counts = Counter()
    total = 0
    for seq in sequences:
        for i in range(len(seq) - k + 1):
            mer = seq[i:i + k]
            if all(c in "ACGT" for c in mer):
                counts[mer] += 1
                total += 1
    freq = np.array([counts.get(v, 0) for v in vocab], dtype=float)
    if total > 0:
        freq /= total
    return vocab, freq


# ============================================================
# Plotting helpers
# ============================================================

PALETTE = {
    "real":      "#2166ac",   # blue
    "generated": "#d73027",   # red
}

ALPHA = 0.6


def plot_gc_panel(ax, gc_real, gc_gen, title):
    """Single GC content panel."""
    bins = np.linspace(0, 1, 51)
    ax.hist(gc_real, bins=bins, density=True,
            color=PALETTE["real"],      alpha=ALPHA, label="Real")
    ax.hist(gc_gen,  bins=bins, density=True,
            color=PALETTE["generated"], alpha=ALPHA, label="Generated")

    # KS test
    stat, pval = ks_2samp(gc_real, gc_gen)

    ax.axvline(np.mean(gc_real), color=PALETTE["real"],
               linestyle="--", linewidth=1.2)
    ax.axvline(np.mean(gc_gen),  color=PALETTE["generated"],
               linestyle="--", linewidth=1.2)

    ax.set_title(f"{title}\nKS stat={stat:.3f}, p={pval:.2e}",
                 fontsize=10)
    ax.set_xlabel("GC Content")
    ax.set_ylabel("Density")
    ax.legend(fontsize=8)
    ax.set_xlim(0, 1)


def plot_kmer_panel(ax, vocab, freq_real, freq_gen, title, k):
    """Top-20 k-mer bar comparison panel."""
    # rank by real frequency
    top_idx = np.argsort(freq_real)[-20:][::-1]
    top_vocab = [vocab[i] for i in top_idx]
    top_real  = freq_real[top_idx]
    top_gen   = freq_gen[top_idx]

    x = np.arange(len(top_vocab))
    width = 0.4

    ax.bar(x - width / 2, top_real, width,
           color=PALETTE["real"],      alpha=ALPHA, label="Real")
    ax.bar(x + width / 2, top_gen,  width,
           color=PALETTE["generated"], alpha=ALPHA, label="Generated")

    js = jensenshannon(freq_real + 1e-10, freq_gen + 1e-10)
    ax.set_title(f"{title} ({k}-mer)\nJS divergence = {js:.4f}",
                 fontsize=10)
    ax.set_xticks(x)
    ax.set_xticklabels(top_vocab, rotation=45, ha="right", fontsize=7)
    ax.set_ylabel("Frequency")
    ax.legend(fontsize=8)


# ============================================================
# Main analysis
# ============================================================

def run_analysis(datasets, k_values, out_dir):
    """
    datasets : list of dicts, each with keys:
                 name        - short label used in plot titles
                 real_path   - path to real sequences file
                 gen_path    - path to generated sequences file

    k_values : list of ints, e.g. [1, 2, 3, 4]
    out_dir  : where to write figures and CSV
    """
    os.makedirs(out_dir, exist_ok=True)

    n_datasets = len(datasets)
    n_k        = len(k_values)

    # ----------------------------------------------------------
    # Load all sequences once
    # ----------------------------------------------------------
    print("Loading sequences ...")
    loaded = []
    for ds in datasets:
        print(f"  {ds['name']}  real  <- {ds['real_path']}")
        real_seqs = load_sequences(ds["real_path"])
        print(f"  {ds['name']}  gen   <- {ds['gen_path']}")
        gen_seqs  = load_sequences(ds["gen_path"])
        print(f"    real: {len(real_seqs)} seqs, "
              f"gen: {len(gen_seqs)} seqs")
        loaded.append((ds["name"], real_seqs, gen_seqs))

    # ----------------------------------------------------------
    # GC Content figure
    # ----------------------------------------------------------
    print("\nComputing GC content ...")
    fig_gc, axes_gc = plt.subplots(
        1, n_datasets,
        figsize=(5 * n_datasets, 4),
        squeeze=False
    )

    for col, (name, real_seqs, gen_seqs) in enumerate(loaded):
        gc_real = compute_gc_list(real_seqs)
        gc_gen  = compute_gc_list(gen_seqs)
        plot_gc_panel(axes_gc[0, col], gc_real, gc_gen, name)

    fig_gc.suptitle("GC Content Distribution: Real vs Generated",
                    fontsize=13, fontweight="bold", y=1.02)
    fig_gc.tight_layout()
    gc_path = os.path.join(out_dir, "gc_content_comparison.png")
    fig_gc.savefig(gc_path, dpi=150, bbox_inches="tight")
    print(f"  Saved -> {gc_path}")
    plt.close(fig_gc)

    # ----------------------------------------------------------
    # K-mer figure  (one row per k, one column per dataset)
    # ----------------------------------------------------------
    print("\nComputing k-mer frequencies ...")

    fig_km, axes_km = plt.subplots(
        n_k, n_datasets,
        figsize=(6 * n_datasets, 4 * n_k),
        squeeze=False
    )

    stats_rows = []   # for CSV

    for row, k in enumerate(k_values):
        for col, (name, real_seqs, gen_seqs) in enumerate(loaded):
            vocab, freq_real = kmer_freq(real_seqs, k)
            _,     freq_gen  = kmer_freq(gen_seqs,  k)

            plot_kmer_panel(
                axes_km[row, col],
                vocab, freq_real, freq_gen,
                name, k
            )

            js  = jensenshannon(freq_real + 1e-10, freq_gen + 1e-10)
            pcc = np.corrcoef(freq_real, freq_gen)[0, 1]
            stats_rows.append({
                "dataset": name,
                "k":       k,
                "JS_divergence":  round(float(js),  6),
                "Pearson_r":      round(float(pcc), 6),
            })
            print(f"  {name} | {k}-mer | JS={js:.4f} | r={pcc:.4f}")

    fig_km.suptitle("K-mer Frequency: Real vs Generated",
                    fontsize=13, fontweight="bold", y=1.01)
    fig_km.tight_layout()
    km_path = os.path.join(out_dir, "kmer_frequency_comparison.png")
    fig_km.savefig(km_path, dpi=150, bbox_inches="tight")
    print(f"  Saved -> {km_path}")
    plt.close(fig_km)

    # ----------------------------------------------------------
    # CSV summary
    # ----------------------------------------------------------
    csv_path = os.path.join(out_dir, "kmer_statistics.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["dataset", "k", "JS_divergence", "Pearson_r"]
        )
        writer.writeheader()
        writer.writerows(stats_rows)
    print(f"\nStatistics saved -> {csv_path}")
    print("\nDone.")


# ============================================================
# CONFIG — edit this section
# ============================================================

if __name__ == "__main__":

    # List your datasets here.
    # Each entry needs:
    #   name      : label shown in plots
    #   real_path : real sequences (npy / fasta / txt)
    #   gen_path  : generated sequences (npy / fasta / txt)
    #
    # For enhancers you likely want to pool all generated classes
    # into one file before running, OR add one entry per class.
    # For promoters point to the test set fasta/npy.

    #DATASETS = [
    #    {        "name":      "Melanoma Enhancer",            "real_path": "/home/hmuhammad/flow/data/DeepMEL2_data.pkl",            "gen_path":  "/home/hmuhammad/flow/output_samples/mel_uncond_masked_1450_100_0.npy", },
    #    {           "name":      "Fly Brain Enhancer",            "real_path": "/home/hmuhammad/flow/data/DeepFlyBrain_data.pkl",        "gen_path":  "/home/hmuhammad/flow/output_samples/fb_uncond_masked_1450_100_0.npy",        },
    #]
    DATASETS = [
        {        "name":      "Melanoma Enhancer",            "real_path": "/home/hmuhammad/flow/data/DeepMEL2_data.pkl",            "gen_path":  "/home/hmuhammad/flow/output_samples/mel_uncond_masked_trans.npy", },
        {           "name":      "Fly Brain Enhancer",            "real_path": "/home/hmuhammad/flow/data/DeepFlyBrain_data.pkl",        "gen_path":  "/home/hmuhammad/flow/output_samples/flybrain_uncond_masked_trans.npy",        },
    ]

    #DATASETS = [
    #    {        "name":      "Melanoma Enhancer",            "real_path": "/home/hmuhammad/flow/data/DeepMEL2_data.pkl",            "gen_path":  "/home/hmuhammad/flow/random_dna_sequences.npy", },
    #    {           "name":      "Fly Brain Enhancer",            "real_path": "/home/hmuhammad/flow/data/DeepFlyBrain_data.pkl",        "gen_path":  "/home/hmuhammad/flow/random_dna_sequences.npy",        },
    #]
    #DATASETS = [
    #    {        "name":      "Melanoma Enhancer",            "real_path": "/home/hmuhammad/flow/data/DeepMEL2_data.pkl",            "gen_path":  "/home/hmuhammad/flow/lstm_mel_uncond.npy", },
    #    {           "name":      "Fly Brain Enhancer",            "real_path": "/home/hmuhammad/flow/data/DeepFlyBrain_data.pkl",        "gen_path":  "/home/hmuhammad/flow/lstm_fb_uncond.npy",      },
    #]


    K_VALUES = [1, 2, 3, 4, 5, 6]   # which k-mers to compute

    OUTPUT_DIR = "gc_kmer_results"

    run_analysis(DATASETS, K_VALUES, OUTPUT_DIR)