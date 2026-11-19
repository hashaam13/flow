"""
Motif Enrichment Analysis
==========================
Compares transcription factor binding site enrichment between
real and generated DNA sequences using FIMO (from the MEME suite)
against the JASPAR 2024 core vertebrate or insect motif database.

Pipeline
--------
1. Convert sequences to FASTA
2. Run FIMO on real and generated sequences
3. Parse FIMO output
4. Compare motif hit rates: real vs generated vs random
5. Plot top enriched / depleted motifs
6. Save CSV summary

Requirements
------------
- MEME Suite installed (fimo command available)
  Install: https://meme-suite.org/meme/doc/install.html
  Or via conda: conda install -c bioconda meme

- JASPAR motif database (.meme format)
  Download vertebrate:
    wget https://jaspar.elixir.lu/download/data/2024/CORE/JASPAR2024_CORE_vertebrates_non-redundant_pfms_meme.txt
  Download insect (for fly brain):
    wget https://jaspar.elixir.lu/download/data/2024/CORE/JASPAR2024_CORE_insects_non-redundant_pfms_meme.txt

Usage
-----
Edit CONFIG section at the bottom and run:
    python motif_analysis.py
"""

import os
import subprocess
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy.stats import fisher_exact
from statsmodels.stats.multitest import multipletests
import csv

# ============================================================
# Decoding / loading  (same as gc_kmer_analysis.py)
# ============================================================

INT_TO_NUC = {0: "A", 1: "C", 2: "G", 3: "T"}


def decode_sequences(arr):
    return [
        "".join(INT_TO_NUC.get(int(i), "N") for i in row)
        for row in arr
    ]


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


def make_random_sequences(n, length):
    nucs = np.array(["A", "C", "G", "T"])
    return [
        "".join(nucs[np.random.choice(4, size=length)])
        for _ in range(n)
    ]


# ============================================================
# FASTA writing
# ============================================================

def write_fasta(sequences, path, prefix="seq"):
    """Write list of DNA strings to a FASTA file."""
    with open(path, "w") as f:
        for i, seq in enumerate(sequences):
            f.write(f">{prefix}_{i}\n{seq}\n")
    print(f"  Written {len(sequences)} sequences -> {path}")


# ============================================================
# FIMO runner
# ============================================================

def run_fimo(motif_db, fasta_path, out_dir, pval_thresh=1e-4):
    """
    Run FIMO and return the output directory path.
    Skips if output already exists.
    """
    os.makedirs(out_dir, exist_ok=True)
    tsv_path = os.path.join(out_dir, "fimo.tsv")

    if os.path.exists(tsv_path):
        print(f"  FIMO output exists, skipping -> {tsv_path}")
        return out_dir

    cmd = [
        "fimo",
        "--thresh", str(pval_thresh),
        "--oc",    out_dir,
        "--no-qvalue",          # faster, we do our own FDR
        motif_db,
        fasta_path
    ]
    print(f"  Running: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True)

    if result.returncode != 0:
        print("  FIMO stderr:", result.stderr[:500])
        raise RuntimeError("FIMO failed — see stderr above")

    print(f"  FIMO done -> {out_dir}")
    return out_dir


# ============================================================
# FIMO output parser
# ============================================================

def parse_fimo_tsv(fimo_dir):
    """
    Parse fimo.tsv and return a DataFrame with columns:
      motif_id, motif_alt_id, sequence_name, p-value, q-value
    Returns empty DataFrame if file missing or empty.
    """
    tsv = os.path.join(fimo_dir, "fimo.tsv")
    if not os.path.exists(tsv):
        return pd.DataFrame()

    rows = []
    with open(tsv) as f:
        for line in f:
            if line.startswith("#") or line.strip() == "":
                continue
            parts = line.strip().split("\t")
            if parts[0] == "motif_id":
                continue        # header line
            if len(parts) < 9:
                continue
            rows.append({
                "motif_id":      parts[0],
                "motif_name":    parts[1],
                "sequence_name": parts[2],
                "pvalue":        float(parts[7]),
            })

    return pd.DataFrame(rows)


# ============================================================
# Hit rate computation
# ============================================================

def compute_hit_rates(fimo_df, n_sequences):
    """
    For each motif, compute the fraction of sequences that contain
    at least one significant hit.
    Returns dict {motif_id: (motif_name, hit_rate)}
    """
    if fimo_df.empty:
        return {}

    # one hit per (motif, sequence) — deduplicate
    hits = (
        fimo_df
        .drop_duplicates(subset=["motif_id", "sequence_name"])
        .groupby(["motif_id", "motif_name"])
        .size()
        .reset_index(name="hit_count")
    )
    hits["hit_rate"] = hits["hit_count"] / n_sequences
    return {
        row["motif_id"]: (row["motif_name"], row["hit_rate"])
        for _, row in hits.iterrows()
    }


# ============================================================
# Statistical comparison
# ============================================================

def compare_hit_rates(real_df, gen_df, n_real, n_gen, alpha=0.05):
    """
    For each motif found in either set, run Fisher's exact test
    comparing real vs generated hit rates.
    Returns a sorted DataFrame.
    """
    real_hits = compute_hit_rates(real_df, n_real)
    gen_hits  = compute_hit_rates(gen_df,  n_gen)

    all_motifs = set(real_hits) | set(gen_hits)
    rows = []

    for motif_id in all_motifs:
        name_r, rate_r = real_hits.get(motif_id, ("", 0.0))
        name_g, rate_g = gen_hits.get(motif_id,  ("", 0.0))
        name = name_r or name_g

        r_hits = int(round(rate_r * n_real))
        g_hits = int(round(rate_g * n_gen))

        table = [
            [r_hits,         n_real - r_hits],
            [g_hits,         n_gen  - g_hits],
        ]
        _, pval = fisher_exact(table)

        rows.append({
            "motif_id":    motif_id,
            "motif_name":  name,
            "rate_real":   round(rate_r, 6),
            "rate_gen":    round(rate_g, 6),
            "log2FC":      round(
                np.log2((rate_g + 1e-6) / (rate_r + 1e-6)), 4
            ),
            "pvalue":      pval,
        })

    df = pd.DataFrame(rows)
    if df.empty:
        return df

    # FDR correction
    _, qvals, _, _ = multipletests(df["pvalue"], method="fdr_bh")
    df["qvalue"] = qvals
    df["significant"] = df["qvalue"] < alpha

    return df.sort_values("log2FC", ascending=False).reset_index(drop=True)


# ============================================================
# Plotting
# ============================================================

PALETTE = {
    "enriched":  "#d73027",
    "depleted":  "#2166ac",
    "neutral":   "#aaaaaa",
    "random":    "#4dac26",
}


def plot_motif_comparison(df, title, out_path, top_n=30):
    """
    Horizontal bar chart of log2FC for top enriched + depleted motifs.
    Significant hits are coloured; non-significant are grey.
    """
    if df.empty:
        print(f"  No motifs to plot for {title}")
        return

    sig  = df[df["significant"]]
    enr  = sig[sig["log2FC"] > 0].head(top_n // 2)
    dep  = sig[sig["log2FC"] < 0].tail(top_n // 2)
    plot_df = pd.concat([enr, dep]).sort_values("log2FC", ascending=True)

    if plot_df.empty:
        # fall back to top by absolute log2FC regardless of significance
        plot_df = df.reindex(
            df["log2FC"].abs().nlargest(top_n).index
        ).sort_values("log2FC", ascending=True)

    colors = [
        PALETTE["enriched"] if r > 0 else PALETTE["depleted"]
        for r in plot_df["log2FC"]
    ]

    fig, ax = plt.subplots(figsize=(8, max(4, len(plot_df) * 0.35)))
    bars = ax.barh(
        plot_df["motif_name"],
        plot_df["log2FC"],
        color=colors, alpha=0.8
    )
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("log₂ Fold Change (Generated / Real)")
    ax.set_title(title, fontsize=11, fontweight="bold")

    enr_patch = mpatches.Patch(color=PALETTE["enriched"], label="Enriched in generated")
    dep_patch = mpatches.Patch(color=PALETTE["depleted"], label="Depleted in generated")
    ax.legend(handles=[enr_patch, dep_patch], fontsize=9)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"  Saved -> {out_path}")
    plt.close(fig)


def plot_hit_rate_scatter(df, title, out_path):
    """
    Scatter plot of real hit rate vs generated hit rate per motif.
    Points on the diagonal = perfectly preserved.
    """
    if df.empty:
        return

    fig, ax = plt.subplots(figsize=(6, 6))

    colors = np.where(df["log2FC"] > 0,
                      PALETTE["enriched"], PALETTE["depleted"])
    ax.scatter(df["rate_real"], df["rate_gen"],
               c=colors, alpha=0.5, s=20)

    # diagonal
    lim = max(df["rate_real"].max(), df["rate_gen"].max()) * 1.05
    ax.plot([0, lim], [0, lim], "k--", linewidth=0.8)

    ax.set_xlabel("Hit rate — Real sequences")
    ax.set_ylabel("Hit rate — Generated sequences")
    ax.set_title(title, fontsize=11, fontweight="bold")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"  Saved -> {out_path}")
    plt.close(fig)


# ============================================================
# Main
# ============================================================

def run_motif_analysis(datasets, motif_db, out_dir,
                       fimo_pval=1e-4, n_subsample=5000):
    """
    datasets : list of dicts with keys:
                 name, real_path, gen_path,
                 pkl_split (optional), pkl_onehot (optional)
    motif_db : path to JASPAR .meme file
    out_dir  : output directory
    fimo_pval: p-value threshold for FIMO
    n_subsample: max sequences to use (FIMO is slow on large sets)
    """
    os.makedirs(out_dir, exist_ok=True)
    fasta_dir = os.path.join(out_dir, "fastas")
    fimo_dir  = os.path.join(out_dir, "fimo_runs")
    os.makedirs(fasta_dir, exist_ok=True)
    os.makedirs(fimo_dir,  exist_ok=True)

    all_stats = []

    for ds in datasets:
        name = ds["name"]
        print(f"\n{'='*60}")
        print(f"Dataset: {name}")
        print(f"{'='*60}")

        # ---- load --------------------------------------------
        real_seqs = load_sequences(
            ds["real_path"],
            pkl_split=ds.get("pkl_split", "train_data"),
            pkl_onehot=ds.get("pkl_onehot", True)
        )
        gen_seqs = load_sequences(ds["gen_path"])

        seq_len   = len(real_seqs[0])
        rand_seqs = make_random_sequences(
            min(n_subsample, len(real_seqs)), seq_len
        )

        # subsample for speed
        np.random.seed(42)
        real_sub = [real_seqs[i] for i in
                    np.random.choice(len(real_seqs),
                                     min(n_subsample, len(real_seqs)),
                                     replace=False)]
        gen_sub  = [gen_seqs[i] for i in
                    np.random.choice(len(gen_seqs),
                                     min(n_subsample, len(gen_seqs)),
                                     replace=False)]

        n_real = len(real_sub)
        n_gen  = len(gen_sub)
        n_rand = len(rand_seqs)

        print(f"  Using {n_real} real, {n_gen} gen, {n_rand} random seqs")

        # ---- write FASTAs ------------------------------------
        slug = name.lower().replace(" ", "_")

        real_fa  = os.path.join(fasta_dir, f"{slug}_real.fa")
        gen_fa   = os.path.join(fasta_dir, f"{slug}_gen.fa")
        rand_fa  = os.path.join(fasta_dir, f"{slug}_random.fa")

        write_fasta(real_sub,  real_fa,  prefix="real")
        write_fasta(gen_sub,   gen_fa,   prefix="gen")
        write_fasta(rand_seqs, rand_fa,  prefix="rand")

        # ---- run FIMO ----------------------------------------
        print("\nRunning FIMO on real sequences ...")
        real_fimo_dir = run_fimo(motif_db, real_fa,
                                 os.path.join(fimo_dir, f"{slug}_real"),
                                 fimo_pval)

        print("Running FIMO on generated sequences ...")
        gen_fimo_dir  = run_fimo(motif_db, gen_fa,
                                 os.path.join(fimo_dir, f"{slug}_gen"),
                                 fimo_pval)

        print("Running FIMO on random sequences ...")
        rand_fimo_dir = run_fimo(motif_db, rand_fa,
                                 os.path.join(fimo_dir, f"{slug}_random"),
                                 fimo_pval)

        # ---- parse -------------------------------------------
        print("\nParsing FIMO output ...")
        real_df  = parse_fimo_tsv(real_fimo_dir)
        gen_df   = parse_fimo_tsv(gen_fimo_dir)
        rand_df  = parse_fimo_tsv(rand_fimo_dir)

        print(f"  Real hits:      {len(real_df)}")
        print(f"  Generated hits: {len(gen_df)}")
        print(f"  Random hits:    {len(rand_df)}")

        # ---- compare -----------------------------------------
        print("\nComparing real vs generated ...")
        cmp_gen  = compare_hit_rates(real_df, gen_df,  n_real, n_gen)

        print("Comparing real vs random ...")
        cmp_rand = compare_hit_rates(real_df, rand_df, n_real, n_rand)

        # ---- summary stats -----------------------------------
        if not cmp_gen.empty:
            n_sig_gen  = cmp_gen["significant"].sum()
            n_enr_gen  = (cmp_gen["significant"] & (cmp_gen["log2FC"] > 0)).sum()
            n_dep_gen  = (cmp_gen["significant"] & (cmp_gen["log2FC"] < 0)).sum()
            n_sig_rand = cmp_rand["significant"].sum() if not cmp_rand.empty else 0

            print(f"\n  {name} — Generated vs Real:")
            print(f"    Total motifs tested : {len(cmp_gen)}")
            print(f"    Significant (FDR<5%): {n_sig_gen}")
            print(f"    Enriched in gen     : {n_enr_gen}")
            print(f"    Depleted in gen     : {n_dep_gen}")
            print(f"    Sig in random       : {n_sig_rand}  "
                  f"(expect large — random lacks regulatory motifs)")

            all_stats.append({
                "dataset":           name,
                "n_motifs_tested":   len(cmp_gen),
                "n_sig_gen":         int(n_sig_gen),
                "n_enriched_gen":    int(n_enr_gen),
                "n_depleted_gen":    int(n_dep_gen),
                "n_sig_random":      int(n_sig_rand),
            })

        # ---- plots -------------------------------------------
        ds_out = os.path.join(out_dir, slug)
        os.makedirs(ds_out, exist_ok=True)

        plot_motif_comparison(
            cmp_gen,
            f"{name}: Motif Enrichment — Generated vs Real",
            os.path.join(ds_out, "motif_enrichment_gen_vs_real.png")
        )

        plot_hit_rate_scatter(
            cmp_gen,
            f"{name}: Hit Rate Scatter — Generated vs Real",
            os.path.join(ds_out, "motif_scatter_gen_vs_real.png")
        )

        if not cmp_rand.empty:
            plot_motif_comparison(
                cmp_rand,
                f"{name}: Motif Enrichment — Random vs Real",
                os.path.join(ds_out, "motif_enrichment_rand_vs_real.png")
            )

        # ---- save per-dataset CSV ----------------------------
        if not cmp_gen.empty:
            csv_path = os.path.join(ds_out, "motif_comparison.csv")
            cmp_gen.to_csv(csv_path, index=False)
            print(f"  Detailed results -> {csv_path}")

    # ---- global summary CSV ----------------------------------
    if all_stats:
        summary_path = os.path.join(out_dir, "motif_summary.csv")
        with open(summary_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=all_stats[0].keys())
            writer.writeheader()
            writer.writerows(all_stats)
        print(f"\nGlobal summary -> {summary_path}")

    print("\nMotif analysis complete.")


# ============================================================
# CONFIG
# ============================================================

if __name__ == "__main__":

    # Path to JASPAR motif database in MEME format.
    # For melanoma (human) use vertebrates db.
    # For fly brain use insects db.
    # Download both and point to whichever fits the dataset.
    #MOTIF_DB = (   "/home/hmuhammad/flow/"    "JASPAR2024_CORE_vertebrates_non-redundant_pfms_meme.txt")
    MOTIF_DB = (   "/home/hmuhammad/flow/JASPAR2024_CORE_insects_non-redundant_pfms_meme.txt")

    DATASETS = [
        {
            "name":       "Melanoma Enhancer",
            "real_path":  "/home/hmuhammad/flow/data/DeepMEL2_data.pkl",
            "gen_path":   "/home/hmuhammad/flow/lstm_mel_uncond.npy",
            "pkl_split":  "train_data",
            "pkl_onehot": True,
        },
        {
            "name":       "Fly Brain Enhancer",
            "real_path":  "/home/hmuhammad/flow/data/DeepFlyBrain_data.pkl",
            "gen_path":   "/home/hmuhammad/flow/lstm_fb_uncond.npy",
            "pkl_split":  "train_data",
            "pkl_onehot": True,
        },
    ]

    run_motif_analysis(
        datasets=[DATASETS[1]],
        motif_db=MOTIF_DB,
        out_dir="motif_results",
        fimo_pval=1e-4,      # FIMO p-value threshold
        n_subsample=5000,    # sequences per set (FIMO is slow on >10k)
    )