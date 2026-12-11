"""
Unified SEI-based evaluation for promoter generative models.

Runs the identical analysis over two (or more) sample files so the numbers
are directly comparable. Assumes every sample file was generated with the
test DataLoader in SEQUENTIAL order (shuffle=False).

Usage:
    python evaluation/compare_models.py \
        --samples data/allsamples_cnn.npy:CNN \
        --samples allsample_trans.npy:DFM-Transformer \
        --outdir figures/
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # repo root, so `architectures`, `utils`, `sampling` import
import argparse
import os

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader

from utils.promoter_dataset import PromoterDataset
from utils.sei import Sei
from utils.esm import upgrade_state_dict
from selene_sdk.utils import NonStrandSpecific

BASELINE = 0.004138  # genomic baseline H3K4me3, used for fold-above-baseline
SEI_BATCH = 128


# ----------------------------------------------------------------- SEI ------
def get_sei_profile(seq_one_hot, sei, device):
    """seq_one_hot: (B, L, >=4) float. Returns (B, 21907) numpy."""
    seq_one_hot = seq_one_hot[:, :, :4]
    B, L, _ = seq_one_hot.shape
    pad = torch.ones((B, 4, 1536), device=device) * 0.25
    sei_inp = torch.cat([pad, seq_one_hot.transpose(1, 2), pad], dim=2)
    with torch.no_grad():
        return sei(sei_inp).cpu().numpy()


def load_sei(device):
    sei = NonStrandSpecific(Sei(4096, 21907))
    sd = torch.load("data/promoter_design/best.sei.model.pth.tar",
                    map_location=device, weights_only=False)["state_dict"]
    sei.load_state_dict(upgrade_state_dict(sd, prefixes=["module."]))
    return sei.to(device).eval()


# ------------------------------------------------------------- reference ----
def compute_reference(sei, h3k4_idx, device, batch_size=256, num_workers=2):
    """Real test sequences + their conditioning signal, in SEQUENTIAL order."""
    test_ds = PromoterDataset(split="test", n_tsses=100000, rand_offset=0)
    loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                        num_workers=num_workers, pin_memory=True)

    h3k4, exp_trimmed, n = [], [], 0
    with torch.no_grad():
        for batch in loader:
            seq_one_hot = batch[:, :, :4].to(device)
            prof = get_sei_profile(seq_one_hot, sei, device)
            h3k4.append(prof[:, h3k4_idx].mean(axis=1))
            # experimental activity, trimming the 12bp edges as in the original
            sig = batch[:, 12:-12, 4].numpy()
            exp_trimmed.append((10.0 ** sig - 1.0).sum(axis=-1))
            n += batch.shape[0]
            print(f"  reference {n}", end="\r")
    print()
    return np.concatenate(h3k4), np.concatenate(exp_trimmed)


# --------------------------------------------------------------- samples ----
def score_samples(path, sei, h3k4_idx, device):
    """Returns (n_gen, n_seq) array of mean H3K4me3 per generated sequence."""
    samples = np.load(path)
    if samples.ndim != 3:
        raise ValueError(f"{path}: expected (n_gen, n_seq, L), got {samples.shape}")
    n_gen, n_seq, _ = samples.shape

    vals, counts = np.unique(samples, return_counts=True)
    print(f"  token counts {dict(zip(vals.tolist(), counts.tolist()))}")
    if (vals > 3).any():
        bad = counts[vals > 3].sum()
        print(f"  WARNING: {bad} non-ACGT tokens -> all-zero columns into SEI")

    out = np.zeros((n_gen, n_seq), dtype=np.float64)
    with torch.no_grad():
        for j in range(n_gen):
            for i in range(0, n_seq, SEI_BATCH):
                chunk = torch.as_tensor(samples[j, i:i + SEI_BATCH],
                                        dtype=torch.long, device=device)
                one_hot = torch.nn.functional.one_hot(chunk, num_classes=5).float()
                prof = get_sei_profile(one_hot, sei, device)
                out[j, i:i + SEI_BATCH] = prof[:, h3k4_idx].mean(axis=1)
            print(f"  generation {j + 1}/{n_gen} done")
    return out


# --------------------------------------------------------------- metrics ----
def metrics(pred, ref, exp_log):
    """pred: (n_gen, n_seq); ref: (n_seq,). All numbers reported per-generation."""
    n_gen = pred.shape[0]
    mse = np.array([((pred[i] - ref) ** 2).mean() for i in range(n_gen)])
    r_ref = np.array([np.corrcoef(pred[i], ref)[0, 1] for i in range(n_gen)])
    r_exp = np.array([np.corrcoef(pred[i], exp_log)[0, 1] for i in range(n_gen)])
    above = np.array([(pred[i] / BASELINE > 1).mean() * 100 for i in range(n_gen)])

    def ms(a):
        return a.mean(), a.std(ddof=1) / np.sqrt(len(a))

    return {
        "mse": ms(mse), "mse_all": mse,
        "r_vs_real": ms(r_ref),
        "r_vs_exp": ms(r_exp),
        "pct_above_baseline": ms(above),
        "mean_activity": ms(pred.mean(axis=1)),
    }


def percentile_bins(exp_log, n_bins=10):
    edges = np.quantile(exp_log, np.linspace(0, 1, n_bins + 1))
    edges[-1] += 1e-9
    return np.clip(np.digitize(exp_log, edges[1:-1]), 0, n_bins - 1)


# ----------------------------------------------------------------- plots ----
def plot_all(results, ref, exp_log, outdir):
    os.makedirs(outdir, exist_ok=True)
    colors = ["#E63946", "#2E86AB", "#457B9D", "#F4A261"]
    labels = list(results)

    # 1. scatter: designed vs real, one panel per model
    fig, axes = plt.subplots(1, len(labels), figsize=(5 * len(labels), 5),
                             squeeze=False)
    for ax, lab, c in zip(axes[0], labels, colors):
        x = results[lab]["pred"].mean(axis=0)
        ax.scatter(x, ref, s=12, alpha=0.5, c=c, edgecolors="black", linewidth=0.2)
        lims = [min(x.min(), ref.min()), max(x.max(), ref.max())]
        ax.plot(lims, lims, "k--", alpha=0.5, linewidth=1)
        r = np.corrcoef(x, ref)[0, 1]
        ax.set_title(f"{lab}  (r = {r:.3f})", fontsize=11)
        ax.set_xlabel("Designed sequences\nactivity prediction", fontsize=10)
        ax.set_ylabel("Human sequences\nactivity prediction", fontsize=10)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.grid(True, alpha=0.1, linestyle="--")
    fig.tight_layout()
    fig.savefig(f"{outdir}/compare_scatter.pdf", dpi=600, bbox_inches="tight")
    plt.close(fig)

    # 2. overlaid activity distributions
    fig, ax = plt.subplots(figsize=(8, 5))
    bins = np.linspace(0, max(ref.max(), max(results[l]["pred"].max() for l in labels)), 60)
    ax.hist(ref, bins=bins, alpha=0.55, label="Human promoters",
            color="gray", edgecolor="black", linewidth=0.3)
    for lab, c in zip(labels, colors):
        ax.hist(results[lab]["pred"][0], bins=bins, alpha=0.55, label=lab,
                color=c, edgecolor="black", linewidth=0.3)
    ax.axvline(BASELINE, color="red", linestyle="--", linewidth=1.5,
               label=f"genomic baseline ({BASELINE:.4f})")
    ax.set_xlabel("Predicted H3K4me3 activity", fontsize=11)
    ax.set_ylabel("Count", fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.2, linestyle="--")
    fig.tight_layout()
    fig.savefig(f"{outdir}/compare_activity_hist.pdf", dpi=600, bbox_inches="tight")
    plt.close(fig)

    # 3. activity vs targeted-expression percentile (the R boxplot, in matplotlib)
    b = percentile_bins(exp_log)
    groups = ["Human genome sequence"] + labels
    fig, ax = plt.subplots(figsize=(11, 6))
    width = 0.8 / len(groups)
    for gi, (name, c) in enumerate(zip(groups, ["gray"] + colors)):
        series = ref if gi == 0 else results[name]["pred"][0]
        data = [series[b == k] / BASELINE for k in range(10)]
        pos = np.arange(10) + (gi - (len(groups) - 1) / 2) * width
        bp = ax.boxplot(data, positions=pos, widths=width * 0.9,
                        showfliers=False, patch_artist=True,
                        medianprops=dict(color="black", linewidth=1))
        for patch in bp["boxes"]:
            patch.set_facecolor(c)
            patch.set_alpha(0.75)
        ax.plot([], [], color=c, linewidth=6, alpha=0.75, label=name)
    ax.set_xticks(np.arange(10))
    ax.set_xticklabels([f"{10*k}-{10*(k+1)}%" for k in range(10)],
                       rotation=45, ha="right", fontsize=9)
    ax.set_xlabel("Targeted promoter transcriptional activity (percentile)", fontsize=11)
    ax.set_ylabel("Promoter activity prediction\n(fold above baseline)", fontsize=11)
    ax.legend(fontsize=10, loc="upper left")
    ax.grid(True, axis="y", alpha=0.2, linestyle="--")
    fig.tight_layout()
    fig.savefig(f"{outdir}/compare_percentile_boxplot.pdf", dpi=600, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ main ----
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", action="append", required=True,
                    help="path/to/samples.npy:Label  (repeat per model)")
    ap.add_argument("--outdir", default="figures")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--cache", default="sei_cache.npz")
    args = ap.parse_args()

    device = args.device if torch.cuda.is_available() else "cpu"
    seifeatures = pd.read_csv("data/promoter_design/target.sei.names",
                              sep="|", header=None)
    h3k4_idx = seifeatures[1].str.strip().values == "H3K4me3"

    sei = load_sei(device)

    print("Scoring real test sequences...")
    ref, exp_raw = compute_reference(sei, h3k4_idx, device)
    exp_log = np.log10(1.0 + exp_raw)

    results = {}
    for spec in args.samples:
        path, _, label = spec.partition(":")
        label = label or os.path.basename(path)
        print(f"Scoring {label} ({path})...")
        results[label] = {"pred": score_samples(path, sei, h3k4_idx, device)}

    # ---- table
    rows = []
    for label, d in results.items():
        m = metrics(d["pred"], ref, exp_log)
        d["metrics"] = m
        rows.append({
            "model": label,
            "MSE": f"{m['mse'][0]:.5f} ± {m['mse'][1]:.5f}",
            "r vs real": f"{m['r_vs_real'][0]:.4f} ± {m['r_vs_real'][1]:.4f}",
            "r vs exp": f"{m['r_vs_exp'][0]:.4f} ± {m['r_vs_exp'][1]:.4f}",
            "% above baseline": f"{m['pct_above_baseline'][0]:.1f} ± {m['pct_above_baseline'][1]:.1f}",
            "mean activity": f"{m['mean_activity'][0]:.4f} ± {m['mean_activity'][1]:.4f}",
        })

    table = pd.DataFrame(rows)
    print("\n" + "=" * 100)
    print(f"Real test sequences: mean activity {ref.mean():.4f}, "
          f"{(ref / BASELINE > 1).mean() * 100:.1f}% above baseline, "
          f"r(exp) = {np.corrcoef(exp_log, ref)[0, 1]:.4f}")
    print("=" * 100)
    print(table.to_string(index=False))
    print("=" * 100)

    # pairwise MSE difference with a paired test across the shared generations
    labels = list(results)
    if len(labels) == 2:
        a, b = (results[l]["metrics"]["mse_all"] for l in labels)
        if len(a) == len(b):
            d = a - b
            se = d.std(ddof=1) / np.sqrt(len(d))
            print(f"\nMSE difference ({labels[0]} - {labels[1]}): "
                  f"{d.mean():+.5f} ± {se:.5f} (paired over {len(d)} generations)")
            print("  -> overlaps zero; no reliable difference"
                  if abs(d.mean()) < 2 * se else
                  "  -> difference exceeds 2 SE")

    os.makedirs(args.outdir, exist_ok=True)
    table.to_csv(f"{args.outdir}/comparison_table.csv", index=False)
    np.savez(args.cache, ref=ref, exp_log=exp_log,
             **{f"pred_{l}": results[l]["pred"] for l in results})
    plot_all(results, ref, exp_log, args.outdir)
    print(f"\nFigures and table written to {args.outdir}/; scores cached in {args.cache}")


if __name__ == "__main__":
    main()