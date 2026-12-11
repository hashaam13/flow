"""
Evaluate the signal-conditioned LSTM promoter samples with Sei.

Main metric (same as the promoter DFM evaluation): for every test promoter,
the Sei-predicted H3K4me3 activity (mean over the H3K4me3 tracks) of the
GENERATED sequence is compared with that of the REAL promoter whose signal
was used as the condition. The MSE is computed per independent set and then
averaged over sets (mean +- standard error of the mean).

Inputs are the files written by lstm_promoter_generate.py:
    <prefix>_generated.npy  [n_sets, N, 1024]  tokens in 0-3
    <prefix>_real.npy       [N, 1024]          real test sequences, same row order
Generation used shuffle=False, so generated[k, i] is paired with real[i]. The
real file is loaded directly, so there is no dataset reload and no shuffle
seed to keep in sync (the DFM notebook relied on a seeded shuffled loader).

Differences from the DFM notebook, all deliberate:
  - tokens are one-hot encoded with 4 classes (the LSTM has no mask token)
  - only the H3K4me3 mean per sequence is kept in memory, not the full
    21,907-dim Sei profile (the notebook held ~6.6 GB of float64 for this)
  - the MSE standard error is std(ddof=1)/sqrt(n_sets); for 5 sets this equals
    the notebook's np.std(acc)/np.sqrt(4)

Run from the DFM repo root: it needs selene_sdk, utils/sei.py, utils/esm.py
and data/promoter_design/{target.sei.names,best.sei.model.pth.tar}.

Usage:
    python evaluation/lstm_promoter_eval.py \
        --generated_path output_samples_promoter/promoter_lstm_generated.npy

    # also save the real-vs-designed scatter (correlation) figure
    python evaluation/lstm_promoter_eval.py --generated_path ....npy --plot
"""

import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # repo root, so `architectures`, `utils`, `sampling` import
import argparse
import json
import os

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from selene_sdk.utils import NonStrandSpecific

from utils.esm import upgrade_state_dict
from utils.sei import Sei

SEI_LENGTH = 4096
N_SEI_FEATURES = 21907


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--generated_path", type=str, required=True, help="[n_sets, N, 1024] .npy from lstm_promoter_generate.py")
    p.add_argument("--real_path", type=str, default=None, help="[N, 1024] .npy; default: <prefix>_real.npy next to --generated_path")
    p.add_argument("--sei_dir", type=str, default="data/promoter_design")
    p.add_argument("--batch_size", type=int, default=128, help="sequences per Sei forward pass")
    p.add_argument("--threshold", type=float, default=0.8, help="activity threshold for the 'count above' summary")
    p.add_argument("--output_dir", type=str, default=None, help="default: directory of --generated_path")
    p.add_argument("--plot", action="store_true", help="save the real-vs-designed scatter figure")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default=None)
    return p


def load_sei(sei_dir: str, device: str) -> torch.nn.Module:
    sei = NonStrandSpecific(Sei(SEI_LENGTH, N_SEI_FEATURES))
    state = torch.load(os.path.join(sei_dir, "best.sei.model.pth.tar"), map_location=device, weights_only=False)["state_dict"]
    sei.load_state_dict(upgrade_state_dict(state, prefixes=["module."]))
    sei.to(device)
    sei.eval()
    return sei


@torch.no_grad()
def sei_h3k4me3(tokens: np.ndarray, sei, h3k4_idx: np.ndarray, device: str, batch_size: int) -> np.ndarray:
    """tokens [N, L] ints in 0-3 -> [N] mean predicted H3K4me3 activity.
    Input construction is identical to the DFM get_sei_profile: the sequence
    is padded with 0.25 on both sides to Sei's 4096-bp input."""
    N, L = tokens.shape
    pad = (SEI_LENGTH - L) // 2
    assert L + 2 * pad == SEI_LENGTH, f"sequence length {L} cannot be padded to {SEI_LENGTH}"
    scores = np.zeros(N, dtype=np.float64)
    for i in range(0, N, batch_size):
        batch = torch.as_tensor(tokens[i : i + batch_size], dtype=torch.long, device=device)
        one_hot = F.one_hot(batch, num_classes=4).float()  # (B, L, 4)
        B = one_hot.shape[0]
        sei_inp = torch.cat(
            [
                torch.ones((B, 4, pad), device=device) * 0.25,
                one_hot.transpose(1, 2),
                torch.ones((B, 4, pad), device=device) * 0.25,
            ],
            dim=2,
        )  # (B, 4, 4096)
        sei_out = sei(sei_inp).cpu().numpy()  # (B, 21907)
        scores[i : i + B] = sei_out[:, h3k4_idx].mean(axis=1)
    return scores


def save_scatter(gen_mean: np.ndarray, real: np.ndarray, corr: float, path: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 1, figsize=(5, 5))
    ax.scatter(gen_mean, real, s=15, alpha=0.6, edgecolors="black", linewidth=0.3, c="#2E86AB")
    lims = [min(gen_mean.min(), real.min()), max(gen_mean.max(), real.max())]
    ax.plot(lims, lims, "k--", alpha=0.5, linewidth=1, label="y = x")
    ax.set_xlabel("Designed sequences\ntranscriptional activity prediction", fontsize=10, labelpad=10)
    ax.set_ylabel("Human sequences\ntranscriptional activity prediction", fontsize=10, labelpad=10)
    ax.text(
        0.05, 0.95, f"r = {corr:.3f}", transform=ax.transAxes, fontsize=10, verticalalignment="top",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8, edgecolor="gray"),
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, alpha=0.1, linestyle="--")
    plt.tight_layout()
    fig.savefig(path, dpi=600, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def main():
    args = build_arg_parser().parse_args()
    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Using {'GPU' if device.startswith('cuda') else 'CPU'}")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    real_path = args.real_path or args.generated_path.replace("_generated.npy", "_real.npy")
    if real_path == args.generated_path:
        raise ValueError("Could not derive the real-sequence file; pass --real_path")
    generated = np.load(args.generated_path)  # (n_sets, N, L)
    real = np.load(real_path)  # (N, L)
    if generated.ndim != 3 or real.ndim != 2 or generated.shape[1:] != real.shape:
        raise ValueError(f"Shape mismatch: generated {generated.shape} vs real {real.shape}; expected (n_sets, N, L) and (N, L)")
    if generated.min() < 0 or generated.max() > 3:
        raise ValueError(f"generated tokens must be in 0-3, found [{generated.min()}, {generated.max()}]")
    n_sets, N, L = generated.shape
    print(f"generated {generated.shape} | real {real.shape}")

    seifeatures = pd.read_csv(os.path.join(args.sei_dir, "target.sei.names"), sep="|", header=None)
    h3k4_idx = seifeatures[1].str.strip().values == "H3K4me3"
    print(f"H3K4me3 tracks: {int(h3k4_idx.sum())}")
    sei = load_sei(args.sei_dir, device)

    real_scores = sei_h3k4me3(real, sei, h3k4_idx, device, args.batch_size)  # (N,)
    gen_scores = np.zeros((n_sets, N))
    for k in range(n_sets):
        print(f"scoring set {k + 1}/{n_sets}")
        gen_scores[k] = sei_h3k4me3(generated[k], sei, h3k4_idx, device, args.batch_size)

    # ----- main metric: MSE per set, then mean +- standard error ----------- #
    mse_per_set = ((gen_scores - real_scores[None, :]) ** 2).mean(axis=1)  # (n_sets,)
    mean_mse = float(mse_per_set.mean())
    stderr_mse = float(mse_per_set.std(ddof=1) / np.sqrt(n_sets)) if n_sets > 1 else float("nan")

    # ----- secondary summaries --------------------------------------------- #
    gen_mean = gen_scores.mean(axis=0)  # mean over sets, per test sequence
    corr = float(np.corrcoef(gen_mean, real_scores)[0, 1])
    n_real_above = int((real_scores > args.threshold).sum())
    n_gen_above = int((gen_scores > args.threshold).sum())

    print("\n" + "=" * 60)
    print(f"real range: [{real_scores.min():.6f}, {real_scores.max():.6f}]")
    for k in range(n_sets):
        print(f"set {k} range: [{gen_scores[k].min():.6f}, {gen_scores[k].max():.6f}]  MSE = {mse_per_set[k]:.6f}")
    print(f"count > {args.threshold} | real: {n_real_above}  generated (all sets): {n_gen_above}")
    print(f"Pearson r (mean over sets vs real): {corr:.4f}")
    print(f"\nMSE per set: {mse_per_set.tolist()}")
    print(f"Mean MSE: {mean_mse:.6f}  StdErr: {stderr_mse:.6f}")
    print("=" * 60)

    # ----- save ------------------------------------------------------------ #
    out_dir = args.output_dir or os.path.dirname(os.path.abspath(args.generated_path))
    os.makedirs(out_dir, exist_ok=True)
    prefix = os.path.basename(args.generated_path).replace("_generated.npy", "")
    results = {
        "generated_path": args.generated_path,
        "real_path": real_path,
        "n_sets": n_sets,
        "n_sequences": N,
        "mse_per_set": mse_per_set.tolist(),
        "mean_mse": mean_mse,
        "stderr_mse": stderr_mse,
        "pearson_r_mean_over_sets": corr,
        "threshold": args.threshold,
        "count_above_threshold_real": n_real_above,
        "count_above_threshold_generated_all_sets": n_gen_above,
    }
    json_path = os.path.join(out_dir, f"{prefix}_eval.json")
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)
    npz_path = os.path.join(out_dir, f"{prefix}_sei_h3k4me3.npz")
    np.savez(npz_path, generated=gen_scores, real=real_scores)  # (n_sets, N), (N,)
    print(f"Saved {json_path} and {npz_path}")

    if args.plot:
        fig_path = os.path.join(out_dir, f"{prefix}_h3k4me3_correlation.pdf")
        save_scatter(gen_mean, real_scores, corr, fig_path)
        print(f"Saved {fig_path}")


if __name__ == "__main__":
    main()