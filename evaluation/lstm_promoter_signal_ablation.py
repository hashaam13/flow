"""
Signal-ablation diagnostic for the promoter LSTM (no training, no sampling).

Question: how much does the model's likelihood actually use the transcription
signal? For every sequence we compute the teacher-forced cross-entropy (the
same quantity as val_loss) under three conditions:

    true      the sequence's own signal
    shuffled  the signal of a different sequence (a cyclic permutation inside
              each batch, so nobody keeps their own signal) -- in-distribution
              but uninformative about this sequence
    zeroed    an all-zero signal (a "no information" reference)

CE(shuffled) - CE(true) is the loss the model pays for being given the wrong
signal, i.e. how much it relies on the signal. If it is ~0 (compare it with
its standard error), the model ignores the signal in the likelihood sense,
which would explain a weak MSE. Pass several checkpoints to compare them (for
example the 3.7M run and the 13M run) in one go.

The loss is also broken down by position (--n_bins bins along the sequence),
so you can see whether prediction quality or signal use changes along the 1024
bp, which is the place to look for a length effect.

Use the "valid" split (default): it is not used for the MSE evaluation. If you
pass --max_samples the sequences are drawn at random (seeded), because the
dataset is not guaranteed to be in random order.

Usage:
    python evaluation/lstm_promoter_signal_ablation.py \
        --checkpoint_path ckpt_small.ckpt ckpt_big.ckpt
    python evaluation/lstm_promoter_signal_ablation.py --checkpoint_path ckpt.ckpt --split test
"""

import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # repo root, so `architectures`, `utils`, `sampling` import
import argparse
import json
import os

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from architectures.lstm_promoter_model import PromoterLSTMLightningModule
from utils.promoter_dataset import PromoterDataset

CONDITIONS = ["true", "shuffled", "zeroed"]
LN2 = float(np.log(2.0))


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint_path", type=str, nargs="+", required=True, help="one or more .ckpt files to compare")
    p.add_argument("--split", type=str, default="valid", choices=["valid", "test", "train"])
    p.add_argument("--n_tsses", type=int, default=100000)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--max_samples", type=int, default=None, help="random subset of this many sequences (default: the whole split)")
    p.add_argument("--n_bins", type=int, default=8, help="number of position bins for the per-position breakdown")
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--output_dir", type=str, default="output_samples_promoter")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", type=str, default=None)
    return p


def make_loader(args) -> DataLoader:
    ds = PromoterDataset(split=args.split, n_tsses=args.n_tsses, rand_offset=0)
    if args.max_samples is not None and args.max_samples < len(ds):
        idx = np.sort(np.random.RandomState(args.seed).choice(len(ds), args.max_samples, replace=False))
        ds = Subset(ds, idx.tolist())
    print(f"{args.split} sequences: {len(ds)}")
    return DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)


@torch.no_grad()
def evaluate_checkpoint(path: str, loader: DataLoader, device: str, n_bins: int, seed: int) -> dict:
    module = PromoterLSTMLightningModule.load_from_checkpoint(path, map_location=device)
    module.eval()
    module.to(device)
    model = module.model
    gen = torch.Generator().manual_seed(seed)

    seq_ce = {c: [] for c in CONDITIONS}  # per-sequence mean CE (nats/base)
    pos_sum = {c: None for c in CONDITIONS}  # per-position CE summed over sequences
    n_seq = 0
    skipped = 0

    for batch in loader:
        seqs, signal = PromoterLSTMLightningModule.unpack_batch(batch)
        seqs, signal = seqs.to(device), signal.to(device)
        B, L = seqs.shape
        if B < 2:  # a cyclic shuffle needs at least two sequences
            skipped += B
            continue
        bos = torch.full((B, 1), model.bos_token, dtype=torch.long, device=device)
        inputs = torch.cat([bos, seqs[:, :-1]], dim=1)

        # sequence order[k] receives the signal of sequence order[k+1] (no fixed points)
        order = torch.randperm(B, generator=gen).to(device)
        shuffled = torch.empty_like(signal)
        shuffled[order] = signal[order.roll(-1)]

        for name, sig in (("true", signal), ("shuffled", shuffled), ("zeroed", torch.zeros_like(signal))):
            logits, _ = model(inputs, signal=sig)
            ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), seqs.reshape(-1), reduction="none").view(B, L)
            seq_ce[name].append(ce.mean(dim=1).cpu())
            s = ce.sum(dim=0).cpu().double()
            pos_sum[name] = s if pos_sum[name] is None else pos_sum[name] + s
        n_seq += B

    if skipped:
        print(f"note: skipped {skipped} sequence(s) in a final batch of size 1")
    seq_ce = {c: torch.cat(v).double().numpy() for c, v in seq_ce.items()}
    pos_ce = {c: (pos_sum[c] / n_seq).numpy() for c in CONDITIONS}  # (L,)

    L = len(pos_ce["true"])
    bins = np.array_split(np.arange(L), n_bins)
    out = {"checkpoint": path, "n_sequences": int(n_seq), "signal_transform": module.hparams.signal_transform}
    out["mean_ce"] = {c: float(seq_ce[c].mean()) for c in CONDITIONS}
    out["sem_ce"] = {c: float(seq_ce[c].std(ddof=1) / np.sqrt(n_seq)) for c in CONDITIONS}
    for other in ("shuffled", "zeroed"):
        d = seq_ce[other] - seq_ce["true"]  # paired per sequence
        out[f"delta_{other}_minus_true"] = float(d.mean())
        out[f"delta_{other}_minus_true_sem"] = float(d.std(ddof=1) / np.sqrt(n_seq))
    out["bins"] = [
        {
            "positions": [int(b[0]), int(b[-1]) + 1],
            **{f"ce_{c}": float(pos_ce[c][b].mean()) for c in CONDITIONS},
        }
        for b in bins
    ]
    return out


def print_report(r: dict) -> None:
    print("\n" + "=" * 72)
    print(f"checkpoint: {r['checkpoint']}")
    print(f"sequences: {r['n_sequences']} | signal_transform: {r['signal_transform']}")
    print("-" * 72)
    print(f"{'condition':<10} {'CE nats/base':>14} {'+-sem':>10} {'bits/base':>11}")
    for c in CONDITIONS:
        print(f"{c:<10} {r['mean_ce'][c]:>14.5f} {r['sem_ce'][c]:>10.5f} {r['mean_ce'][c] / LN2:>11.5f}")
    base = r["mean_ce"]["true"]
    for other in ("shuffled", "zeroed"):
        d, s = r[f"delta_{other}_minus_true"], r[f"delta_{other}_minus_true_sem"]
        print(f"delta ({other} - true): {d:+.5f} +- {s:.5f} nats/base  ({100 * d / base:+.3f}% of loss, {d / s if s > 0 else float('nan'):.1f} sem)")
    print("-" * 72)
    print(f"per-position loss (nats/base)   {'true':>9} {'shuffled':>9} {'delta':>9}")
    for b in r["bins"]:
        lo, hi = b["positions"]
        print(f"  positions {lo:>4}-{hi:<4}           {b['ce_true']:>9.4f} {b['ce_shuffled']:>9.4f} {b['ce_shuffled'] - b['ce_true']:>+9.4f}")


def main():
    args = build_arg_parser().parse_args()
    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Using {'GPU' if device.startswith('cuda') else 'CPU'}")
    torch.manual_seed(args.seed)
    loader = make_loader(args)

    results = []
    for path in args.checkpoint_path:
        r = evaluate_checkpoint(path, loader, device, args.n_bins, args.seed)
        print_report(r)
        results.append(r)

    if len(results) > 1:
        print("\n" + "=" * 72)
        print("comparison: loss paid for a wrong (shuffled) signal, nats/base")
        for r in results:
            print(f"  {os.path.basename(r['checkpoint'])[:48]:<48} true {r['mean_ce']['true']:.4f} | "
                  f"delta {r['delta_shuffled_minus_true']:+.5f} +- {r['delta_shuffled_minus_true_sem']:.5f}")

    os.makedirs(args.output_dir, exist_ok=True)
    out_path = os.path.join(args.output_dir, f"signal_ablation_{args.split}.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()