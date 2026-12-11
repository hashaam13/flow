"""
Generate promoters from a trained signal-conditioned LSTM: N_SETS independent
samples for every test-set signal, mirroring the promoter DFM evaluation
script that produces `allsamples` of shape (5, 7497, 1024).

The test loader uses shuffle=False, so row i of every output refers to the
same test promoter. Saved to --output_dir:

    <prefix>_generated.npy  int64    [n_sets, N, 1024]  sampled tokens in [0, 3]
    <prefix>_real.npy       int64    [N, 1024]          real test sequences
    <prefix>_signal.npy     float32  [N, 1024]          forward signal used as the condition

so generated[k, i], real[i] and signal[i] belong together for every set k,
e.g. for the Sei H3K4me3 MSE (one-hot the generated tokens with
num_classes=4 -- the LSTM has no mask token, unlike the DFM, which uses 5).

The sets are independent: every sequence is sampled with fresh randomness.
For speed, the signal of a batch is tiled n_sets times and sampled in ONE
autoregressive pass (the 1024 sequential LSTM steps dominate the cost), so
the effective GPU batch is n_sets * batch_size. Lower --batch_size if that
runs out of memory.

Usage:
    python sampling/lstm_promoter_generate.py \
        --checkpoint_path checkpoints_lstm_promoter/lstm_promoter_..._epoch=042-val_loss=1.2345.ckpt

    # quick smoke test
    python sampling/lstm_promoter_generate.py --checkpoint_path ....ckpt --max_samples 16 --batch_size 16
"""

import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # repo root, so `architectures`, `utils`, `sampling` import
import argparse
import os
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from architectures.lstm_promoter_model import PromoterLSTMLightningModule, tokens_to_seqs
from utils.promoter_dataset import PromoterDataset


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint_path", type=str, required=True)
    p.add_argument("--n_sets", type=int, default=5, help="number of independent samples per signal")
    p.add_argument("--split", type=str, default="test", choices=["test", "valid", "train"])
    p.add_argument("--n_tsses", type=int, default=100000)
    p.add_argument("--batch_size", type=int, default=128, help="signals per pass; effective GPU batch is n_sets * batch_size")
    p.add_argument("--max_samples", type=int, default=None, help="only use N sequences of the split (the first N, or a random N with --random_subset)")
    p.add_argument("--random_subset", action="store_true", help="draw the --max_samples sequences at random (seeded) instead of taking the first N")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top_k", type=int, default=0)
    p.add_argument("--guidance_scale", type=float, default=1.0, help="CFG scale w (1 = plain conditional); needs a model trained with --cfg_drop_prob > 0; ~2x slower when != 1")
    p.add_argument("--prefix_len", type=int, default=0, help="DIAGNOSTIC: force the first P bases to the real sequence and sample the rest (0 = normal generation)")
    p.add_argument("--output_dir", type=str, default="output_samples_promoter")
    p.add_argument("--name_prefix", type=str, default="promoter_lstm")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--device", type=str, default=None)
    return p


def main():
    args = build_arg_parser().parse_args()
    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Using {'GPU' if device.startswith('cuda') else 'CPU'}")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    module = PromoterLSTMLightningModule.load_from_checkpoint(args.checkpoint_path, map_location=device)
    module.eval()
    module.to(device)
    model = module.model
    print(f"signal_transform={module.hparams.signal_transform} | guidance_scale={args.guidance_scale} | prefix_len={args.prefix_len}")

    ds = PromoterDataset(split=args.split, n_tsses=args.n_tsses, rand_offset=0)
    subset_idx = None
    if args.random_subset:
        # the dataset is not guaranteed to be in random order, so the first N rows
        # may not be representative; draw N rows at random (seeded), keep dataset order
        if args.max_samples is None:
            raise ValueError("--random_subset needs --max_samples")
        n = min(args.max_samples, len(ds))
        subset_idx = np.sort(np.random.RandomState(args.seed).choice(len(ds), n, replace=False))
        ds = Subset(ds, subset_idx.tolist())
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)
    print(f"{args.split} sequences: {len(ds)}{' (random subset)' if subset_idx is not None else ''} | independent sets: {args.n_sets}")

    generated, real, signals = [], [], []  # generated: list of (n_sets, B, L)
    n_done = 0
    start = time.time()
    with torch.no_grad():
        for b, batch in enumerate(loader):
            if args.max_samples is not None and n_done >= args.max_samples:
                break
            seqs, signal = PromoterLSTMLightningModule.unpack_batch(batch)
            if args.max_samples is not None:
                keep = args.max_samples - n_done
                seqs, signal = seqs[:keep], signal[:keep]
            B, L = signal.shape

            # tile the signal n_sets times, sample once, split back into sets
            tiled = signal.to(device).repeat(args.n_sets, 1)  # (n_sets * B, L); block k = set k
            prefix = seqs[:, : args.prefix_len].to(device).repeat(args.n_sets, 1) if args.prefix_len > 0 else None
            tokens = model.generate(tiled, temperature=args.temperature, top_k=args.top_k, guidance_scale=args.guidance_scale, prefix=prefix)
            generated.append(tokens.view(args.n_sets, B, L).cpu())
            real.append(seqs.cpu())
            signals.append(signal.cpu())
            n_done += B
            print(f"Batch {b + 1}/{len(loader)} | {n_done} signals x {args.n_sets} sets | {(time.time() - start) / 60:.2f} min")

    generated = torch.cat(generated, dim=1).numpy().astype(np.int64)  # (n_sets, N, L)
    real = torch.cat(real).numpy().astype(np.int64)  # (N, L)
    signals = torch.cat(signals).numpy().astype(np.float32)  # (N, L)

    os.makedirs(args.output_dir, exist_ok=True)
    base = os.path.join(args.output_dir, args.name_prefix)
    np.save(f"{base}_generated.npy", generated)
    np.save(f"{base}_real.npy", real)
    np.save(f"{base}_signal.npy", signals)
    if subset_idx is not None:
        np.save(f"{base}_indices.npy", subset_idx)  # which dataset rows were used
    print(f"Saved generated {generated.shape}, real {real.shape}, signal {signals.shape} to {args.output_dir}")

    print("\nFirst generated sequence of each set:")
    for k in range(generated.shape[0]):
        print(f"set {k}: {tokens_to_seqs(torch.from_numpy(generated[k, :1]))[0][:80]}...")


if __name__ == "__main__":
    main()