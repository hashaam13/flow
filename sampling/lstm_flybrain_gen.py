"""
Generate sequences from a class-conditional LSTM checkpoint for every
(class, CFG scale) combination, mirroring the discrete-flow-matching
generation script: one .npy of shape [n_samples, seq_length] per combination,
saved as <output_dir>/<name_prefix>_class{c}_cfg{s}_{n_samples}.npy.

Usage:
    python lstm_generate_sweep.py \
        --checkpoint_path checkpoints_lstm/lstm_conditional_...ckpt

    # custom sweep
    python lstm_generate_sweep.py \
        --checkpoint_path checkpoints_lstm/....ckpt \
        --classes 1 2 3 --cfg_scales 1 2 4 --n_samples 500

CFG convention (see LSTMGenerator.generate):
    logits = uncond + scale * (cond - uncond)
so scale=1 is the plain conditional model, scale=0 is unconditional, and
scale>1 pushes harder toward the class. Check that this matches the
convention used by cfg_scale in the flow_matching solver before comparing
the two models at "the same" scale.
"""

import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # repo root, so `architectures`, `utils`, `sampling` import
import argparse
import os
import time

import numpy as np
import torch

from architectures.lstm_model1 import LSTMLightningModule, tokens_to_seqs


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint_path", type=str, required=True)
    parser.add_argument("--classes", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    parser.add_argument("--cfg_scales", type=float, nargs="+", default=[2])
    parser.add_argument("--n_samples", type=int, default=1000, help="sequences per (class, scale) combination")
    parser.add_argument("--batch_size", type=int, default=1000, help="sampling chunk size; lower it if you run out of GPU memory")
    parser.add_argument("--seq_length", type=int, default=500)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top_k", type=int, default=0)
    parser.add_argument("--output_dir", type=str, default="output_samples")
    parser.add_argument("--name_prefix", type=str, default="flybrain_lstm_cond")
    parser.add_argument("--seed", type=int, default=2)
    parser.add_argument("--device", type=str, default=None)
    return parser


def main():
    args = build_arg_parser().parse_args()

    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Using {'GPU' if device.startswith('cuda') else 'CPU'}")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    module = LSTMLightningModule.load_from_checkpoint(args.checkpoint_path, map_location=device)
    module.eval()
    module.to(device)
    model = module.model
    print(model)

    if not model.cls_free_guidance:
        raise ValueError(
            "This checkpoint was trained unconditionally (no --cls_free_guidance); "
            "class/CFG sweeps need a conditional checkpoint. Use lstm_generate.py instead."
        )

    os.makedirs(args.output_dir, exist_ok=True)

    total_runs = len(args.classes) * len(args.cfg_scales)
    run_number = 0

    print("\n" + "=" * 70)
    print(f"Generating {args.n_samples} sequences per class per CFG scale")
    print(f"Classes: {args.classes}")
    print(f"CFG scales: {args.cfg_scales}")
    print(f"Total runs: {total_runs}")
    print(f"Total sequences: {total_runs * args.n_samples}")
    print("=" * 70 + "\n")

    with torch.no_grad():
        for class_label in args.classes:
            for cfg_scale in args.cfg_scales:
                run_number += 1
                print("\n" + "-" * 70)
                print(f"Run {run_number}/{total_runs} | Class = {class_label} | CFG = {cfg_scale}")
                print("-" * 70)

                start_time = time.time()
                chunks = []
                remaining = args.n_samples
                while remaining > 0:
                    b = min(args.batch_size, remaining)
                    cls = torch.full((b,), class_label, dtype=torch.long, device=device)
                    tokens = model.generate(
                        batch_size=b,
                        seq_len=args.seq_length,
                        cls=cls,
                        temperature=args.temperature,
                        top_k=args.top_k,
                        guidance_scale=cfg_scale,
                        device=device,
                    )
                    chunks.append(tokens.cpu())
                    remaining -= b
                    del cls, tokens

                elapsed = time.time() - start_time
                print(f"Sampling finished in {elapsed / 60:.2f} minutes")

                final_seqs = torch.cat(chunks, dim=0).numpy().astype(np.int64)
                print(f"Final sequence array shape: {final_seqs.shape}")

                output_path = os.path.join(
                    args.output_dir,
                    f"{args.name_prefix}_class{class_label}_cfg{cfg_scale:g}_{args.n_samples}.npy",
                )
                np.save(output_path, final_seqs)
                print(f"Saved: {output_path}")

                print("\nFirst generated sequence:")
                print(tokens_to_seqs(torch.from_numpy(final_seqs[:1]))[0])

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    print("\n" + "=" * 70)
    print("ALL GENERATION COMPLETE")
    print(f"Generated {total_runs * args.n_samples} sequences total.")
    print(f"Output directory: {args.output_dir}")
    print("=" * 70)


if __name__ == "__main__":
    main()