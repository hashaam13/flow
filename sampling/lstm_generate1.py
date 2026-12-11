"""
Sample DNA sequences from a checkpoint produced by lstm_train.py.

Loads the LightningModule checkpoint, runs autoregressive sampling (with
optional classifier-free guidance if the checkpoint was trained with
--cls_free_guidance), and writes the results to disk as either:
  - .npy: integer token array of shape [n_samples, seq_length], values in
    [0, 3] for A/C/G/T -- same encoding as train_data/test_data after the
    argmax step in SequenceDataset. This is the default.
  - .fasta: human-readable sequences, one record per sample.

Usage:
    # class-conditional sampling with CFG -> .npy (default)
    python sampling/lstm_generate.py \
        --checkpoint_path checkpoints_lstm/lstm_conditional_..._epoch=199....ckpt \
        --num_samples 500 --gen_class 5 --guidance_scale 2.0 \
        --output_path generated_class5.npy

    # unconditional sampling (works from either a conditional or
    # unconditional checkpoint -- omit --gen_class and --guidance_scale)
    python sampling/lstm_generate.py \
        --checkpoint_path checkpoints_lstm/....ckpt \
        --num_samples 500 --output_path generated_uncond.npy

    # FASTA instead
    python sampling/lstm_generate.py \
        --checkpoint_path checkpoints_lstm/....ckpt \
        --num_samples 500 --output_format fasta --output_path generated.fasta
"""

import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # repo root, so `architectures`, `utils`, `sampling` import
import argparse
import os

import numpy as np
import torch

from architectures.lstm_model1 import LSTMLightningModule, tokens_to_seqs


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint_path", type=str, required=True, help="path to a .ckpt saved by lstm_train.py")
    parser.add_argument("--num_samples", type=int, default=100)
    parser.add_argument("--gen_seq_length", type=int, default=500)
    parser.add_argument("--gen_class", type=int, default=None, help="class id in [1, num_classes] to condition on; omit for unconditional sampling")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top_k", type=int, default=0, help="restrict sampling to the top-k logits at each step; 0 disables it")
    parser.add_argument("--guidance_scale", type=float, default=None, help="classifier-free guidance scale; only used if the checkpoint was trained with --cls_free_guidance")
    parser.add_argument("--output_format", type=str, choices=["npy", "fasta"], default="npy")
    parser.add_argument("--output_path", type=str, default=None, help="defaults to generated_sequences.<npy|fasta> based on --output_format")
    parser.add_argument("--device", type=str, default=None, help="'cuda' or 'cpu'; defaults to cuda if available")
    return parser


def run_generation(args):
    output_path = args.output_path or f"generated_sequences.{args.output_format}"
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    module = LSTMLightningModule.load_from_checkpoint(args.checkpoint_path, map_location=device)
    module.eval()
    module.to(device)
    model = module.model

    if model.cls_free_guidance and args.gen_class is not None:
        cls = torch.full((args.num_samples,), args.gen_class, dtype=torch.long, device=device)
    elif model.cls_free_guidance:
        # model supports conditioning but no class was requested -> sample unconditionally
        cls = torch.zeros(args.num_samples, dtype=torch.long, device=device)
    else:
        cls = None

    tokens = model.generate(
        batch_size=args.num_samples,
        seq_len=args.gen_seq_length,
        cls=cls,
        temperature=args.temperature,
        top_k=args.top_k,
        guidance_scale=args.guidance_scale,
        device=device,
    )  # (num_samples, gen_seq_length) int tokens in [0, 3]

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    if args.output_format == "npy":
        arr = tokens.cpu().numpy().astype(np.int64)  # [n_samples, seq_length]
        np.save(output_path, arr)
        print(f"Wrote array of shape {arr.shape} to {output_path}")
    else:
        seqs = tokens_to_seqs(tokens)
        with open(output_path, "w") as f:
            for i, s in enumerate(seqs):
                label = f"class{args.gen_class}" if args.gen_class is not None else "unconditional"
                f.write(f">sample_{i}_{label}\n{s}\n")
        print(f"Wrote {len(seqs)} generated sequences to {output_path}")


def main():
    args = build_arg_parser().parse_args()
    run_generation(args)


if __name__ == "__main__":
    main()