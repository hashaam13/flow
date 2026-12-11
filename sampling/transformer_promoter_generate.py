"""Generate independent signal-conditioned promoter samples from a trained Transformer."""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # repo root, so `architectures`, `utils`, `sampling` import
import argparse, os, time
import numpy as np
import torch
from torch.utils.data import DataLoader
from architectures.transformer_promoter_model import PromoterTransformerLightningModule, tokens_to_seqs
from utils.promoter_dataset import PromoterDataset


def build_arg_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint_path", type=str, required=True)
    p.add_argument("--n_sets", type=int, default=5)
    p.add_argument("--split", type=str, default="test", choices=["test", "valid", "train"])
    p.add_argument("--n_tsses", type=int, default=100000)
    p.add_argument("--batch_size", type=int, default=16, help="signals per pass; effective batch is n_sets*batch_size")
    p.add_argument("--max_samples", type=int, default=None)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top_k", type=int, default=0)
    p.add_argument("--output_dir", type=str, default="output_samples_transformer_promoter")
    p.add_argument("--name_prefix", type=str, default="promoter_transformer")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--device", type=str, default=None)
    return p


def main():
    args = build_arg_parser().parse_args()
    if args.n_sets < 1:
        raise ValueError("n_sets must be >= 1")
    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Using {'GPU' if device.startswith('cuda') else 'CPU'}")
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(args.seed)
    module = PromoterTransformerLightningModule.load_from_checkpoint(args.checkpoint_path, map_location=device)
    module.eval().to(device)
    print(f"signal_transform={module.hparams.signal_transform}")
    ds = PromoterDataset(split=args.split, n_tsses=args.n_tsses, rand_offset=0)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)
    print(f"{args.split} sequences: {len(ds)} | independent sets: {args.n_sets}")
    generated, real, signals = [], [], []
    n_done, start = 0, time.time()
    with torch.no_grad():
        for b, batch in enumerate(loader):
            if args.max_samples is not None and n_done >= args.max_samples: break
            seqs, signal = PromoterTransformerLightningModule.unpack_batch(batch)
            if args.max_samples is not None:
                keep = args.max_samples - n_done
                seqs, signal = seqs[:keep], signal[:keep]
            B, L = signal.shape
            # Each set is a separate batch block, with independent multinomial draws.
            tiled_signal = signal.to(device).repeat(args.n_sets, 1)
            tokens = module.model.generate(tiled_signal, temperature=args.temperature, top_k=args.top_k)
            generated.append(tokens.view(args.n_sets, B, L).cpu())
            real.append(seqs.cpu()); signals.append(signal.cpu())
            n_done += B
            print(f"Batch {b+1}/{len(loader)} | {n_done} signals x {args.n_sets} sets | {(time.time()-start)/60:.2f} min")
    if not generated:
        raise RuntimeError("No samples generated; check split/max_samples")
    generated = torch.cat(generated, dim=1).numpy().astype(np.int64)
    real = torch.cat(real).numpy().astype(np.int64)
    signals = torch.cat(signals).numpy().astype(np.float32)
    os.makedirs(args.output_dir, exist_ok=True)
    base = os.path.join(args.output_dir, args.name_prefix)
    np.save(f"{base}_generated.npy", generated); np.save(f"{base}_real.npy", real); np.save(f"{base}_signal.npy", signals)
    print(f"Saved generated {generated.shape}, real {real.shape}, signal {signals.shape} to {args.output_dir}")
    print("\nFirst generated sequence of each set:")
    for k in range(generated.shape[0]): print(f"set {k}: {tokens_to_seqs(torch.from_numpy(generated[k, :1]))[0][:80]}...")

if __name__ == "__main__":
    main()
