import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # repo root, so `architectures`, `utils`, `sampling` import
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from selene_sdk.utils import NonStrandSpecific

from utils.esm import upgrade_state_dict
from utils.promoter_dataset import PromoterDataset
from utils.sei import Sei


DNA_ALPHABET = np.array(["A", "C", "G", "T"], dtype=object)


@torch.no_grad()
def sei_h3k4me3_score(
    seq_one_hot: torch.Tensor,  # [B, 1024, 4]
    *,
    sei: torch.nn.Module,
    h3k4me3_indices: torch.Tensor,  # [num_sites]
    device: torch.device,
) -> torch.Tensor:
    """
    Replicates your `get_sei_profile()` logic, but keeps everything in torch.

    Returns:
      [B] mean SEI prediction over H3K4me3 genomic features.
    """
    # Ensure first 4 channels are A/C/G/T.
    seq_one_hot = seq_one_hot[:, :, :4]
    bsz, seqlen, _ = seq_one_hot.shape

    # SEI expects input length 4096 with 1536 bp context padding on both sides.
    flank_len = 1536
    left_flank = torch.ones((bsz, 4, flank_len), device=device) * 0.25
    mid = seq_one_hot.transpose(1, 2).contiguous()  # [B, 4, 1024]
    right_flank = torch.ones((bsz, 4, flank_len), device=device) * 0.25
    sei_inp = torch.cat([left_flank, mid, right_flank], dim=2)  # [B, 4, 4096]

    sei_out = sei(sei_inp)  # [B, 21907] in [0,1] due to sigmoid
    sei_h3k4 = sei_out.index_select(dim=1, index=h3k4me3_indices)  # [B, num_h3_features]
    return sei_h3k4.mean(dim=1)  # [B]


def tokens_to_fasta(seq_tokens: np.ndarray) -> str:
    # seq_tokens: [N, 1024] ints in {0,1,2,3}
    # Returns a FASTA string with one sequence per record.
    seq_strings = DNA_ALPHABET[seq_tokens].astype(str)
    seq_strings = np.array(["".join(row) for row in seq_strings], dtype=object)
    lines = []
    for i, s in enumerate(seq_strings):
        lines.append(f">seq_{i}")
        lines.append(s)
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", type=str, default="test", choices=["train", "valid", "test"])
    p.add_argument("--n-tsses", type=int, default=100000)
    p.add_argument("--rand-offset", type=int, default=0)
    p.add_argument("--seqlength", type=int, default=1024)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--max-examples", type=int, default=0, help="0 means all")
    p.add_argument("--seed", type=int, default=42)

    p.add_argument("--seifeatures-path", type=str, default="data/promoter_design/target.sei.names")
    p.add_argument("--sei-checkpoint-path", type=str, default="data/promoter_design/best.sei.model.pth.tar")

    p.add_argument("--out-dir", type=str, default="sei_scores_outputs")
    p.add_argument("--save-fasta", action="store_true")
    args = p.parse_args()

    # Reproducibility note:
    # PromoterDataset uses numpy RNG inside __getitem__ for rand_offset, and DataLoader
    # may spawn workers. For strict reproducibility, set num_workers=0.
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"SEI scoring device: {device}")

    # Load mapping for which SEI outputs correspond to H3K4me3.
    seifeatures = pd.read_csv(args.seifeatures_path, sep="|", header=None)
    h3_mask = seifeatures[1].str.strip().values == "H3K4me3"
    h3_indices = np.where(h3_mask)[0].astype(np.int64)
    h3k4me3_indices = torch.tensor(h3_indices, dtype=torch.long, device=device)

    # Load SEI model.
    sei = NonStrandSpecific(Sei(4096, 21907))
    ckpt = torch.load(args.sei_checkpoint_path, map_location=device, weights_only=False)
    sei.load_state_dict(
        upgrade_state_dict(
            ckpt["state_dict"],
            prefixes=["module."],
        )
    )
    sei.to(device)
    sei.eval()

    ds = PromoterDataset(
        seqlength=args.seqlength,
        split=args.split,
        n_tsses=args.n_tsses,
        rand_offset=args.rand_offset,
    )
    total = len(ds)
    if args.max_examples and args.max_examples > 0:
        total = min(total, args.max_examples)

    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=(args.num_workers > 0),
        prefetch_factor=4 if args.num_workers > 0 else None,
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    seq_tokens = np.empty((total, args.seqlength), dtype=np.int8)
    sei_scores = np.empty((total,), dtype=np.float32)

    write_idx = 0
    for batch in loader:
        if write_idx >= total:
            break

        # Dataset returns shape [B, seqlength, 6] where first 4 channels are A/C/G/T.
        # (Matches your logic in `promoter_gen.py`.)
        seq_one_hot = batch[:, :, :4]
        seq_one_hot = seq_one_hot.to(device, non_blocking=True)

        # Tokens 0..3 (A/C/G/T).
        tok = torch.argmax(seq_one_hot, dim=-1).to("cpu").numpy().astype(np.int8)

        scores = sei_h3k4me3_score(
            seq_one_hot,
            sei=sei,
            h3k4me3_indices=h3k4me3_indices,
            device=device,
        ).to("cpu").numpy().astype(np.float32)

        bsz = tok.shape[0]
        remaining = total - write_idx
        take = min(bsz, remaining)

        seq_tokens[write_idx : write_idx + take] = tok[:take]
        sei_scores[write_idx : write_idx + take] = scores[:take]
        write_idx += take

        if write_idx % (args.batch_size * 10) == 0:
            print(f"Scored {write_idx}/{total} sequences...")

    if args.save_fasta:
        fasta_path = out_dir / f"sequences_{args.split}.fasta"
        fasta_path.write_text(tokens_to_fasta(seq_tokens), encoding="utf-8")

    np.save(out_dir / f"seq_tokens_{args.split}.npy", seq_tokens)
    np.save(out_dir / f"sei_scores_h3k4me3mean_{args.split}.npy", sei_scores)

    meta = {
        "split": args.split,
        "n_tsses": args.n_tsses,
        "rand_offset": args.rand_offset,
        "seqlength": args.seqlength,
        "total_scored": int(total),
        "device": str(device),
        "seifeatures_path": args.seifeatures_path,
        "sei_checkpoint_path": args.sei_checkpoint_path,
        "batch_size": args.batch_size,
        "seed": args.seed,
    }
    (out_dir / f"meta_{args.split}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(f"Saved scores to: {out_dir}")


if __name__ == "__main__":
    main()

