"""Pooled (class-agnostic) FBD for unconditionally generated enhancer sequences.

Replaces the hard-coded evaluation/evaluation.py: takes the generated .npy files,
the dataset and the split on the command line, and writes one CSV row per file
and split so Tables 2 and 3 can be rebuilt without editing source.

The real reference is n sequences drawn at random from the chosen split,
ignoring class labels, which is what the unconditional tables compare against.
Mask tokens (id 4) in generated sequences are replaced with uniform random
bases, as the original script did, since the classifier has a 4-letter vocabulary.

Example
-------
python evaluation/uncond_eval.py \
  --gen output_samples/mel_uncond_mask_s*.npy \
  --data_path data/DeepMEL2_data.pkl \
  --clf checkpoints/classifiers/clsMELclean_cnn_dropout02_2023-12-31_12-26-28/epoch=9-step=5540.ckpt \
  --hidden 128 --stacks 4 --num_classes 47 \
  --splits train test --n 10000 --out_csv results/mel_uncond.csv
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import argparse, csv, os, statistics
import numpy as np
import torch

from utils.dgm_utils import load_split, load_classifier, classifier_outputs, fbd_legacy, fbd_fixed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", nargs="+", required=True,
                    help="generated .npy files, [n_samples, seq_len] token ids; one per seed")
    ap.add_argument("--data_path", required=True)
    ap.add_argument("--clf", required=True)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--stacks", type=int, default=4)
    ap.add_argument("--num_classes", type=int, default=47)
    ap.add_argument("--splits", nargs="+", default=["train", "test"],
                    choices=["train", "valid", "test"])
    ap.add_argument("--n", type=int, default=10000,
                    help="real reference size; generated sets are matched to the same n")
    ap.add_argument("--seed", type=int, default=0, help="seed for the real-reference draw")
    ap.add_argument("--out_csv", default=None)
    a = ap.parse_args()

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")
    clf = load_classifier(a.clf, device, hidden_dim=a.hidden,
                          num_cnn_stacks=a.stacks, num_classes=a.num_classes)

    rows = []
    for split in a.splits:
        x_real, _ = load_split(a.data_path, split)
        g = torch.Generator().manual_seed(a.seed)
        idx = torch.randperm(len(x_real), generator=g)[:a.n]
        real = x_real[idx]
        _, real_embs = classifier_outputs(clf, real, device)
        print(f"\n[{split}] real reference: {len(real)} sequences")

        for path in a.gen:
            seqs = torch.from_numpy(np.load(path)).long()
            if seqs.ndim != 2:
                raise ValueError(f"{path}: expected [n, L], got {tuple(seqs.shape)}")
            n_masked = int((seqs == 4).sum())
            if n_masked:
                seqs[seqs == 4] = torch.randint(0, 4, (n_masked,))
            m = min(len(seqs), len(real))
            gen = seqs[torch.randperm(len(seqs), generator=g)[:m]]
            _, gen_embs = classifier_outputs(clf, gen, device)
            legacy = fbd_legacy(real_embs[:m], gen_embs)
            fixed = fbd_fixed(real_embs[:m], gen_embs)
            rows.append({"split": split, "gen": os.path.basename(path), "n": m,
                         "masked_tokens": n_masked,
                         "fbd_legacy": legacy, "fbd_fixed": fixed})
            print(f"  {os.path.basename(path):<40} n={m:<6} "
                  f"fbd_legacy={legacy:8.3f}  fbd_fixed={fixed:8.3f}")

    print("\nsummary (mean +/- sd over the files given, per split)")
    for split in a.splits:
        vals = [r["fbd_legacy"] for r in rows if r["split"] == split]
        if not vals:
            continue
        sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
        print(f"  {split:<6} fbd_legacy {statistics.mean(vals):7.3f} +/- {sd:.3f}  (n_files={len(vals)})")

    if a.out_csv:
        os.makedirs(os.path.dirname(a.out_csv) or ".", exist_ok=True)
        with open(a.out_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"\nwrote {a.out_csv}")


if __name__ == "__main__":
    main()
