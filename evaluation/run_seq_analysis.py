"""Sequence-level analysis of generated sequences: one CLI over the three
existing analysis modules, so nothing has to be edited to point at new samples.

Runs, for each dataset given:
  metrics     GC-content Wasserstein, k-mer JS divergence, diversity,
              uniqueness, novelty/memorization, plus a random baseline
              (evaluation/metrics.py)
  gc_kmer     GC and k-mer figures with per-k JS and Pearson r
              (evaluation/gc_kmer_analysis.py)
  motif       FIMO against a JASPAR .meme database; needs the MEME suite on
              PATH and --motif_db (evaluation/motif_analysis.py)

A dataset is NAME:REAL_PATH:GEN_PATH. REAL_PATH is the .pkl dataset,
GEN_PATH a .npy of generated token ids.

Examples
--------
python evaluation/run_seq_analysis.py \
  --dataset "Melanoma Enhancer:data/DeepMEL2_data.pkl:output_samples/mel_uncond_mask_s0.npy" \
  --dataset "Fly Brain Enhancer:data/DeepFlyBrain_data.pkl:output_samples/fb_uncond_mask_s0.npy" \
  --out_dir results/seq_analysis --only metrics gc_kmer

python evaluation/run_seq_analysis.py \
  --dataset "Fly Brain Enhancer:data/DeepFlyBrain_data.pkl:output_samples/fb_uncond_mask_s0.npy" \
  --out_dir results/seq_analysis --only motif \
  --motif_db JASPAR2024_CORE_insects_non-redundant_pfms_meme.txt
"""
import sys, pathlib
# The script's own directory goes on sys.path first, which shadows the
# `evaluation` package with evaluation/evaluation.py and executes it on import.
_here = pathlib.Path(__file__).resolve().parent
sys.path[:] = [q for q in sys.path
               if q and pathlib.Path(q).resolve() != _here]
sys.path.insert(0, str(_here.parent))
import argparse, os, shutil


def parse_dataset(s):
    parts = s.split(":")
    if len(parts) != 3:
        raise argparse.ArgumentTypeError(
            f"expected NAME:REAL_PATH:GEN_PATH, got {s!r}")
    name, real, gen = (p.strip() for p in parts)
    for p in (real, gen):
        if not os.path.exists(p):
            raise argparse.ArgumentTypeError(f"no such file: {p}")
    return {"name": name, "real_path": real, "gen_path": gen,
            "pkl_split": "train_data", "pkl_onehot": True}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", action="append", required=True, type=parse_dataset,
                    help="NAME:REAL_PATH:GEN_PATH, repeatable")
    ap.add_argument("--out_dir", default="results/seq_analysis")
    ap.add_argument("--only", nargs="+", default=["metrics", "gc_kmer"],
                    choices=["metrics", "gc_kmer", "motif"])
    ap.add_argument("--kmer_k", type=int, default=6, help="k for the metrics summary")
    ap.add_argument("--k_values", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6],
                    help="k values for the gc_kmer figures")
    ap.add_argument("--n_subsample", type=int, default=5000)
    ap.add_argument("--pkl_split", default="train_data",
                    help="which split of the .pkl is the real reference")
    ap.add_argument("--motif_db", default=None, help="JASPAR .meme file; required for motif")
    ap.add_argument("--pval", type=float, default=1e-4, help="FIMO p-value threshold")
    a = ap.parse_args()

    for d in a.dataset:
        d["pkl_split"] = a.pkl_split
    os.makedirs(a.out_dir, exist_ok=True)
    print(f"datasets: {[d['name'] for d in a.dataset]}")
    print(f"real split: {a.pkl_split}   out_dir: {a.out_dir}\n")

    if "metrics" in a.only:
        from evaluation.metrics import run_sequence_metrics
        print("=" * 60); print("metrics"); print("=" * 60)
        run_sequence_metrics(a.dataset, out_dir=os.path.join(a.out_dir, "metrics"),
                             n_subsample=a.n_subsample, kmer_k=a.kmer_k)

    if "gc_kmer" in a.only:
        from evaluation.gc_kmer_analysis import run_analysis
        print("\n" + "=" * 60); print("gc / k-mer"); print("=" * 60)
        run_analysis(a.dataset, a.k_values, os.path.join(a.out_dir, "gc_kmer"))

    if "motif" in a.only:
        if not a.motif_db:
            raise SystemExit("--motif_db is required for the motif analysis "
                             "(JASPAR .meme: vertebrates for melanoma, insects for fly brain)")
        if not os.path.exists(a.motif_db):
            raise SystemExit(f"motif database not found: {a.motif_db}")
        if shutil.which("fimo") is None:
            raise SystemExit("fimo not on PATH; the MEME suite is required for the motif analysis")
        from evaluation.motif_analysis import run_motif_analysis
        print("\n" + "=" * 60); print("motif (FIMO)"); print("=" * 60)
        run_motif_analysis(datasets=a.dataset, motif_db=a.motif_db,
                           out_dir=os.path.join(a.out_dir, "motif"),
                           fimo_pval=a.pval)

    print(f"\ndone -> {a.out_dir}")


if __name__ == "__main__":
    main()
