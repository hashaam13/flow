#!/bin/bash
#SBATCH --job-name=motif_mel
#SBATCH --cpus-per-task=4
#SBATCH --time=24:00:00
#SBATCH --output=motif_mel_out.txt
#SBATCH --error=motif_mel_err.txt
set -e
source ~/.bashrc
conda activate flow
cd ~/flow
python evaluation/run_seq_analysis.py \
  --dataset "Melanoma Enhancer:data/DeepMEL2_data.pkl:output_samples/mel_uncond_mask_s0.npy" \
  --out_dir results/motif_mel --only motif \
  --motif_db JASPAR2024_CORE_vertebrates_non-redundant_pfms_meme.txt
