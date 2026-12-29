#!/bin/bash
#SBATCH --job-name=motif_fb
#SBATCH --cpus-per-task=4
#SBATCH --time=24:00:00
#SBATCH --output=motif_fb_out.txt
#SBATCH --error=motif_fb_err.txt
set -e
source ~/.bashrc
conda activate flow
cd ~/flow
python evaluation/run_seq_analysis.py \
  --dataset "Fly Brain Enhancer:data/DeepFlyBrain_data.pkl:output_samples/fb_uncond_mask_s0.npy" \
  --out_dir results/motif_fb --only motif \
  --motif_db JASPAR2024_CORE_insects_non-redundant_pfms_meme.txt
