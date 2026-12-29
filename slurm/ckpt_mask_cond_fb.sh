#!/bin/bash
#SBATCH --job-name=ckpt_mask_fb
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=08:00:00
#SBATCH --output=ckpt_mask_cond_fb_out.txt
#SBATCH --error=ckpt_mask_cond_fb_err.txt
set -e
source ~/.bashrc
conda activate flow_matching
cd ~/flow
FBCLF='checkpoints/classifiers/clsDNAclean_cnn_1stack_2023-12-30_15-01-30/epoch=15-step=10480.ckpt'
python evaluation/ckpt_select.py \
  --ckpt_glob 'checkpoints/deepflybrain_cnn_mask_cond_epoch_*.pth' \
  --epochs 400 600 800 900 1000 --source mask \
  --data_path data/DeepFlyBrain_data.pkl \
  --clf_released "$FBCLF" \
  --clf_validated checkpoints/fb_oracle_val.ckpt \
  --num_classes 81 --hidden 128 --stacks 1 --base_stacks 4 \
  --n_samples 1000 \
  --out_dir output_samples/ckpt_mask_cond_fb \
  --out_csv results/ckpt_select_mask_cond_fb.csv
