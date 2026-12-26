#!/bin/bash
#SBATCH --job-name=ckpt_fb2
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH --output=ckpt_fb2_out.txt
#SBATCH --error=ckpt_fb2_err.txt
set -e
source ~/.bashrc
conda activate flow_matching
cd ~/flow
FB=data/DeepFlyBrain_data.pkl
FBCLF='checkpoints/classifiers/clsDNAclean_cnn_1stack_2023-12-30_15-01-30/epoch=15-step=10480.ckpt'
python evaluation/ckpt_select.py \
    --ckpt_glob 'checkpoints/deepflybrain_cnn_uniform_epoch_*.pth' \
    --epochs 200 400 600 700 800 850 900 \
    --data_path "$FB" \
    --clf_released "$FBCLF" \
    --clf_validated checkpoints/fb_oracle_val.ckpt \
    --num_classes 81 --hidden 128 --stacks 1 \
    --base_hidden 128 --base_stacks 4 \
    --n_samples 1000 \
    --out_dir output_samples/ckpt_sweep_fb2 \
    --out_csv ckpt_select_fb2.csv
