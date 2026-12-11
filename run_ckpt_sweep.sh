#!/bin/bash
#SBATCH --job-name=ckpt_sweep
#SBATCH --gres=gpu:1
#SBATCH --time=08:30:00
#SBATCH --output=ckpt_sweep_out.txt
#SBATCH --error=ckpt_sweep_err.txt
set -e

source ~/.bashrc
conda activate flow_matching
cd ~/flow

FB=/home/hmuhammad/flow/data/DeepFlyBrain_data.pkl
FBCLF='/home/hmuhammad/flow/checkpoints/classifiers/clsDNAclean_cnn_1stack_2023-12-30_15-01-30/epoch=15-step=10480.ckpt'

# Dense early (Dirichlet FM report convergence by ~300), sparse late.
# 16 checkpoints x 5 classes x 1000 samples ~ 100 min of sampling, cached afterwards.
python ckpt_select.py \
    --ckpt_glob 'checkpoints/cond_uniform_flybrain_epoch_*.pth' \
    --epochs 50 100 150 200 250 300 400 500 600 800 1000 1250 1500 2000 2500 3000 \
    --data_path "$FB" \
    --clf_released "$FBCLF" \
    --clf_validated checkpoints/fb_oracle_val.ckpt \
    --num_classes 81 --hidden 128 --stacks 1 \
    --base_hidden 128 --base_stacks 4 \
    --n_samples 1000 \
    --out_dir /home/hmuhammad/samples_fb/ckpt_sweep \
    --out_csv ckpt_select.csv