#!/bin/bash
#SBATCH --job-name=ckpt_mel5
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH --output=ckpt_mel5_out.txt
#SBATCH --error=ckpt_mel5_err.txt
set -e
source ~/.bashrc
conda activate flow_matching
cd ~/flow
CLF=checkpoints/classifiers/clsMELclean_cnn_dropout02_2023-12-31_12-26-28/epoch=9-step=5540.ckpt
python evaluation/ckpt_select.py \
  --ckpt_glob 'checkpoints/deepmel2_cnn_uniform_epoch_*.pth' \
  --epochs 200 400 600 800 900 1000 \
  --data_path data/DeepMEL2_data.pkl \
  --clf_released "$CLF" --clf_validated "$CLF" \
  --num_classes 47 --hidden 128 --stacks 4 --base_stacks 4 \
  --n_samples 1000 --out_dir output_samples/ckpt_sweep_mel5 --out_csv ckpt_select_mel5.csv
