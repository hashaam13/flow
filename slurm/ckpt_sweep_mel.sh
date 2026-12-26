#!/bin/bash
#SBATCH --job-name=ckpt_mel
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH --output=ckpt_mel_out.txt
#SBATCH --error=ckpt_mel_err.txt
set -e
source ~/.bashrc
conda activate flow_matching
cd ~/flow
CLF=checkpoints/classifiers/clsMELclean_cnn_dropout02_2023-12-31_12-26-28/epoch=9-step=5540.ckpt
python evaluation/ckpt_select.py \
  --ckpt_glob 'checkpoints/cond_uniform_melanoma_epoch_*.pth' \
  --epochs 1300 1400 1450 1490 1500 1510 1550 1600 1700 \
  --data_path data/DeepMEL2_data.pkl \
  --clf_released "$CLF" --clf_validated "$CLF" \
  --num_classes 47 --hidden 128 --stacks 4 --base_stacks 4 \
  --n_samples 1000 --out_dir output_samples/ckpt_sweep_mel2 --out_csv ckpt_select_mel2.csv
