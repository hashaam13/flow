#!/bin/bash
#SBATCH --job-name=eval_guid
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH --output=eval_guid_out.txt
#SBATCH --error=eval_guid_err.txt
set -e
source ~/.bashrc
conda activate flow_matching
cd ~/flow
CLF=checkpoints/classifiers/clsMELclean_cnn_dropout02_2023-12-31_12-26-28/epoch=9-step=5540.ckpt
python evaluation/dgm_eval.py \
  --manifest output_samples/guid_ep900/manifest.csv \
  --data_path data/DeepMEL2_data.pkl \
  --clfA "$CLF" --hiddenA 128 --stacksA 4 --num_classes 47 \
  --real_splits valid test --match_n --floor \
  --out_csv results/mel_ep900_guidance.csv
