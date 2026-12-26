#!/bin/bash
#SBATCH --job-name=deepflybrain_uniform_uncond
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --output=train_deepflybrain_uniform_uncond_out.txt
#SBATCH --error=train_deepflybrain_uniform_uncond_err.txt
set -e
source ~/.bashrc
conda activate flow_matching
cd ~/flow
python training/dna_flow.py dataset=deepflybrain model=cnn source_distribution=uniform \
  train.epochs=1000 train.batch_size=256 train.lr=5e-4 model.p_dropout=0.0 \
  train.classifier_free_guidance=false
