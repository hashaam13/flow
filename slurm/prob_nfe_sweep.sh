#!/bin/bash
#SBATCH --job-name=prob_nfe_sweep
#SBATCH --gres=gpu:1
#SBATCH --time=06:00:00
#SBATCH --output=prob_nfe_sweep_out.txt
#SBATCH --error=prob_nfe_sweep_err.txt
set -e
source ~/.bashrc
conda activate flow_matching
cd ~/flow
for N in 20 50 70; do
  python sampling/dgm_sample.py --mode cfg --guidance_space prob --cfg_scales 2 --nfe $N \
    --classes 1 2 3 4 5 --n_samples 1000 --seeds 0 1 2 \
    --base_ckpt checkpoints/cond_uniform_melanoma_epoch_2000.pth --num_classes 47 \
    --out_dir output_samples/p_prob_nfe$N
done
