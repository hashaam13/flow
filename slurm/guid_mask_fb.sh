#!/bin/bash
#SBATCH --job-name=guid_mask_fb
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=24:00:00
#SBATCH --output=guid_mask_fb_out.txt
#SBATCH --error=guid_mask_fb_err.txt
set -e
source ~/.bashrc
conda activate flow_matching
cd ~/flow
CKPT=checkpoints/deepflybrain_cnn_mask_cond_epoch_900.pth
OUT=output_samples/guid_mask_fb_ep900
for SPACE in logit prob; do
  python sampling/dgm_sample.py --mode cfg --base_ckpt $CKPT --source mask \
    --num_classes 81 --base_hidden 128 --base_stacks 4 \
    --classes 1 2 3 4 5 --cfg_scales 1 2 3 5 7 --seeds 0 1 2 \
    --n_samples 1000 --nfe 100 --guidance_space $SPACE --out_dir $OUT
done
