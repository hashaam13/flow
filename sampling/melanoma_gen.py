import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # repo root, so `architectures`, `utils`, `sampling` import
import torch
import random
import ml_collections
import time
import os
import json
from datetime import datetime
import pickle
from torch import nn, Tensor
import matplotlib.pyplot as plt
from matplotlib import cm
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import math
import numpy as np

from architectures.models import MLP1, TransformerDenoiser, WrappedModel
#from model import Transformer
from architectures.dna_model import CNNModel
from architectures.model.transformer_cond import Transformer
import hydra
from omegaconf import DictConfig, OmegaConf

# flow_matching
from flow_matching.path import MixtureDiscreteProbPath
from flow_matching.path.scheduler import PolynomialConvexScheduler
from flow_matching.solver import MixtureDiscreteEulerSolver
from flow_matching.utils import ModelWrapper
from flow_matching.loss import MixturePathGeneralizedKL


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig):

    # ---------------------------------------------------------
    # Device
    # ---------------------------------------------------------
    if torch.cuda.is_available():
        device = "cuda:0"
        print("Using GPU")
    else:
        device = "cpu"
        print("Using CPU")

    # ---------------------------------------------------------
    # Seed
    # ---------------------------------------------------------
    def set_seed(seed):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    set_seed(2)

    # ---------------------------------------------------------
    # Flow matching setup
    # ---------------------------------------------------------
    scheduler = PolynomialConvexScheduler(n=2)
    path = MixtureDiscreteProbPath(scheduler=scheduler)

    # ---------------------------------------------------------
    # Source distribution
    # ---------------------------------------------------------
    if cfg.source_distribution == "uniform":
        added_token = 0

    elif cfg.source_distribution == "mask":
        mask_token = cfg.model.vocab_size
        added_token = 1

    else:
        raise NotImplementedError

    # Additional mask token
    cfg.model.vocab_size += added_token

    seq_length = cfg.dataset.seq_length

    # ---------------------------------------------------------
    # Load checkpoint
    # ---------------------------------------------------------
    checkpoint_path = (
        "checkpoints/"
        "cond_uniform_melanoma_epoch_2000.pth"
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=torch.device(device),
        weights_only=False
    )

    # ---------------------------------------------------------
    # Initialize model
    # ---------------------------------------------------------
    if cfg.model.name == "CNN":

        probability_denoiser = CNNModel(
            vocab_size=cfg.model.vocab_size,
            hidden_dim=cfg.model.hidden_dim,
            num_cnn_stacks=cfg.model.num_cnn_stacks,
            p_dropout=0,
            num_classes=47,
            cls_free_guidance=True
        ).to(device)

    elif cfg.model.name == "Transformer":

        probability_denoiser = Transformer(
            vocab_size=cfg.model.vocab_size,
            hidden_size=cfg.model.hidden_dim,
            dropout=cfg.model.p_dropout,
            n_blocks=cfg.model.n_blocks,
            cond_dim=cfg.model.cond_dim,
            num_classes=47,
            n_heads=cfg.model.n_heads
        ).to(device)

    else:
        raise ValueError(
            f"Unknown model name: {cfg.model.name}"
        )

    # ---------------------------------------------------------
    # Load trained weights
    # ---------------------------------------------------------
    probability_denoiser.load_state_dict(
        checkpoint["model_state_dict"]
    )

    print(probability_denoiser)

    probability_denoiser.eval()

    # ---------------------------------------------------------
    # Wrap model and create solver
    # ---------------------------------------------------------
    wrapped_probability_denoiser = WrappedModel(
        probability_denoiser
    )

    solver = MixtureDiscreteEulerSolver(
        model=wrapped_probability_denoiser,
        path=path,
        vocabulary_size=cfg.model.vocab_size
    )

    # ---------------------------------------------------------
    # Sampling parameters
    # ---------------------------------------------------------
    nfe = 100
    step_size = 1 / nfe

    epsilon = 1e-3

    # Number of sequences for EACH class × CFG combination
    n_samples = 1000

    # Classes to generate
    classes = [1, 2, 3, 4, 5]

    # CFG scales to generate
    cfg_scales = [2]

    # Output directory
    output_dir = "output_samples"
    os.makedirs(output_dir, exist_ok=True)

    # ---------------------------------------------------------
    # Sampling time grid
    # ---------------------------------------------------------
    n_plots = 9

    linspace_to_plot = torch.linspace(
        0,
        1 - epsilon,
        n_plots,
        device=device
    )

    # ---------------------------------------------------------
    # Generate sequences
    # ---------------------------------------------------------
    total_runs = len(classes) * len(cfg_scales)
    run_number = 0

    print("\n" + "=" * 70)
    print(f"Generating {n_samples} sequences per class per CFG scale")
    print(f"Classes: {classes}")
    print(f"CFG scales: {cfg_scales}")
    print(f"Total runs: {total_runs}")
    print(f"Total sequences: {total_runs * n_samples}")
    print("=" * 70 + "\n")

    with torch.no_grad():

        for class_label in classes:

            for cfg_scale in cfg_scales:

                run_number += 1

                print("\n" + "-" * 70)
                print(
                    f"Run {run_number}/{total_runs} | "
                    f"Class = {class_label} | "
                    f"CFG = {cfg_scale}"
                )
                print("-" * 70)

                # -------------------------------------------------
                # Initialize x
                # -------------------------------------------------
                if cfg.source_distribution == "uniform":

                    x_init = torch.randint(
                        size=(n_samples, seq_length),
                        high=cfg.model.vocab_size,
                        device=device
                    )

                elif cfg.source_distribution == "mask":

                    x_init = (
                        torch.zeros(
                            size=(n_samples, seq_length),
                            device=device
                        ) + mask_token
                    ).long()

                # -------------------------------------------------
                # Labels
                # -------------------------------------------------
                y = torch.full(
                    (n_samples,),
                    class_label,
                    dtype=torch.long,
                    device=device
                )

                # -------------------------------------------------
                # Generate
                # -------------------------------------------------
                start_time = time.time()

                sol = solver.sample(
                    x_init=x_init,
                    step_size=step_size,
                    verbose=True,
                    return_intermediates=True,
                    time_grid=linspace_to_plot,
                    label=y,
                    cfg_scale=cfg_scale
                )

                elapsed = time.time() - start_time

                print(
                    f"Sampling finished in "
                    f"{elapsed / 60:.2f} minutes"
                )

                print(f"Full solver output shape: {sol.shape}")

                # -------------------------------------------------
                # Extract final generation
                # -------------------------------------------------
                final_seqs = sol[-1].cpu().numpy()

                print(
                    f"Final sequence array shape: "
                    f"{final_seqs.shape}"
                )

                # -------------------------------------------------
                # Save
                # -------------------------------------------------
                output_path = os.path.join(
                    output_dir,
                    f"melanoma_cond_uniform_2000_"
                    f"class{class_label}_"
                    f"cfg{cfg_scale}_"
                    f"{n_samples}.npy"
                )

                np.save(
                    output_path,
                    final_seqs
                )

                print(f"Saved: {output_path}")

                # -------------------------------------------------
                # Show first generated sequence
                # -------------------------------------------------
                decode = {
                    0: "A",
                    1: "C",
                    2: "G",
                    3: "T"
                }

                first_generation = final_seqs[0]

                decoded_sequence = "".join(
                    decode[int(i)]
                    for i in first_generation
                )

                print("\nFirst generated sequence:")
                print(decoded_sequence)

                # -------------------------------------------------
                # Clean up GPU memory
                # -------------------------------------------------
                del sol
                del x_init
                del y

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    print("\n" + "=" * 70)
    print("ALL GENERATION COMPLETE")
    print(f"Generated {total_runs * n_samples} sequences total.")
    print(f"Output directory: {output_dir}")
    print("=" * 70)


if __name__ == "__main__":
    main()