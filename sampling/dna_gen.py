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
from architectures.models import MLP1, TransformerDenoiser,WrappedModel
from architectures.model import Transformer
from architectures.dna_model import CNNModel
from torch.nn.modules import Module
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

    if torch.cuda.is_available():
        device='cuda:0'
        print("Using gpu")
    else:
        device='cpu'
        print("using cpu")

    def set_seed(seed):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

        #torch.backends.cudnn.deterministic = True
        #torch.backends.cudnn.benchmark = False        

    set_seed(5)

    scheduler = PolynomialConvexScheduler(n=2)
    path = MixtureDiscreteProbPath(scheduler=scheduler)
    #class WrappedModel(ModelWrapper):
    #    def forward(self, x: torch.Tensor, t: torch.Tensor, **extras):
    #        return torch.softmax(self.model(x, t), dim=-1)

    class WrappedModel1(ModelWrapper):
        def __init__(self, model: Module):
            super().__init__(model)
            self.nfe_counter = 0

        @staticmethod
        def cfg_schedule(t, s_max):
            return s_max * t[0]

        def forward(self, x: torch.Tensor, t: torch.Tensor):
            with torch.amp.autocast(device_type=device), torch.no_grad():
                uncond_logits = self.model(x, t,cls=0)
                return torch.softmax(uncond_logits, dim=-1)

    if cfg.source_distribution == "uniform":
        added_token = 0
    elif cfg.source_distribution == "mask":
        mask_token = cfg.model.vocab_size  # tokens starting from zero
        added_token = 1
    else:
        raise NotImplementedError
        
    # additional mask token
    cfg.model.vocab_size += added_token
    seq_length=cfg.dataset.seq_length 
        
    checkpoint_path = "checkpoints/uncond_masked_deepmel_epoch_1450.pth"
    checkpoint = torch.load(checkpoint_path, map_location=torch.device(device),weights_only=False)

    # 2. Initialize your model architecture first (must match original)
    # Assuming you have a ProbabilityDenoiser class defined elsewhere
    #probability_denoiser = MLP1(input_dim=vocab_size, time_dim=1, hidden_dim=hidden_dim, length=seq_length).to(device)
    #probability_denoiser = TransformerDenoiser(vocab_size=vocab_size,seq_length=seq_length,d_model=256,nhead=8, num_layers=8).to(device)

    if cfg.model.name == "CNN":
        probability_denoiser = CNNModel(vocab_size=cfg.model.vocab_size,hidden_dim=cfg.model.hidden_dim,num_cnn_stacks=cfg.model.num_cnn_stacks,p_dropout=0,num_classes=cfg.dataset.num_classes,cls_free_guidance=cfg.train.classifier_free_guidance).to(device)
    if cfg.model.name == "Transformer":
        probability_denoiser = Transformer(vocab_size=cfg.model.vocab_size,hidden_size=cfg.model.hidden_dim,dropout=cfg.model.p_dropout,n_blocks=cfg.model.n_blocks,cond_dim=cfg.model.cond_dim,n_heads=cfg.model.n_heads).to(device)
    #probability_denoiser = Transformer(vocab_size=4,masked=False,hidden_size=128,dropout=0.1,n_blocks=8,cond_dim=128,n_heads=8).to(device)
    # 3. Load the state dict
    #probability_denoiser = nn.DataParallel(probability_denoiser)
    probability_denoiser.load_state_dict(checkpoint['model_state_dict'])
    print(probability_denoiser)
    probability_denoiser.eval()  # Set to evaluation mode

    wrapped_probability_denoiser = WrappedModel1(probability_denoiser)
    solver = MixtureDiscreteEulerSolver(model=wrapped_probability_denoiser, path=path, vocabulary_size=cfg.model.vocab_size)
    nfe = 50
    step_size = 1 / nfe

    safe_sampling = True
    n_samples = 10000
    batch_size = 1000
    dim = seq_length
    epsilon = 1e-3

    n_plots = 9
    linspace_to_plot = torch.linspace(0, 1 - epsilon, n_plots)

    all_intermediates = []

    for start in range(0, n_samples, batch_size):

        end = min(start + batch_size, n_samples)
        current_batch = end - start

        print(f"Generating sequences {start} to {end}...")

        if cfg.source_distribution == "uniform":
            x_init = torch.randint(
                0,
                cfg.model.vocab_size,
                (current_batch, dim),
                device=device
            ).long()

        elif cfg.source_distribution == "mask":
            x_init = torch.full(
                (current_batch, dim),
                mask_token,
                dtype=torch.long,
                device=device
            )

        sol_batch = solver.sample(
            x_init=x_init,
            step_size=step_size,
            verbose=True,
            return_intermediates=True,
            time_grid=linspace_to_plot
        )

        # Move results to CPU immediately to free GPU memory
        all_intermediates.append(sol_batch.cpu())

        del x_init, sol_batch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Concatenate batches along the sample dimension
    sol = torch.cat(all_intermediates, dim=1)

    print("Final generated tensor shape:", sol.shape)

    final_seqs = sol[-1].numpy()

    os.makedirs("output_samples", exist_ok=True)

    np.save(
        "output_samples/mel_uncond_masked_50.npy",
        final_seqs
    )

    # Decode one generated sequence
    last_generation = sol[-1, 2].numpy()

    decode = {
        0: "A",
        1: "C",
        2: "G",
        3: "T"
    }

    decoded_text = [decode[int(i)] for i in last_generation]

    print("Last generated sequence:")
    print("".join(decoded_text))

if __name__ == "__main__":
    main()
