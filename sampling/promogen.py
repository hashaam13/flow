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
from architectures.models import MLP1, TransformerDenoiser
#from promoter_model import WrappedModel
from architectures.model import Transformer
from architectures.dna_model import CNNModel
import hydra
from omegaconf import DictConfig, OmegaConf
from utils.promoter_dataset import PromoterDataset 
from selene_sdk.utils import NonStrandSpecific
from architectures.promotor_model_trans import PromoterModel
from utils.sei import Sei
from utils.esm import upgrade_state_dict
import pandas as pd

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

    torch.manual_seed(42)
    torch.cuda.manual_seed(42)
    np.random.seed(42)
    random.seed(42)

    # When creating test_loader, set a generator
    g = torch.Generator()
    g.manual_seed(42)
    def seed_worker(worker_id):
        worker_seed = torch.initial_seed() % 2**32
        np.random.seed(worker_seed)
        random.seed(worker_seed)


    def get_sei_profile(seq_one_hot,seifeatures,sei,device):
        seq_one_hot = seq_one_hot[:, :, :4] 
        B, L, K = seq_one_hot.shape
        sei_inp = torch.cat([torch.ones((B, 4, 1536), device=device) * 0.25,
                             seq_one_hot.transpose(1, 2),
                             torch.ones((B, 4, 1536), device=device) * 0.25], 2) # batchsize x 4 x 4,096
        with torch.no_grad():
            sei_out = sei(sei_inp).cpu().detach().numpy() # batchsize x 21,907
        sei_out = sei_out[:,seifeatures[1].str.strip().values == 'H3K4me3'] # batchsize x 2,350
        predh3k4me3 = sei_out.mean(axis=1) # batchsize
        return predh3k4me3

    scheduler = PolynomialConvexScheduler(n=2)
    path = MixtureDiscreteProbPath(scheduler=scheduler)
    seifeatures = pd.read_csv('data/promoter_design/target.sei.names', sep='|', header=None)
    class MaskedWrappedModel(ModelWrapper):
        def __init__(self, model, mask_token):
            super().__init__(model)
            self.mask_token = mask_token
        def forward(self, x, t, **extras):
            with torch.no_grad():
                logits = self.model(x=x, t=t, signal=extras["label"]).float()
                logits[..., self.mask_token] = -1e9
                return torch.softmax(logits, dim=-1)

    if cfg.source_distribution == "uniform":
        added_token = 0
    elif cfg.source_distribution == "mask":
        mask_token = cfg.model.vocab_size  # tokens starting from zero
        added_token = 1
    else:
        raise NotImplementedError
        
    # additional mask token
    cfg.model.vocab_size += added_token
    seq_length=1024
        
    checkpoint_path = "checkpoints/promoter_masked5_epoch_600.pth"
    checkpoint = torch.load(checkpoint_path, map_location=torch.device(device),weights_only=False)
    probability_denoiser = PromoterModel(vocab_size=cfg.model.vocab_size).to(device)
    probability_denoiser.load_state_dict(checkpoint['model_state_dict'])
    probability_denoiser.eval()  # Set to evaluation mode
    wrapped_probability_denoiser =MaskedWrappedModel(probability_denoiser,4)
    solver = MixtureDiscreteEulerSolver(model=wrapped_probability_denoiser, path=path, vocabulary_size=cfg.model.vocab_size)

    sei = NonStrandSpecific(Sei(4096, 21907))
    sei.load_state_dict(upgrade_state_dict(
        torch.load('data/promoter_design/best.sei.model.pth.tar', map_location=device, weights_only=False)['state_dict'],
        prefixes=['module.']))
    sei.to(device)
    nfe = 100
    step_size = 1 / nfe

    safe_sampling = True
    batch_size = 1024
    dim = seq_length
    epsilon=1e-3
    n_plots = 9
    linspace_to_plot = torch.linspace(0,  1 - epsilon, n_plots)

    test_ds = PromoterDataset(split="test", n_tsses=100000, rand_offset=0) #pytorch dataset object, 7497 sequences for test
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True,persistent_workers=True,prefetch_factor=4,generator=g,worker_init_fn=seed_worker)
    num_batches = len(test_loader)
    print(num_batches)
    total_mse=0
    allsamples=[]
    num_batches_run=2
    for i,batch in enumerate(test_loader):
        seq_one_hot = batch[:,:,:4].to(device) #(B,1024,4)
        seq = torch.argmax(seq_one_hot, dim=-1) # (B,1024)
        signal = batch[:, :, 4:5].to(device)
        #sei_profile=get_sei_profile(seq_one_hot,seifeatures=seifeatures,sei=sei,device=device)
        samples=[]
        for j in range(5):
            if cfg.source_distribution == "uniform":
                x_init = torch.randint(size=(batch.shape[0], dim), high=cfg.model.vocab_size, device=device)
            elif cfg.source_distribution == "mask":
                x_init = (torch.zeros(size=(batch.shape[0], dim),device=device) + mask_token).long() 
            sol = solver.sample(x_init=x_init,
                        step_size=step_size,
                        verbose=True,
                        return_intermediates=True,
                        time_grid=linspace_to_plot,
                        label=signal)
            seq_pred=sol[-1] # [n_samples, seq_length]
            samples.append(seq_pred.cpu().detach().numpy())
        print(i)
        allsamples.append(samples)
    allsamples = np.concatenate(allsamples, axis=1)
    print(allsamples.shape)
    np.save(arr=allsamples, file='allsample_trans_600.npy') #((5, 7497, 1024)

if __name__ == "__main__":
    main()
