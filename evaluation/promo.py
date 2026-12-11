import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # repo root, so `architectures`, `utils`, `sampling` import
import torch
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
from architectures.promoter_model import WrappedModel
from architectures.model import Transformer
from architectures.dna_model import CNNModel
import hydra
from omegaconf import DictConfig, OmegaConf
from utils.promoter_dataset import PromoterDataset 
from selene_sdk.utils import NonStrandSpecific
from architectures.promoter_model import PromoterModel
from utils.sei import Sei
from utils.esm import upgrade_state_dict
import pandas as pd
import random
torch.manual_seed(42)
torch.cuda.manual_seed(42)
np.random.seed(42)
random.seed(42)

g = torch.Generator()
g.manual_seed(42)
device = 'cuda:0'

def get_sei_profile(seq_one_hot,seifeatures,sei,device):
    seq_one_hot = seq_one_hot[:, :, :4] 
    B, L, K = seq_one_hot.shape
    sei_inp = torch.cat([torch.ones((B, 4, 1536), device=device) * 0.25,
                             seq_one_hot.transpose(1, 2),
                             torch.ones((B, 4, 1536), device=device) * 0.25], 2) # batchsize x 4 x 4,096
    with torch.no_grad():
        sei_out = sei(sei_inp).cpu().detach().numpy() # batchsize x 21,907
    return sei_out

def seed_worker(worker_id):
    """Seed each worker for reproducibility with num_workers > 0"""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)

seifeatures = pd.read_csv('data/promoter_design/target.sei.names', sep='|', header=None)

# Load SEI model
sei = NonStrandSpecific(Sei(4096, 21907))
sei.load_state_dict(upgrade_state_dict(
        torch.load('data/promoter_design/best.sei.model.pth.tar', map_location=device, weights_only=False)['state_dict'],
        prefixes=['module.']))
sei.to(device)
sei.eval()
train_ds = PromoterDataset(split="test", n_tsses=100000, rand_offset=0) #pytorch dataset object,  88570 sequences for train
train_loader = DataLoader(
    train_ds,
    batch_size=256,
    shuffle=False,  # Must be True with generator!
    num_workers=4,
    pin_memory=True,
    persistent_workers=True,
    prefetch_factor=4,
    worker_init_fn=seed_worker
)
h3k4_idx = seifeatures[1].str.strip().values == 'H3K4me3'
total_train_samples = len(train_ds)
print(total_train_samples)
train_h3k4_scores = np.zeros(total_train_samples)
current_idx = 0
with torch.no_grad():  
    for batch in train_loader:
        print(current_idx)
        seq_one_hot = batch[:,:,:4].to(device) #(B,1024,4)
        sei_profile=get_sei_profile(seq_one_hot,seifeatures=seifeatures,sei=sei,device=device)
        B = sei_profile.shape[0]
        h3k4_profile = sei_profile[:, h3k4_idx]
        h3k4_mean = h3k4_profile.mean(axis=1)       
        train_h3k4_scores[current_idx:current_idx+B] = h3k4_mean
        current_idx += B
top_k = 100
top_indices = np.argsort(train_h3k4_scores)[-top_k:]
top_sequences = [train_ds[i] for i in top_indices]
top_scores = train_h3k4_scores[top_indices]
print(top_scores)
np.save("test_h3k4_scores.npy", train_h3k4_scores)
np.save("top_indices.npy", top_indices)
np.save("top_sequences.npy", np.array(top_sequences, dtype=object))