# -*- coding: utf-8 -*-
"""
Created on Sun Apr 27 17:39:31 2025

@author: Grace
"""

import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # repo root, so `architectures`, `utils`, `sampling` import
import os
import numpy as np
import torch
import matplotlib.pyplot as plt
import wandb
from tqdm import tqdm
import hydra
from omegaconf import DictConfig, OmegaConf

from sklearn.datasets import make_moons, make_swiss_roll
from sklearn.preprocessing import StandardScaler
from torch.utils.data import TensorDataset, DataLoader
from architectures.models import Net, CondVF, OTFlowMatching, VPDiffusionFlowMatching, VEDiffusionFlowMatching


def get_model(name: str):
    if name == "vp":
        return VPDiffusionFlowMatching()
    elif name == "ve":
        return VEDiffusionFlowMatching()
    elif name == "ot":
        return OTFlowMatching()
    else:
        raise ValueError(f"Unknown model name: {name}")

def get_data(dataset: str, n_points: int) -> np.ndarray:
    if dataset == "moons":
        data, _ = make_moons(n_points, noise=0.15)
    elif dataset == "swiss":
        data, _ = make_swiss_roll(n_points, noise=0.25)
        data = data[:, [0, 2]] / 10.0
    else:
        raise ValueError(f"Unknown dataset: {dataset}")
    return StandardScaler().fit_transform(data)

@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig):
    print(OmegaConf.to_yaml(cfg))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    wandb.init(project=cfg.logging.project_name, name=cfg.logging.run_name, config=OmegaConf.to_container(cfg, resolve=True))

    # === Get data
    np_data = get_data(cfg.dataset, cfg.training_size)
    dataset = torch.from_numpy(np_data).float().to(device)
    dataset = TensorDataset(dataset)
    dataloader = DataLoader(dataset, batch_size=cfg.batch_size, shuffle=True)

    # === Get model
    model = get_model(cfg.model)
    net = Net(2, 2, [512]*5, 10).to(device)
    v_t = CondVF(net)

    optimizer = torch.optim.Adam(v_t.parameters(), lr=cfg.learning_rate)
    losses = []

    os.makedirs(cfg.logging.checkpoint_dir, exist_ok=True)

    for epoch in tqdm(range(1, cfg.n_epochs + 1), ncols=88):
        epoch_losses = []

        for batch in dataloader:
            x_1 = batch[0]

            loss = model.loss(v_t, x_1)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_losses.append(loss.detach().cpu().item())

        avg_loss = sum(epoch_losses) / len(epoch_losses)
        losses.append(avg_loss)

        wandb.log({"epoch_loss": avg_loss, "epoch": epoch})

        if epoch % cfg.logging.print_interval == 0 or epoch == 1:
            print(f"Epoch {epoch}/{cfg.n_epochs}, Avg Loss: {avg_loss:.6f}")

        if epoch % cfg.logging.checkpoint_interval == 0 or epoch == cfg.n_epochs:
            checkpoint_path = os.path.join(cfg.logging.checkpoint_dir, f"model_epoch_{epoch}.pt")
            torch.save({
                "epoch": epoch,
                "model_state_dict": v_t.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "loss": avg_loss,
            }, checkpoint_path)
            print(f"Saved checkpoint: {checkpoint_path}")
            
    print("Sampling from trained model...")
    with torch.no_grad():
        # Sample from standard normal distribution
        x_0 = torch.randn(cfg.generated_samples, 2, device=device)

        # Decode to get the samples in the original space
        x_1_hat = v_t.decode(x_0)

    # Convert to numpy and plot
    x_1_hat = x_1_hat.cpu().numpy()
    
    generated_data = x_1_hat
    save_path = os.path.join(cfg.logging.generated_dir, "generated_samples.npy")
    os.makedirs(cfg.logging.generated_dir, exist_ok=True)
    np.save(save_path, generated_data)
    print(f"Generated samples saved to: {save_path}")    
    artifact = wandb.Artifact('generated_samples', type='dataset')
    artifact.add_file(save_path)
    wandb.log_artifact(artifact)
    

    # Plotting the sampled data in a 2D histogram
    plt.figure(figsize=(8, 6))
    plt.hist2d(x_1_hat[:, 0], x_1_hat[:, 1], bins=164, cmap='Blues')
    plt.colorbar(label='Density')
    plt.title("Generated Samples from Trained Model")
    plt.xlabel("X1")
    plt.ylabel("X2")
    plt.grid(True)
    plt.show()
    

    plt.figure(figsize=(10,6))
    plt.plot(losses, label="Epoch Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(f"Training Loss Curve ({cfg.model} on {cfg.dataset})")
    plt.legend()
    plt.grid(True)
    plt.show()

    wandb.finish()

if __name__ == "__main__":
    main()
