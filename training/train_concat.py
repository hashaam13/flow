import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # repo root, so `architectures`, `utils`, `sampling` import
import copy
import os
import pickle
import time
from datetime import datetime

import hydra
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.optim as optim
from omegaconf import DictConfig, OmegaConf
from torch.nn.parallel import DataParallel
from torch.utils.data import DataLoader, Dataset

from architectures.dna_model_concat import CNNConcatModel

# flow_matching
from flow_matching.loss import MixturePathGeneralizedKL
from flow_matching.path import MixtureDiscreteProbPath
from flow_matching.path.scheduler import PolynomialConvexScheduler


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig):
    print(OmegaConf.to_yaml(cfg))
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"Using {device}")
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    # ---------------- data ----------------
    with open(cfg.dataset.path, "rb") as f:
        data = pickle.load(f)
    train_data = data["train_data"]  # (N, 500, 4)
    y_train = data["y_train"]        # (N, 81) flybrain / (N, 47) DeepMEL2

    seqs = torch.argmax(torch.from_numpy(copy.deepcopy(train_data)), dim=-1)  # (N, 500)
    # 0-indexed labels in [0, num_classes). No null class: there is no CFG.
    clss = torch.argmax(torch.from_numpy(copy.deepcopy(y_train)), dim=-1)     # (N,)
    assert clss.max().item() < cfg.dataset.num_classes, "num_classes in config too small"

    class SequenceDataset(Dataset):
        def __init__(self, sequences, labels):
            self.sequences, self.labels = sequences, labels

        def __len__(self):
            return len(self.sequences)

        def __getitem__(self, idx):
            return self.sequences[idx], self.labels[idx]

    dataset = SequenceDataset(seqs, clss)
    dataloader = DataLoader(dataset, batch_size=cfg.train.batch_size, shuffle=True, num_workers=1)

    epsilon = cfg.epsilon
    lr = cfg.train.lr
    epochs = cfg.train.epochs
    warmup = cfg.train.warmup
    clip_grad = cfg.train.clip_grad

    # ---------------- flow matching ----------------
    scheduler = PolynomialConvexScheduler(n=2)
    path = MixtureDiscreteProbPath(scheduler=scheduler)
    loss_fn = MixturePathGeneralizedKL(path=path)

    if cfg.source_distribution == "uniform":
        added_token = 0
    elif cfg.source_distribution == "mask":
        mask_token = cfg.model.vocab_size
        added_token = 1
        print("masked source distribution")
    else:
        raise NotImplementedError
    cfg.model.vocab_size += added_token

    # ---------------- model ----------------
    if cfg.model.name != "CNN":
        raise NotImplementedError("Concatenation conditioning is implemented for the CNN model only.")
    probability_denoiser = CNNConcatModel(
        vocab_size=cfg.model.vocab_size,
        hidden_dim=cfg.model.hidden_dim,
        num_cnn_stacks=cfg.model.num_cnn_stacks,
        p_dropout=cfg.model.p_dropout,
        num_classes=cfg.dataset.num_classes,
        seq_length=cfg.dataset.seq_length,
        cond_mode=cfg.model.get("cond_mode", "broadcast"),
        cond_dim=cfg.model.get("cond_dim_concat", 8),
        cond_channels=cfg.model.get("cond_channels", 1),
    ).to(device)

    total_params = sum(p.numel() for p in probability_denoiser.parameters())
    trainable_params = sum(p.numel() for p in probability_denoiser.parameters() if p.requires_grad)
    print(probability_denoiser)
    print(f"Total parameters: {total_params}")
    print(f"Trainable parameters: {trainable_params}")

    if torch.cuda.device_count() > 1:
        print(f"Using {torch.cuda.device_count()} GPUs!")
        probability_denoiser = DataParallel(probability_denoiser, device_ids=[0, 1])

    optimizer = optim.AdamW(probability_denoiser.parameters(), lr=lr)

    # ---------------- bookkeeping ----------------
    plot_dir = cfg.train.plot_dir
    os.makedirs(plot_dir, exist_ok=True)
    ckpt_dir = cfg.train.get("ckpt_dir", "checkpoints")
    ckpt_prefix = cfg.train.get("ckpt_prefix", "bcast_uniform_flybrain")
    os.makedirs(ckpt_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    train_losses = []
    start_time = time.time()
    n_iter = 0

    # ---------------- training loop ----------------
    for epoch in range(epochs):
        epoch_loss = 0.0
        probability_denoiser.train()

        for i, (x, y) in enumerate(dataloader):
            n_iter += 1
            optimizer.zero_grad()

            x_1 = x.to(device)
            y = y.to(device)  # always conditioned, never dropped

            if cfg.source_distribution == "uniform":
                x_0 = torch.randint_like(x_1, high=cfg.model.vocab_size, device=device)
            else:
                x_0 = torch.zeros_like(x_1) + mask_token

            t = torch.rand(x_1.shape[0], device=device) * (1 - epsilon)
            path_sample = path.sample(t=t, x_0=x_0, x_1=x_1)

            logits = probability_denoiser(x=path_sample.x_t, t=path_sample.t, cls=y)
            loss = loss_fn(logits=logits, x_1=x_1, x_t=path_sample.x_t, t=path_sample.t)

            if warmup > 0:
                for g in optimizer.param_groups:
                    g["lr"] = lr * np.minimum(n_iter / warmup, 1.0)

            loss.backward()
            if clip_grad:
                torch.nn.utils.clip_grad_norm_(probability_denoiser.parameters(), 1.0)
            optimizer.step()
            epoch_loss += loss.item()

            if i % 100 == 0:
                print(f"Epoch {epoch} | Batch {i} | Avg Loss: {epoch_loss/(i+1):.4f}")

        avg_epoch_loss = epoch_loss / len(dataloader)
        train_losses.append(avg_epoch_loss)
        print(f"Epoch [{epoch+1}/{epochs}], Loss: {avg_epoch_loss:.4f}, Time: {time.time()-start_time:.2f}s")

        if (epoch + 1) % 10 == 0 or epoch == epochs - 1:
            checkpoint_path = f"{ckpt_dir}/{ckpt_prefix}_epoch_{epoch+1}.pth"
            torch.save(
                {
                    "epoch": epoch + 1,
                    "model_state_dict": probability_denoiser.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "loss": avg_epoch_loss,
                },
                checkpoint_path,
            )
            print(f"Saved checkpoint to {checkpoint_path}")

        # live-updating loss plot
        plt.figure(figsize=(10, 6))
        plt.plot(train_losses, "b-", linewidth=2, label="Training Loss")
        plt.title(f"Training Loss (Epoch {epoch+1})")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.grid(True)
        plt.legend()
        plot_path = f"{plot_dir}/loss_{timestamp}_epoch{epoch}.png"
        plt.savefig(plot_path, dpi=300, bbox_inches="tight")
        plt.close()

    final_plot_path = f"{plot_dir}/loss_{timestamp}_final.png"
    plt.figure(figsize=(10, 6))
    plt.plot(train_losses, "b-", linewidth=2)
    plt.title("Final Training Loss Curve")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.grid(True)
    plt.savefig(final_plot_path, dpi=300)
    plt.close()
    print(f"\nTraining complete! Final loss curve: {final_plot_path}")


if __name__ == "__main__":
    main()