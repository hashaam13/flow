
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # repo root, so `architectures`, `utils`, `sampling` import
import torch
import copy
import time
import os
import pickle
import math
import numpy as np
import matplotlib.pyplot as plt

from datetime import datetime
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torch.optim import AdamW

from architectures.model.transformer_cond import Transformer
from architectures.dna_model import CNNModel
from architectures.models import MLP1, TransformerDenoiser

import hydra
from omegaconf import DictConfig, OmegaConf

from flow_matching.path import MixtureDiscreteProbPath
from flow_matching.path.scheduler import PolynomialConvexScheduler
from flow_matching.loss import MixturePathGeneralizedKL
from torch.nn.parallel import DataParallel


def check_finite(name, tensor, epoch, batch):
    """Stop training when a forward-pass tensor becomes non-finite."""
    if not torch.isfinite(tensor).all():
        nan_count = torch.isnan(tensor).sum().item()
        inf_count = torch.isinf(tensor).sum().item()

        raise FloatingPointError(
            f"\nNon-finite tensor detected!\n"
            f"Tensor: {name}\n"
            f"Epoch: {epoch}, Batch: {batch}\n"
            f"NaNs: {nan_count}, Infs: {inf_count}\n"
        )


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig):

    print(OmegaConf.to_yaml(cfg))

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)

    save_dir = cfg.train.save_dir
    os.makedirs(save_dir, exist_ok=True)

    checkpoint_dir = "checkpoints"
    os.makedirs(checkpoint_dir, exist_ok=True)

    # --------------------------------------------------
    # Load dataset
    # --------------------------------------------------

    with open(cfg.dataset.path, "rb") as f:
        data = pickle.load(f)

    train_data = data["train_data"]
    y_train = data["y_train"]

    print("Training data shape:", train_data.shape)

    seqs = torch.argmax(
        torch.from_numpy(copy.deepcopy(train_data)),
        dim=-1
    ).long()

    clss = torch.argmax(
        torch.from_numpy(copy.deepcopy(y_train)),
        dim=-1
    ).long() + 1

    class SequenceDataset(Dataset):

        def __init__(self, sequences, labels):
            self.sequences = sequences
            self.labels = labels

        def __len__(self):
            return len(self.sequences)

        def __getitem__(self, idx):
            return self.sequences[idx], self.labels[idx]

    dataset = SequenceDataset(seqs, clss)

    # Workers must fit the CPUs SLURM actually gave us: 4 workers on a
    # 1-CPU allocation contend for one core and run slower than 1.
    try:
        _cpus = len(os.sched_getaffinity(0))
    except AttributeError:
        _cpus = os.cpu_count() or 1
    _n_workers = int(cfg.train.get("num_workers", min(4, max(1, _cpus - 1))))

    dataloader = DataLoader(
        dataset,
        batch_size=cfg.train.batch_size,
        shuffle=True,
        num_workers=_n_workers,
        persistent_workers=_n_workers > 0,
        pin_memory=(device.type == "cuda"),
        drop_last=False
    )

    # --------------------------------------------------
    # Configuration
    # --------------------------------------------------

    batch_size = cfg.train.batch_size
    epsilon = cfg.epsilon
    lr = float(cfg.train.lr)
    epochs = cfg.train.epochs
    warmup = cfg.train.warmup
    clip_grad = cfg.train.clip_grad

    # --------------------------------------------------
    # Flow matching path and loss
    # --------------------------------------------------

    scheduler = PolynomialConvexScheduler(n=2)
    path = MixtureDiscreteProbPath(scheduler=scheduler)

    loss_fn = MixturePathGeneralizedKL(path=path)

    # --------------------------------------------------
    # Source distribution
    # --------------------------------------------------

    if cfg.source_distribution == "uniform":
        added_token = 0
        mask_token = None

    elif cfg.source_distribution == "mask":
        mask_token = cfg.model.vocab_size
        added_token = 1
        print("Masked source distribution")

    else:
        raise NotImplementedError

    vocab_size = cfg.model.vocab_size + added_token

    # --------------------------------------------------
    # Model
    # --------------------------------------------------

    if cfg.model.name == "CNN":

        probability_denoiser = CNNModel(
            vocab_size=vocab_size,
            hidden_dim=cfg.model.hidden_dim,
            num_cnn_stacks=cfg.model.num_cnn_stacks,
            p_dropout=cfg.model.p_dropout,
            num_classes=cfg.dataset.num_classes,
            cls_free_guidance=cfg.train.classifier_free_guidance
        ).to(device)

    elif cfg.model.name == "Transformer":

        probability_denoiser = Transformer(
            vocab_size=vocab_size,
            hidden_size=cfg.model.hidden_dim,
            dropout=cfg.model.p_dropout,
            n_blocks=cfg.model.n_blocks,
            cond_dim=cfg.model.cond_dim,
            num_classes=cfg.dataset.num_classes,
            n_heads=cfg.model.n_heads
        ).to(device)

    else:
        raise ValueError(f"Unknown model: {cfg.model.name}")

    total_params = sum(
        p.numel() for p in probability_denoiser.parameters()
    )

    trainable_params = sum(
        p.numel() for p in probability_denoiser.parameters()
        if p.requires_grad
    )

    print(probability_denoiser)
    print(f"Total parameters: {total_params}")
    print(f"Trainable parameters: {trainable_params}")

    if torch.cuda.device_count() > 1:
        print(f"Using {torch.cuda.device_count()} GPUs!")
        probability_denoiser = DataParallel(
            probability_denoiser,
            device_ids=list(range(torch.cuda.device_count()))
        )

    # --------------------------------------------------
    # Optimizer and mixed precision
    # --------------------------------------------------

    optimizer = AdamW(
        probability_denoiser.parameters(),
        lr=lr
    )

    # Exponential moving average of the weights. Samples and checkpoints use
    # the EMA weights; without it FBD swings by 20-40 between neighbouring
    # checkpoints (melanoma, constant lr, no averaging).
    ema_decay = float(cfg.train.get("ema_decay", 0.999))
    lr_final_frac = float(cfg.train.get("lr_final_frac", 0.01))
    base_model = (
        probability_denoiser.module
        if isinstance(probability_denoiser, DataParallel)
        else probability_denoiser
    )
    ema_model = copy.deepcopy(base_model).eval()
    for p_ in ema_model.parameters():
        p_.requires_grad_(False)

    # Tensors are collected once; the update is a single fused kernel launch.
    _bsd, _esd = base_model.state_dict(), ema_model.state_dict()
    _fl = [k for k, v in _bsd.items() if v.dtype.is_floating_point]
    _ot = [k for k in _bsd if k not in _fl]
    _b_f, _e_f = [_bsd[k] for k in _fl], [_esd[k] for k in _fl]

    @torch.no_grad()
    def ema_update(step):
        d = min(ema_decay, (1.0 + step) / (10.0 + step))
        torch._foreach_lerp_(_e_f, _b_f, 1.0 - d)
        for k in _ot:
            _esd[k].copy_(_bsd[k])

    total_steps = epochs * len(dataloader)

    # Checkpoint names: <dataset>_<model>_<source>, e.g. deepmel2_cnn_uniform
    ckpt_prefix = (
        f"{cfg.dataset.name.lower()}_{cfg.model.name.lower()}"
        f"_{cfg.source_distribution}"
        f"_{'cond' if cfg.train.classifier_free_guidance else 'uncond'}"
    )

    # FP16 requires gradient scaling.
    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=(device.type == "cuda"),
        init_scale=4096.0
    )

    # --------------------------------------------------
    # Logging
    # --------------------------------------------------

    plot_dir = cfg.train.plot_dir
    os.makedirs(plot_dir, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    train_losses = []
    best_loss = float("inf")

    start_time = time.time()
    n_iter = 0
    skipped_steps = 0
    start_epoch = 0

    # Resume: train.resume=<checkpoint>. Restores raw weights, EMA weights,
    # optimizer, grad scaler, and the position in the lr schedule.
    resume = cfg.train.get("resume", None)
    if resume:
        ck = torch.load(resume, map_location=device)
        base_model.load_state_dict(ck["raw_state_dict"])
        ema_model.load_state_dict(ck["model_state_dict"])
        optimizer.load_state_dict(ck["optimizer_state_dict"])
        scaler.load_state_dict(ck["scaler_state_dict"])
        start_epoch = ck["epoch"]
        n_iter = start_epoch * len(dataloader)
        print(f"Resumed from {resume} at epoch {start_epoch}")

    # --------------------------------------------------
    # Training
    # --------------------------------------------------

    for epoch in range(start_epoch, epochs):

        epoch_loss = 0.0
        probability_denoiser.train()

        for i, (data, y) in enumerate(dataloader):

            n_iter += 1
            optimizer.zero_grad(set_to_none=True)

            # Move data to GPU
            x_1 = data.to(
                device,
                non_blocking=True
            ).long()

            y = y.to(
                device,
                non_blocking=True
            ).long()

            # Classifier-free guidance
            if cfg.train.classifier_free_guidance:

                mask = torch.rand_like(y.float()) > 0.3
                y = y * mask.long()

            # Sample source distribution
            if cfg.source_distribution == "uniform":

                x_0 = torch.randint(
                    low=0,
                    high=vocab_size,
                    size=x_1.shape,
                    device=device
                )

            else:

                x_0 = torch.full_like(
                    x_1,
                    fill_value=mask_token
                )

            # Sample time
            t = torch.rand(
                x_1.shape[0],
                device=device
            ) * (1.0 - epsilon)

            # Sample probability path
            path_sample = path.sample(
                t=t,
                x_0=x_0,
                x_1=x_1
            )

            # --------------------------------------------------
            # Forward pass
            # The Transformer handles FP16 autocast internally.
            # Loss is evaluated in FP32.
            # --------------------------------------------------

            logits = probability_denoiser(
                x=path_sample.x_t,
                t=path_sample.t,
                cls=y
            )

            if i % 50 == 0:
                check_finite("logits", logits, epoch, i)

            loss = loss_fn(
                logits=logits.float(),
                x_1=x_1,
                x_t=path_sample.x_t,
                t=path_sample.t
            )

            if i % 50 == 0:
                check_finite("loss", loss, epoch, i)

            # --------------------------------------------------
            # Learning-rate warmup
            # --------------------------------------------------

            if n_iter <= warmup:
                current_lr = lr * n_iter / max(warmup, 1)
            else:
                prog = (n_iter - warmup) / max(total_steps - warmup, 1)
                cos = 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0)))
                current_lr = lr * (lr_final_frac + (1.0 - lr_final_frac) * cos)

            for group in optimizer.param_groups:
                group["lr"] = current_lr

            # --------------------------------------------------
            # Backward pass with gradient scaling
            # --------------------------------------------------

            scaler.scale(loss).backward()

            scaler.unscale_(optimizer)

            # Gradient diagnostics and clipping
            if clip_grad:

                grad_norm = torch.nn.utils.clip_grad_norm_(
                    probability_denoiser.parameters(),
                    max_norm=1.0,
                    error_if_nonfinite=False
                )

            else:

                grad_norm = torch.nn.utils.clip_grad_norm_(
                    probability_denoiser.parameters(),
                    max_norm=float("inf"),
                    error_if_nonfinite=False
                )

            # Detect gradient overflow
            old_scale = scaler.get_scale()

            scaler.step(optimizer)
            scaler.update()

            new_scale = scaler.get_scale()

            if new_scale < old_scale:
                skipped_steps += 1
            else:
                ema_update(n_iter)

            epoch_loss += loss.detach().item()

            # --------------------------------------------------
            # Progress
            # --------------------------------------------------

            if i % 100 == 0:

                avg_loss = epoch_loss / (i + 1)

                print(
                    f"Epoch {epoch} | Batch {i} | "
                    f"Avg Loss: {avg_loss:.6f} | "
                    f"Grad Norm: {grad_norm.item():.4f} | "
                    f"Scale: {new_scale:.0f} | "
                    f"Skipped: {skipped_steps}"
                )

        # --------------------------------------------------
        # Epoch statistics
        # --------------------------------------------------

        avg_epoch_loss = epoch_loss / len(dataloader)

        train_losses.append(avg_epoch_loss)

        elapsed = time.time() - start_time

        print(
            f"Epoch [{epoch + 1}/{epochs}], "
            f"Loss: {avg_epoch_loss:.6f}, "
            f"Time: {elapsed:.2f}s"
        )

        # --------------------------------------------------
        # Save latest checkpoint
        # --------------------------------------------------

        model_to_save = (
            probability_denoiser.module
            if isinstance(probability_denoiser, DataParallel)
            else probability_denoiser
        )

        checkpoint = {
            "epoch": epoch + 1,
            "model_state_dict": ema_model.state_dict(),
            "raw_state_dict": model_to_save.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "loss": avg_epoch_loss,
            "config": OmegaConf.to_container(cfg, resolve=True)
        }

        latest_path = os.path.join(
            checkpoint_dir,
            f"{ckpt_prefix}_latest.pth"
        )

        torch.save(checkpoint, latest_path)

        # --------------------------------------------------
        # Save best checkpoint
        # --------------------------------------------------

        if avg_epoch_loss < best_loss:

            best_loss = avg_epoch_loss

            best_path = os.path.join(
                checkpoint_dir,
                f"{ckpt_prefix}_best.pth"
            )

            torch.save(checkpoint, best_path)

            print(f"Saved best checkpoint: {best_path}")

        # --------------------------------------------------
        # Periodic checkpoint
        # --------------------------------------------------

        if (epoch + 1) % 10 == 0:

            periodic_path = os.path.join(
                checkpoint_dir,
                f"{ckpt_prefix}_epoch_{epoch + 1}.pth"
            )

            torch.save(checkpoint, periodic_path)

            print(f"Saved checkpoint: {periodic_path}")

        # --------------------------------------------------
        # Plot
        # --------------------------------------------------

        plt.figure(figsize=(10, 6))

        plt.plot(
            train_losses,
            linewidth=2,
            label="Training Loss"
        )

        plt.title(f"Training Loss (Epoch {epoch + 1})")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.grid(True)
        plt.legend()

        plot_path = os.path.join(
            plot_dir,
            f"loss_{timestamp}_epoch{epoch}.png"
        )

        plt.savefig(
            plot_path,
            dpi=300,
            bbox_inches="tight"
        )

        plt.close()

        print(f"Saved plot to {plot_path}")
        print(
            f"Epoch {epoch} Complete | "
            f"Loss: {avg_epoch_loss:.6f}"
        )

    # --------------------------------------------------
    # Final plot
    # --------------------------------------------------

    final_plot_path = os.path.join(
        plot_dir,
        f"loss_{timestamp}_final.png"
    )

    plt.figure(figsize=(10, 6))
    plt.plot(train_losses, linewidth=2)
    plt.title("Final Training Loss Curve")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.grid(True)

    plt.savefig(
        final_plot_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("\nTraining complete!")
    print(f"Best loss: {best_loss:.6f}")
    print(f"Total skipped optimizer steps: {skipped_steps}")
    print(f"Plots saved to: {plot_dir}")


if __name__ == "__main__":
    main()
