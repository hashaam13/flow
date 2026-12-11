"""
Train the signal-conditioned LSTM baseline for promoter design.

Data: PromoterDataset, same settings as the promoter DFM training script
(train split with rand_offset=10, 100000 TSSs). The "valid" split is used for
validation loss / best-checkpoint selection, which the DFM script never used.
Each batch is (B, 1024, 6): channels 0-3 DNA one-hot, 4 forward signal,
5 reverse signal (unused).

Logs train/val loss and accuracy to TensorBoard (--log_dir). Keeps the 3 best
checkpoints by val_loss plus last.ckpt.

Run from the same directory as the DFM promoter scripts so that
`utils.promoter_dataset` and its data paths resolve.

Usage:
    python training/lstm_promoter_train.py --max_epochs 100
    python training/lstm_promoter_train.py --max_epochs 100 --signal_transform log1p   # if the signal is heavy-tailed
"""

import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # repo root, so `architectures`, `utils`, `sampling` import
import argparse
import os
from datetime import datetime

import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import EarlyStopping, LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger
from torch.utils.data import DataLoader

from architectures.lstm_promoter_model import PromoterLSTMLightningModule, count_params, print_signal_stats
from utils.promoter_dataset import PromoterDataset


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    # data
    p.add_argument("--n_tsses", type=int, default=100000)
    p.add_argument("--train_rand_offset", type=int, default=10)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--signal_transform", type=str, default="none", choices=["none", "log1p"])
    # model (defaults = friend's architecture)
    p.add_argument("--embedding_dim", type=int, default=128)
    p.add_argument("--condition_dim", type=int, default=8)
    p.add_argument("--hidden_dim", type=int, default=372)
    p.add_argument("--num_lstm_layers", type=int, default=2)
    p.add_argument("--num_residual_mlp_blocks", type=int, default=1)
    p.add_argument("--mlp_expansion", type=int, default=4)
    p.add_argument("--output_head_expansion", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--signal_input_hidden", type=int, default=16)
    p.add_argument("--signal_lstm_hidden", type=int, default=32)
    p.add_argument("--cfg_drop_prob", type=float, default=0.0, help="classifier-free guidance: probability of dropping the whole signal of a training sequence (0 = off; the enhancer runs used 0.3)")
    # optimisation
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--warmup_steps", type=int, default=1000)
    p.add_argument("--clip_grad", type=float, default=1.0)
    p.add_argument("--max_epochs", type=int, default=100)
    p.add_argument("--precision", type=str, default="32", help="e.g. 32, bf16-mixed")
    p.add_argument("--early_stopping", action="store_true")
    p.add_argument("--early_stopping_patience", type=int, default=10)
    # io
    p.add_argument("--save_dir", type=str, default="checkpoints_lstm_promoter")
    p.add_argument("--log_dir", type=str, default="tb_logs_lstm_promoter")
    p.add_argument("--run_name", type=str, default=None)
    p.add_argument("--seed", type=int, default=0)
    return p


def main():
    args = build_arg_parser().parse_args()
    pl.seed_everything(args.seed)

    train_ds = PromoterDataset(split="train", n_tsses=args.n_tsses, rand_offset=args.train_rand_offset)
    val_ds = PromoterDataset(split="valid", n_tsses=args.n_tsses, rand_offset=0)
    print(f"Len train_ds: {len(train_ds)} | Len val_ds: {len(val_ds)}")

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=max(args.num_workers // 2, 0),
        pin_memory=True,
        persistent_workers=args.num_workers > 1,
    )

    # Quick look at the signal scale (decides whether --signal_transform is needed)
    for name, ds in [("train", train_ds), ("valid", val_ds)]:
        print_signal_stats(DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=2), name)

    module = PromoterLSTMLightningModule(
        embedding_dim=args.embedding_dim,
        condition_dim=args.condition_dim,
        hidden_dim=args.hidden_dim,
        num_lstm_layers=args.num_lstm_layers,
        num_residual_mlp_blocks=args.num_residual_mlp_blocks,
        mlp_expansion=args.mlp_expansion,
        output_head_expansion=args.output_head_expansion,
        dropout=args.dropout,
        signal_input_hidden=args.signal_input_hidden,
        signal_lstm_hidden=args.signal_lstm_hidden,
        signal_transform=args.signal_transform,
        lr=args.lr,
        warmup_steps=args.warmup_steps,
        cfg_drop_prob=args.cfg_drop_prob,
    )
    total, trainable = count_params(module.model)
    print(module.model)
    print(f"Total parameters: {total:,}")
    print(f"Trainable parameters: {trainable:,}")

    os.makedirs(args.save_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    checkpoint_cb = ModelCheckpoint(
        dirpath=args.save_dir,
        filename=f"lstm_promoter_{timestamp}" + "-{epoch:03d}-{val_loss:.4f}",
        monitor="val_loss",
        mode="min",
        save_top_k=3,
        save_last=True,
    )
    callbacks = [checkpoint_cb, LearningRateMonitor(logging_interval="step")]
    if args.early_stopping:
        callbacks.append(EarlyStopping(monitor="val_loss", mode="min", patience=args.early_stopping_patience))

    logger = TensorBoardLogger(save_dir=args.log_dir, name="lstm_promoter", version=args.run_name or timestamp)

    trainer = pl.Trainer(
        max_epochs=args.max_epochs,
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=1,
        precision=args.precision,
        callbacks=callbacks,
        logger=logger,
        gradient_clip_val=args.clip_grad,
        gradient_clip_algorithm="norm",
        log_every_n_steps=50,
    )
    trainer.fit(module, train_dataloaders=train_loader, val_dataloaders=val_loader)
    print(f"Best checkpoint: {checkpoint_cb.best_model_path} (val_loss={checkpoint_cb.best_model_score})")


if __name__ == "__main__":
    main()