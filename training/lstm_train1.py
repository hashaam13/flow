"""
Train the LSTM DNA-sequence baseline (conditional or unconditional).

See lstm_model.py for the model/data definitions this script uses (including
notes on how the architecture was restructured to match a collaborator's
G4AutoregressiveLSTM setup), and lstm_generate.py for sampling from a
checkpoint produced here.

Training and validation loss/accuracy are logged to TensorBoard under
--log_dir (view with `tensorboard --logdir <log_dir>`). Pass --early_stopping
to stop on validation-loss plateau instead of always running to --max_epochs.

Usage:
    python lstm_train.py \
        --dataset_path /path/to/DeepFlyBrain_data.pkl \
        --num_classes 81 --cls_free_guidance --max_epochs 200

    # unconditional baseline
    python lstm_train.py \
        --dataset_path /path/to/DeepFlyBrain_data.pkl \
        --num_classes 81 --max_epochs 200   # (omit --cls_free_guidance)
"""

import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # repo root, so `architectures`, `utils`, `sampling` import
import argparse
import os
from datetime import datetime

import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger
from torch.utils.data import DataLoader

from architectures.lstm_model1 import LSTMLightningModule, SequenceDataset, count_params


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_path", type=str, required=True, help="pickle with train_data/y_train/...")
    parser.add_argument("--val_dataset_path", type=str, default=None, help="optional separate val pickle; if omitted, uses valid_data/y_valid from dataset_path")
    parser.add_argument("--num_classes", type=int, required=True, help="number of real classes, e.g. 81 for DeepFlyBrain, 47 for DeepMEL2")
    parser.add_argument("--seq_length", type=int, default=500)
    parser.add_argument("--embedding_dim", type=int, default=128)
    parser.add_argument("--condition_dim", type=int, default=8)
    parser.add_argument("--hidden_dim", type=int, default=372)
    parser.add_argument("--num_lstm_layers", type=int, default=2)
    parser.add_argument("--num_residual_mlp_blocks", type=int, default=1)
    parser.add_argument("--mlp_expansion", type=int, default=4)
    parser.add_argument("--output_head_expansion", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--cls_free_guidance", action="store_true", help="train the conditional model with class dropout; omit for a purely unconditional baseline")
    parser.add_argument("--unconditional_condition_embeddings", type=int, default=2, help="size of the condition table when --cls_free_guidance is omitted (always indexed at 0)")
    parser.add_argument("--cfg_drop_prob", type=float, default=0.3)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--warmup_steps", type=int, default=1000)
    parser.add_argument("--clip_grad", type=float, default=1.0)
    parser.add_argument("--max_epochs", type=int, default=200)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--save_dir", type=str, default="checkpoints_lstm")
    parser.add_argument("--log_dir", type=str, default="tb_logs_lstm")
    parser.add_argument("--run_name", type=str, default=None, help="TensorBoard run/version name; defaults to a timestamp")
    parser.add_argument("--early_stopping", action="store_true", help="stop training when val_loss stops improving")
    parser.add_argument("--early_stopping_patience", type=int, default=15)
    parser.add_argument("--seed", type=int, default=0)
    return parser


def main():
    args = build_arg_parser().parse_args()
    pl.seed_everything(args.seed)

    train_dataset = SequenceDataset(args.dataset_path, split="train")
    try:
        val_dataset = SequenceDataset(args.val_dataset_path or args.dataset_path, split="valid")
        val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    except KeyError:
        print("No valid_data/y_valid found -- skipping validation.")
        val_loader = None

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        drop_last=True,
    )

    module = LSTMLightningModule(
        vocab_size=4,
        num_classes=args.num_classes,
        embedding_dim=args.embedding_dim,
        condition_dim=args.condition_dim,
        hidden_dim=args.hidden_dim,
        num_lstm_layers=args.num_lstm_layers,
        num_residual_mlp_blocks=args.num_residual_mlp_blocks,
        mlp_expansion=args.mlp_expansion,
        output_head_expansion=args.output_head_expansion,
        dropout=args.dropout,
        cls_free_guidance=args.cls_free_guidance,
        unconditional_condition_embeddings=args.unconditional_condition_embeddings,
        cfg_drop_prob=args.cfg_drop_prob,
        lr=args.lr,
        warmup_steps=args.warmup_steps,
        clip_grad=args.clip_grad,
    )

    total, trainable = count_params(module.model)
    mode = "conditional" if args.cls_free_guidance else "unconditional"
    print(module.model)
    print(f"Mode: {mode}")
    print(f"Total parameters: {total:,}")
    print(f"Trainable parameters: {trainable:,}")

    os.makedirs(args.save_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    checkpoint_cb = ModelCheckpoint(
        dirpath=args.save_dir,
        filename=f"lstm_{mode}_{timestamp}" + "-{epoch:03d}-{train_loss_epoch:.4f}",
        save_top_k=3,
        monitor="val_loss" if val_loader is not None else "train_loss_epoch",
        every_n_epochs=10,
    )
    lr_monitor = LearningRateMonitor(logging_interval="step")
    callbacks = [checkpoint_cb, lr_monitor]

    if args.early_stopping:
        from pytorch_lightning.callbacks import EarlyStopping

        monitor = "val_loss" if val_loader is not None else "train_loss_epoch"
        callbacks.append(EarlyStopping(monitor=monitor, mode="min", patience=args.early_stopping_patience))

    logger = TensorBoardLogger(
        save_dir=args.log_dir,
        name=f"lstm_{mode}",
        version=args.run_name or timestamp,
    )

    trainer = pl.Trainer(
        max_epochs=args.max_epochs,
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=1,
        callbacks=callbacks,
        logger=logger,
        gradient_clip_val=0.0,  # clipping is applied manually in on_before_optimizer_step
        log_every_n_steps=50,
    )

    trainer.fit(module, train_dataloaders=train_loader, val_dataloaders=val_loader)


if __name__ == "__main__":
    main()