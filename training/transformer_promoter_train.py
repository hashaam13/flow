"""Train the signal-prefix-conditioned decoder-only Transformer promoter model."""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # repo root, so `architectures`, `utils`, `sampling` import
import argparse, os
from datetime import datetime
import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import EarlyStopping, LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger
from torch.utils.data import DataLoader
from architectures.transformer_promoter_model import PromoterTransformerLightningModule, count_params, print_signal_stats
from utils.promoter_dataset import PromoterDataset


def build_arg_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--n_tsses", type=int, default=100000)
    p.add_argument("--train_rand_offset", type=int, default=10)
    p.add_argument("--batch_size", type=int, default=8, help="Transformer sequence length is 2*1024; tune for GPU memory")
    p.add_argument("--num_workers", type=int, default=10)
    p.add_argument("--signal_transform", type=str, default="none", choices=["none", "log1p"])
    p.add_argument("--d_model", type=int, default=384)
    p.add_argument("--n_layers", type=int, default=7)
    p.add_argument("--n_heads", type=int, default=6)
    p.add_argument("--ff_mult", type=int, default=4)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--warmup_steps", type=int, default=1000)
    p.add_argument("--clip_grad", type=float, default=1.0)
    p.add_argument("--max_epochs", type=int, default=100)
    p.add_argument("--precision", type=str, default="bf16-mixed", help="e.g. 32, 16-mixed, bf16-mixed")
    p.add_argument("--early_stopping", action="store_true")
    p.add_argument("--early_stopping_patience", type=int, default=10)
    p.add_argument("--save_dir", type=str, default="checkpoints_transformer_promoter")
    p.add_argument("--log_dir", type=str, default="tb_logs_transformer_promoter")
    p.add_argument("--run_name", type=str, default=None)
    p.add_argument("--seed", type=int, default=0)
    return p


def main():
    args = build_arg_parser().parse_args()
    pl.seed_everything(args.seed, workers=True)
    train_ds = PromoterDataset(split="train", n_tsses=args.n_tsses, rand_offset=args.train_rand_offset)
    val_ds = PromoterDataset(split="valid", n_tsses=args.n_tsses, rand_offset=0)
    print(f"Len train_ds: {len(train_ds)} | Len val_ds: {len(val_ds)}")
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers,
        pin_memory=True, persistent_workers=args.num_workers > 0, drop_last=True)
    val_workers = max(args.num_workers // 2, 0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=val_workers,
        pin_memory=True, persistent_workers=val_workers > 0)
    for name, ds in [("train", train_ds), ("valid", val_ds)]:
        print_signal_stats(DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=min(args.num_workers, 2)), name)
    module = PromoterTransformerLightningModule(d_model=args.d_model, n_layers=args.n_layers,
        n_heads=args.n_heads, ff_mult=args.ff_mult, dropout=args.dropout,
        signal_transform=args.signal_transform, lr=args.lr, warmup_steps=args.warmup_steps)
    total, trainable = count_params(module.model)
    print(module.model)
    print(f"Total parameters: {total:,} | Trainable parameters: {trainable:,}")
    os.makedirs(args.save_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    checkpoint_cb = ModelCheckpoint(dirpath=args.save_dir,
        filename=f"transformer_promoter_{timestamp}" + "-{epoch:03d}-{val_loss:.4f}",
        monitor="val_loss", mode="min", save_top_k=3, save_last=True)
    callbacks = [checkpoint_cb, LearningRateMonitor(logging_interval="step")]
    if args.early_stopping:
        callbacks.append(EarlyStopping(monitor="val_loss", mode="min", patience=args.early_stopping_patience))
    logger = TensorBoardLogger(save_dir=args.log_dir, name="transformer_promoter", version=args.run_name or timestamp)
    trainer = pl.Trainer(max_epochs=args.max_epochs,
        accelerator="gpu" if torch.cuda.is_available() else "cpu", devices=1,
        precision=args.precision if torch.cuda.is_available() else "32-true",
        callbacks=callbacks, logger=logger, gradient_clip_val=args.clip_grad,
        gradient_clip_algorithm="norm", log_every_n_steps=50)
    trainer.fit(module, train_dataloaders=train_loader, val_dataloaders=val_loader)
    print(f"Best checkpoint: {checkpoint_cb.best_model_path} (val_loss={checkpoint_cb.best_model_score})")

if __name__ == "__main__":
    main()
