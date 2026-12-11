"""
Shared model and data code for the LSTM DNA-sequence baseline.

Imported by both lstm_train.py and lstm_generate.py so the two scripts stay
in sync on the model/data definitions without duplicating them.

Mirrors the data pipeline of the discrete-flow-matching (DFM) script: loads
the same pickled dataset (train_data / y_train / valid_data / y_valid /
test_data), converts one-hot sequences to integer tokens via argmax, and
shifts class labels by +1 so that 0 is reserved for "no class" (used for
classifier-free guidance, exactly like `get_masked_classes` in the DFM
script).

Unlike the DFM model, the LSTM is an *autoregressive* language model: it is
trained with teacher forcing to predict token t+1 given tokens <= t, and at
sampling time it generates sequences one base at a time. The same model class
covers both the conditional and unconditional settings -- pass
`cls_free_guidance=False` (or just never pass `cls` at generation time) to get
a pure unconditional model, or `cls_free_guidance=True` to train with class
dropout and sample with classifier-free guidance.

Sized to ~4M parameters for L=500 bp sequences, ~80k-sequence datasets, with
default hyperparameters (EMBED_DIM=128, CLASS_EMBED_DIM=64, HIDDEN_DIM=576,
NUM_LAYERS=2). Exact parameter count is printed at startup by lstm_train.py --
tune HIDDEN_DIM to hit a different budget.
"""

import copy
import pickle

import pytorch_lightning as pl
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset

NUCLEOTIDES = ["A", "C", "G", "T"]


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
class SequenceDataset(Dataset):
    """Same pickle format as the DFM script: dict with train_data/y_train/... """

    def __init__(self, pkl_path: str, split: str = "train"):
        with open(pkl_path, "rb") as f:
            data = pickle.load(f)

        seq_key = f"{split}_data"
        label_key = f"y_{split}"
        raw_seqs = data[seq_key]  # (N, L, 4) one-hot
        raw_labels = data[label_key]  # (N, num_classes) one-hot

        # (N, L) integer tokens in [0, 3]
        self.seqs = torch.argmax(torch.from_numpy(copy.deepcopy(raw_seqs)), dim=-1).long()
        # (N,) integer class in [1, num_classes]; 0 is reserved for "no class"
        self.clss = torch.argmax(torch.from_numpy(copy.deepcopy(raw_labels)), dim=-1).long() + 1

        self.seq_length = self.seqs.shape[1]
        self.num_classes = int(self.clss.max().item())  # excludes the reserved 0

    def __len__(self):
        return len(self.seqs)

    def __getitem__(self, idx):
        return self.seqs[idx], self.clss[idx]


def get_masked_classes(clss: torch.Tensor, drop_prob: float = 0.3) -> torch.Tensor:
    """Classifier-free-guidance style class dropout, identical in spirit to the
    helper in the DFM training script: with probability drop_prob, replace the
    class label with 0 (unconditional) during training."""
    keep = torch.rand_like(clss.float()) > drop_prob
    return clss * keep.long()


def tokens_to_seqs(tokens: torch.Tensor) -> list:
    """(B, L) int tokens in [0,3] -> list of 'ACGT' strings."""
    tokens = tokens.cpu().numpy()
    return ["".join(NUCLEOTIDES[t] for t in row) for row in tokens]


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
class LSTMGenerator(nn.Module):
    """Autoregressive LSTM over a 4-letter alphabet (+ BOS token), with
    optional class conditioning via an embedding concatenated at every
    timestep. Same module handles conditional and unconditional generation --
    just don't pass `cls` (or always pass zeros) for the unconditional case.
    """

    def __init__(
        self,
        vocab_size: int = 4,
        num_classes: int = 81,
        embed_dim: int = 128,
        class_embed_dim: int = 64,
        hidden_dim: int = 576,
        num_layers: int = 2,
        dropout: float = 0.1,
        cls_free_guidance: bool = True,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.bos_token = vocab_size  # one extra token id used only as model input
        self.cls_free_guidance = cls_free_guidance

        self.token_embed = nn.Embedding(vocab_size + 1, embed_dim)  # +1 for BOS

        if cls_free_guidance:
            # index 0 = unconditional ("no class"), 1..num_classes = real classes
            self.class_embed = nn.Embedding(num_classes + 1, class_embed_dim, padding_idx=0)
            lstm_input_dim = embed_dim + class_embed_dim
        else:
            self.class_embed = None
            lstm_input_dim = embed_dim

        self.lstm = nn.LSTM(
            input_size=lstm_input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.output_head = nn.Linear(hidden_dim, vocab_size)

    def _conditioned_input(self, tokens: torch.Tensor, cls: torch.Tensor = None) -> torch.Tensor:
        x = self.token_embed(tokens)  # (B, T, embed_dim)
        if self.cls_free_guidance:
            if cls is None:
                cls = torch.zeros(tokens.shape[0], dtype=torch.long, device=tokens.device)
            c = self.class_embed(cls)  # (B, class_embed_dim)
            c = c.unsqueeze(1).expand(-1, tokens.shape[1], -1)  # broadcast over time
            x = torch.cat([x, c], dim=-1)
        return x

    def forward(self, input_tokens: torch.Tensor, cls: torch.Tensor = None, hidden=None):
        """Teacher-forcing forward pass.
        input_tokens: (B, T) -- typically [BOS, x_1, ..., x_{L-1}]
        returns logits: (B, T, vocab_size)
        """
        x = self._conditioned_input(input_tokens, cls)
        x = self.dropout(x)
        out, hidden = self.lstm(x, hidden)
        logits = self.output_head(out)
        return logits, hidden

    @torch.no_grad()
    def generate(
        self,
        batch_size: int,
        seq_len: int,
        cls: torch.Tensor = None,
        temperature: float = 1.0,
        guidance_scale: float = None,
        device: str = "cuda",
    ) -> torch.Tensor:
        """Autoregressive sampling. If guidance_scale is set (and the model was
        trained with cls_free_guidance=True), applies classifier-free guidance:
        logits = uncond + guidance_scale * (cond - uncond).
        """
        self.eval()
        use_cfg = self.cls_free_guidance and guidance_scale is not None and cls is not None
        tokens = torch.full((batch_size, 1), self.bos_token, dtype=torch.long, device=device)
        generated = []

        hidden_cond = None
        hidden_uncond = None
        cur_input = tokens

        for _ in range(seq_len):
            if use_cfg:
                logits_cond, hidden_cond = self.forward(cur_input, cls=cls, hidden=hidden_cond)
                zeros = torch.zeros_like(cls)
                logits_uncond, hidden_uncond = self.forward(cur_input, cls=zeros, hidden=hidden_uncond)
                logits = logits_uncond[:, -1] + guidance_scale * (logits_cond[:, -1] - logits_uncond[:, -1])
            else:
                logits, hidden_cond = self.forward(cur_input, cls=cls, hidden=hidden_cond)
                logits = logits[:, -1]

            probs = F.softmax(logits / max(temperature, 1e-6), dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)  # (B, 1)
            generated.append(next_token)
            cur_input = next_token  # feed only the newest token; hidden state carries history

        return torch.cat(generated, dim=1)  # (B, seq_len) tokens in [0, vocab_size)


def count_params(model: nn.Module):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


# --------------------------------------------------------------------------- #
# Lightning module
# --------------------------------------------------------------------------- #
class LSTMLightningModule(pl.LightningModule):
    def __init__(
        self,
        vocab_size: int = 4,
        num_classes: int = 81,
        embed_dim: int = 128,
        class_embed_dim: int = 64,
        hidden_dim: int = 576,
        num_layers: int = 2,
        dropout: float = 0.1,
        cls_free_guidance: bool = True,
        cfg_drop_prob: float = 0.3,
        lr: float = 5e-4,
        warmup_steps: int = 1000,
        clip_grad: float = 1.0,
    ):
        super().__init__()
        self.save_hyperparameters()

        self.model = LSTMGenerator(
            vocab_size=vocab_size,
            num_classes=num_classes,
            embed_dim=embed_dim,
            class_embed_dim=class_embed_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
            cls_free_guidance=cls_free_guidance,
        )

    def _shared_step(self, batch):
        seqs, clss = batch  # (B, L) tokens in [0,3], (B,) class in [1, num_classes]
        B, L = seqs.shape

        if self.hparams.cls_free_guidance:
            clss = get_masked_classes(clss, drop_prob=self.hparams.cfg_drop_prob)
        else:
            clss = None

        bos = torch.full((B, 1), self.model.bos_token, dtype=torch.long, device=seqs.device)
        input_tokens = torch.cat([bos, seqs[:, :-1]], dim=1)  # (B, L), shifted right
        targets = seqs  # (B, L)

        logits, _ = self.model(input_tokens, cls=clss)  # (B, L, vocab_size)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))
        acc = (logits.argmax(dim=-1) == targets).float().mean()
        return loss, acc

    def training_step(self, batch, batch_idx):
        loss, acc = self._shared_step(batch)
        self.log("train_loss", loss, prog_bar=True, on_step=True, on_epoch=True)
        self.log("train_acc", acc, prog_bar=True, on_step=False, on_epoch=True)
        return loss

    def validation_step(self, batch, batch_idx):
        loss, acc = self._shared_step(batch)
        self.log("val_loss", loss, prog_bar=True, on_epoch=True)
        self.log("val_acc", acc, prog_bar=True, on_epoch=True)
        return loss

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.hparams.lr)

        def lr_lambda(step):
            if self.hparams.warmup_steps <= 0:
                return 1.0
            return min(step / self.hparams.warmup_steps, 1.0)

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "step"},
        }

    def on_before_optimizer_step(self, optimizer):
        if self.hparams.clip_grad:
            torch.nn.utils.clip_grad_norm_(self.parameters(), self.hparams.clip_grad)