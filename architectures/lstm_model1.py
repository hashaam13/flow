"""
Shared model and data code for the LSTM DNA-sequence baseline.

Imported by both lstm_train.py and lstm_generate.py so the two scripts stay
in sync on the model/data definitions without duplicating them.

Mirrors the data pipeline of the discrete-flow-matching (DFM) script: loads
the same pickled dataset (train_data / y_train / valid_data / y_valid /
test_data), converts one-hot sequences to integer tokens via argmax, and
shifts class labels by +1 so that 0 is reserved for "no class" (used for
classifier-free guidance).

--------------------------------------------------------------------------
Architecture: restructured to match a collaborator's G4AutoregressiveLSTM
setup (ResidualMLPBlock stack, LayerNorm-based input_projection/output_norm,
expanded MLP output_head) as closely as possible. Kept, renamed to match:
    token_embedding, condition_embedding, input_projection, lstm,
    output_norm, residual_mlp, output_head
and the same default hyperparameters where they carry over:
    embedding_dim=128, condition_dim=8, hidden_dim=372, num_lstm_layers=2,
    num_residual_mlp_blocks=1, mlp_expansion=4, output_head_expansion=2,
    dropout=0.2
(their config lists hidden_dim=372, which is what makes their unconditional
model land at ~3.67M params; with our extra classes in the condition table
this setup comes out within a few thousand parameters of that number.)

Differences that are NOT changeable given our task, kept as-is:
  - Their model is unconditional-only, with a condition_embedding table of
    size `unconditional_condition_embeddings` (2) that's indexed with
    all-zeros -- seemingly reserved capacity rather than real conditioning.
    We *do* need real multi-class conditioning (81+ classes for the
    enhancer data), so our condition_embedding table is sized
    num_classes + 1 when cls_free_guidance=True, and we still support their
    unconditional_condition_embeddings-style table (size-2, always index 0)
    when cls_free_guidance=False, for parity in the unconditional case.
  - Their vocab_size=7 includes BOS/EOS/PAD tokens because G4 sequences are
    variable-length and sampled until an EOS token or a step cap. Our
    enhancer sequences are always exactly seq_length bases with no natural
    end-of-sequence -- there's nothing in the data for an EOS token to mean
    -- so we keep only a BOS input token (vocab_size + 1 embedding rows) and
    generate() always emits a fixed seq_len, rather than adopting their
    EOS-terminated variable-length decoding loop.
  - We kept classifier-free guidance (cfg_drop_prob class dropout + a
    guidance_scale at sampling time) since that's how we condition on many
    classes; their setup has no CFG because it never conditions on anything
    beyond the fixed unconditional id.
--------------------------------------------------------------------------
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
    """Classifier-free-guidance style class dropout: with probability
    drop_prob, replace the class label with 0 (unconditional) during
    training."""
    keep = torch.rand_like(clss.float()) > drop_prob
    return clss * keep.long()


def tokens_to_seqs(tokens: torch.Tensor) -> list:
    """(B, L) int tokens in [0,3] -> list of 'ACGT' strings."""
    tokens = tokens.cpu().numpy()
    return ["".join(NUCLEOTIDES[t] for t in row) for row in tokens]


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
class ResidualMLPBlock(nn.Module):
    """Pre-norm residual MLP block, copied structurally from the collaborator's
    setup: LayerNorm -> Linear (expand) -> GELU -> Dropout -> Linear (project
    back) -> residual add."""

    def __init__(self, hidden_dim: int, expansion: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim * expansion),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * expansion, hidden_dim),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return inputs + self.net(inputs)


class LSTMGenerator(nn.Module):
    """Autoregressive LSTM over a 4-letter alphabet (+ BOS token), restructured
    to match the collaborator's G4AutoregressiveLSTM: token + condition
    embeddings are concatenated and projected through a LayerNorm/Linear/GELU
    input_projection before the LSTM, and the LSTM output passes through an
    output_norm, a stack of ResidualMLPBlocks, and an expanded MLP
    output_head. Handles both the conditional (many classes, CFG) and
    unconditional settings -- see module docstring for what differs and why.
    """

    def __init__(
        self,
        vocab_size: int = 4,
        num_classes: int = 81,
        embedding_dim: int = 128,
        condition_dim: int = 8,
        hidden_dim: int = 372,
        num_lstm_layers: int = 2,
        num_residual_mlp_blocks: int = 1,
        mlp_expansion: int = 4,
        output_head_expansion: int = 2,
        dropout: float = 0.2,
        cls_free_guidance: bool = True,
        unconditional_condition_embeddings: int = 2,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.bos_token = vocab_size  # one extra token id used only as model input
        self.cls_free_guidance = cls_free_guidance

        self.token_embedding = nn.Embedding(vocab_size + 1, embedding_dim)  # +1 for BOS

        if cls_free_guidance:
            # index 0 = unconditional ("no class"), 1..num_classes = real classes
            self.condition_embedding = nn.Embedding(num_classes + 1, condition_dim, padding_idx=0)
        else:
            # mirrors the collaborator's unconditional setup exactly: a small
            # condition table that's always indexed at 0 (reserved capacity,
            # not real conditioning)
            self.condition_embedding = nn.Embedding(unconditional_condition_embeddings, condition_dim)

        self.input_projection = nn.Sequential(
            nn.LayerNorm(embedding_dim + condition_dim),
            nn.Linear(embedding_dim + condition_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.lstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_lstm_layers,
            batch_first=True,
            dropout=dropout if num_lstm_layers > 1 else 0.0,
        )
        self.output_norm = nn.LayerNorm(hidden_dim)
        self.residual_mlp = nn.Sequential(
            *[
                ResidualMLPBlock(hidden_dim, mlp_expansion, dropout)
                for _ in range(num_residual_mlp_blocks)
            ]
        )
        self.output_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * output_head_expansion),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * output_head_expansion, vocab_size),
        )

    def forward(self, tokens: torch.Tensor, cls: torch.Tensor = None, hidden=None):
        """Teacher-forcing forward pass.
        tokens: (B, T) -- typically [BOS, x_1, ..., x_{L-1}]
        cls: (B,) class ids in [0, num_classes], or None for unconditional
            (falls back to an all-zeros condition id, same as the
            collaborator's fixed unconditional id)
        returns logits: (B, T, vocab_size), hidden state
        """
        batch_size, seq_len = tokens.shape
        token_features = self.token_embedding(tokens)  # (B, T, embedding_dim)

        if cls is None:
            cls = torch.zeros(batch_size, dtype=torch.long, device=tokens.device)
        condition_features = self.condition_embedding(cls)  # (B, condition_dim)
        condition_features = condition_features[:, None, :].expand(batch_size, seq_len, -1)

        features = torch.cat([token_features, condition_features], dim=-1)
        features = self.input_projection(features)
        features, hidden = self.lstm(features, hidden)
        features = self.residual_mlp(self.output_norm(features))
        logits = self.output_head(features)
        return logits, hidden

    def loss(self, inputs: torch.Tensor, targets: torch.Tensor, cls: torch.Tensor = None) -> torch.Tensor:
        """Matches the collaborator's `loss()` convenience method; extended
        with an optional `cls` since our model (unlike theirs) can be
        conditioned on a real class."""
        logits, _ = self.forward(inputs, cls=cls)
        return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))

    @torch.no_grad()
    def generate(
        self,
        batch_size: int,
        seq_len: int,
        cls: torch.Tensor = None,
        temperature: float = 1.0,
        top_k: int = 0,
        guidance_scale: float = None,
        device: str = "cuda",
    ) -> torch.Tensor:
        """Autoregressive sampling of a fixed-length sequence (our data has no
        natural end-of-sequence token to learn, unlike the collaborator's
        variable-length G4 setup -- see module docstring). If guidance_scale
        is set (and the model was trained with cls_free_guidance=True),
        applies classifier-free guidance: logits = uncond + guidance_scale *
        (cond - uncond). top_k > 0 restricts sampling to the top-k logits,
        matching the collaborator's generate_native_eos option.
        """
        if batch_size < 1 or seq_len < 1 or temperature <= 0:
            raise ValueError("batch_size, seq_len, and temperature must be positive")
        if top_k < 0:
            raise ValueError("top_k must be non-negative")

        self.eval()
        use_cfg = self.cls_free_guidance and guidance_scale is not None and cls is not None
        tokens = torch.full((batch_size, 1), self.bos_token, dtype=torch.long, device=device)
        generated = []

        hidden_cond = None
        hidden_uncond = None
        cur_input = tokens

        def _filter_top_k(logits: torch.Tensor) -> torch.Tensor:
            if 0 < top_k < logits.shape[-1]:
                values, indices = torch.topk(logits, k=top_k, dim=-1)
                filtered = torch.full_like(logits, float("-inf"))
                logits = filtered.scatter(-1, indices, values)
            return logits

        for _ in range(seq_len):
            if use_cfg:
                logits_cond, hidden_cond = self.forward(cur_input, cls=cls, hidden=hidden_cond)
                zeros = torch.zeros_like(cls)
                logits_uncond, hidden_uncond = self.forward(cur_input, cls=zeros, hidden=hidden_uncond)
                logits = logits_uncond[:, -1] + guidance_scale * (logits_cond[:, -1] - logits_uncond[:, -1])
            else:
                logits, hidden_cond = self.forward(cur_input, cls=cls, hidden=hidden_cond)
                logits = logits[:, -1]

            logits = _filter_top_k(logits / max(temperature, 1e-6))
            probs = F.softmax(logits, dim=-1)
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
        embedding_dim: int = 128,
        condition_dim: int = 8,
        hidden_dim: int = 372,
        num_lstm_layers: int = 2,
        num_residual_mlp_blocks: int = 1,
        mlp_expansion: int = 4,
        output_head_expansion: int = 2,
        dropout: float = 0.2,
        cls_free_guidance: bool = True,
        unconditional_condition_embeddings: int = 2,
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
            embedding_dim=embedding_dim,
            condition_dim=condition_dim,
            hidden_dim=hidden_dim,
            num_lstm_layers=num_lstm_layers,
            num_residual_mlp_blocks=num_residual_mlp_blocks,
            mlp_expansion=mlp_expansion,
            output_head_expansion=output_head_expansion,
            dropout=dropout,
            cls_free_guidance=cls_free_guidance,
            unconditional_condition_embeddings=unconditional_condition_embeddings,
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