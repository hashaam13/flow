"""
Signal-conditioned autoregressive LSTM baseline for promoter design.

Counterpart of the promoter DFM model: the DFM concatenates the (forward)
transcription signal to the sequence and the CNN sees the whole 1024-long
signal at every position. Here the DNA is generated left-to-right by a causal
LSTM, and the signal is supplied through a small *bidirectional* encoder so
that, like the DFM, every position can "see" the entire signal (past and
future). Only the sequence side is causal.

Per step i (teacher forcing in training, sampling at generation time):
    input  = [ embed(x_{i-1}),  c_i ]      (x_{-1} = BOS)
    target = x_i
where c = SignalEncoder(signal)[i] is an 8-dim conditioning vector.

The sequence side is identical to the friend's G4AutoregressiveLSTM
(embedding_dim=128, hidden_dim=372, 2 LSTM layers, 1 residual MLP block,
mlp_expansion=4, head_expansion=2, dropout=0.2). The only changes:
  - vocab is 4 bases + BOS (no EOS/PAD: promoters are fixed length, 1024)
  - the condition table is replaced by the signal encoder (adds ~13K params)

Batches follow PromoterDataset: tensor (B, 1024, 6) with channels 0-3 = DNA
one-hot, 4 = forward signal, 5 = reverse signal (unused, as in the DFM code).

This file defines its own ResidualMLPBlock (instead of importing it from
lstm_model.py) so a stale copy of lstm_model.py can never shadow it.
"""

import time

import pytorch_lightning as pl
import torch
import torch.nn as nn
import torch.nn.functional as F

NUCLEOTIDES = ["A", "C", "G", "T"]


# --------------------------------------------------------------------------- #
# Utilities
# --------------------------------------------------------------------------- #
def tokens_to_seqs(tokens: torch.Tensor) -> list:
    """(B, L) int tokens in [0,3] -> list of 'ACGT' strings."""
    tokens = tokens.cpu().numpy()
    return ["".join(NUCLEOTIDES[t] for t in row) for row in tokens]


def apply_signal_transform(signal: torch.Tensor, transform: str) -> torch.Tensor:
    if transform == "none":
        return signal
    if transform == "log1p":  # sign-preserving, safe for negative values
        return torch.sign(signal) * torch.log1p(signal.abs())
    raise ValueError(f"Unknown signal_transform: {transform}")


@torch.no_grad()
def print_signal_stats(loader, name: str, max_batches: int = 20) -> None:
    """Print summary statistics of the forward signal (channel 4) so you can
    check whether it is already normalized / heavy-tailed."""
    chunks = []
    for i, batch in enumerate(loader):
        chunks.append(batch[:, :, 4].float().flatten())
        if i + 1 >= max_batches:
            break
    x = torch.cat(chunks)
    qs = torch.quantile(x[: 16_000_000], torch.tensor([0.01, 0.5, 0.99, 0.999]))
    print(
        f"[signal stats | {name}] n={x.numel():,} min={x.min():.4g} max={x.max():.4g} "
        f"mean={x.mean():.4g} std={x.std():.4g} | p1={qs[0]:.4g} p50={qs[1]:.4g} "
        f"p99={qs[2]:.4g} p99.9={qs[3]:.4g}"
    )


def count_params(model: nn.Module):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
class ResidualMLPBlock(nn.Module):
    """LayerNorm -> Linear (expand) -> GELU -> Dropout -> Linear -> residual."""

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


class SignalEncoder(nn.Module):
    """Non-causal encoder: (B, L) signal -> (B, L, condition_dim).
    Linear lift -> bidirectional LSTM -> linear to condition_dim. Every output
    position depends on the whole signal, matching the DFM CNN's receptive
    field over the signal."""

    def __init__(
        self,
        condition_dim: int = 8,
        input_hidden: int = 16,
        lstm_hidden: int = 32,
        signal_transform: str = "none",
    ):
        super().__init__()
        self.signal_transform = signal_transform
        self.lift = nn.Sequential(nn.Linear(1, input_hidden), nn.GELU())
        self.bilstm = nn.LSTM(input_hidden, lstm_hidden, batch_first=True, bidirectional=True)
        self.out = nn.Linear(2 * lstm_hidden, condition_dim)

    def forward(self, signal: torch.Tensor) -> torch.Tensor:
        x = apply_signal_transform(signal.float(), self.signal_transform)
        x = self.lift(x.unsqueeze(-1))
        x, _ = self.bilstm(x)
        return self.out(x)


class PromoterLSTM(nn.Module):
    def __init__(
        self,
        vocab_size: int = 4,
        embedding_dim: int = 128,
        condition_dim: int = 8,
        hidden_dim: int = 372,
        num_lstm_layers: int = 2,
        num_residual_mlp_blocks: int = 1,
        mlp_expansion: int = 4,
        output_head_expansion: int = 2,
        dropout: float = 0.2,
        signal_input_hidden: int = 16,
        signal_lstm_hidden: int = 32,
        signal_transform: str = "none",
        use_cfg: bool = False,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.bos_token = vocab_size  # extra id, used only as an input token

        self.token_embedding = nn.Embedding(vocab_size + 1, embedding_dim)
        self.signal_encoder = SignalEncoder(
            condition_dim=condition_dim,
            input_hidden=signal_input_hidden,
            lstm_hidden=signal_lstm_hidden,
            signal_transform=signal_transform,
        )
        # Classifier-free guidance: a learned "no signal" conditioning vector that
        # replaces the encoder output (for the whole sequence) when the signal is
        # dropped. Only exists for CFG models, so old checkpoints still load.
        if use_cfg:
            self.null_cond = nn.Parameter(torch.randn(condition_dim) * 0.02)
        else:
            self.register_parameter("null_cond", None)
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
            *[ResidualMLPBlock(hidden_dim, mlp_expansion, dropout) for _ in range(num_residual_mlp_blocks)]
        )
        self.output_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * output_head_expansion),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * output_head_expansion, vocab_size),
        )

    def forward(self, tokens, signal=None, cond=None, hidden=None, drop_mask=None):
        """tokens: (B, T) input tokens, e.g. [BOS, x_0, ..., x_{T-2}].
        Provide either the full `signal` (B, T) or a precomputed `cond`
        (B, T, condition_dim) aligned with `tokens` (used by step-wise
        generation). `drop_mask` (B,) bool: sequences whose signal is replaced
        by the learned null condition (CFG training). Returns
        (logits (B, T, vocab_size), hidden)."""
        if cond is None:
            cond = self.signal_encoder(signal)
            if drop_mask is not None:
                null = self.null_cond.view(1, 1, -1).to(cond.dtype).expand_as(cond)
                cond = torch.where(drop_mask.view(-1, 1, 1), null, cond)
        features = torch.cat([self.token_embedding(tokens), cond], dim=-1)
        features = self.input_projection(features)
        features, hidden = self.lstm(features, hidden)
        features = self.residual_mlp(self.output_norm(features))
        return self.output_head(features), hidden

    def loss(self, inputs: torch.Tensor, targets: torch.Tensor, signal: torch.Tensor) -> torch.Tensor:
        logits, _ = self.forward(inputs, signal=signal)
        return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))

    @torch.no_grad()
    def generate(
        self,
        signal: torch.Tensor,
        temperature: float = 1.0,
        top_k: int = 0,
        guidance_scale: float = 1.0,
        prefix: torch.Tensor = None,
    ) -> torch.Tensor:
        """Sample one sequence per row of `signal` (B, L) -> tokens (B, L) in
        [0, 3]. The signal encoder runs once over the full signal; the LSTM
        then consumes c_i one step at a time next to the previously sampled
        token.

        guidance_scale w (CFG models only): per step the log-probs are
        combined as  uncond + w * (cond - uncond). w = 1 is plain conditional
        sampling; w > 1 pushes harder towards the signal. Guidance runs the
        conditional and null branches as one batch of 2B, fed the same sampled
        history, so it costs about twice as much.

        prefix (B, P) tokens, DIAGNOSTIC ONLY: the first P positions are forced
        to these tokens (the LSTM state is still updated step by step) and
        sampling starts at position P. The returned tokens include the prefix."""
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        if top_k < 0:
            raise ValueError("top_k must be non-negative")
        use_guidance = guidance_scale != 1.0
        if use_guidance and self.null_cond is None:
            raise ValueError("guidance_scale != 1 needs a model trained with --cfg_drop_prob > 0")

        self.eval()
        B, L = signal.shape
        P = 0
        if prefix is not None:
            if prefix.shape[0] != B or prefix.shape[1] > L:
                raise ValueError(f"prefix must be (B={B}, P<={L}), got {tuple(prefix.shape)}")
            prefix = prefix.to(signal.device)
            P = prefix.shape[1]
        cond = self.signal_encoder(signal)  # (B, L, condition_dim)
        if use_guidance:
            null = self.null_cond.view(1, 1, -1).to(cond.dtype).expand_as(cond)
            cond = torch.cat([cond, null], dim=0)  # (2B, L, D): first B conditional, last B null
        token = torch.full((cond.shape[0], 1), self.bos_token, dtype=torch.long, device=signal.device)
        hidden = None
        generated = []

        for i in range(L):
            logits, hidden = self.forward(token, cond=cond[:, i : i + 1], hidden=hidden)
            logits = logits[:, -1]
            if use_guidance:
                logp = F.log_softmax(logits, dim=-1)
                cond_lp, uncond_lp = logp[:B], logp[B:]
                logits = uncond_lp + guidance_scale * (cond_lp - uncond_lp)  # (B, V)
            logits = logits / temperature
            if 0 < top_k < logits.shape[-1]:
                values, indices = torch.topk(logits, k=top_k, dim=-1)
                filtered = torch.full_like(logits, float("-inf"))
                logits = filtered.scatter(-1, indices, values)
            if i < P:
                new_token = prefix[:, i : i + 1]  # forced real base
            else:
                new_token = torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)  # (B, 1)
            generated.append(new_token)
            token = torch.cat([new_token, new_token], dim=0) if use_guidance else new_token

        return torch.cat(generated, dim=1)


# --------------------------------------------------------------------------- #
# Lightning module
# --------------------------------------------------------------------------- #
class PromoterLSTMLightningModule(pl.LightningModule):
    def __init__(
        self,
        vocab_size: int = 4,
        embedding_dim: int = 128,
        condition_dim: int = 8,
        hidden_dim: int = 372,
        num_lstm_layers: int = 2,
        num_residual_mlp_blocks: int = 1,
        mlp_expansion: int = 4,
        output_head_expansion: int = 2,
        dropout: float = 0.2,
        signal_input_hidden: int = 16,
        signal_lstm_hidden: int = 32,
        signal_transform: str = "none",
        lr: float = 5e-4,
        warmup_steps: int = 1000,
        cfg_drop_prob: float = 0.0,
    ):
        super().__init__()
        self.save_hyperparameters()
        self.model = PromoterLSTM(
            vocab_size=vocab_size,
            embedding_dim=embedding_dim,
            condition_dim=condition_dim,
            hidden_dim=hidden_dim,
            num_lstm_layers=num_lstm_layers,
            num_residual_mlp_blocks=num_residual_mlp_blocks,
            mlp_expansion=mlp_expansion,
            output_head_expansion=output_head_expansion,
            dropout=dropout,
            signal_input_hidden=signal_input_hidden,
            signal_lstm_hidden=signal_lstm_hidden,
            signal_transform=signal_transform,
            use_cfg=cfg_drop_prob > 0,
        )

    @staticmethod
    def unpack_batch(batch: torch.Tensor):
        """(B, L, 6) -> tokens (B, L) from the DNA one-hot, forward signal (B, L)."""
        seqs = torch.argmax(batch[:, :, :4], dim=-1)
        signal = batch[:, :, 4]
        return seqs, signal

    def _shared_step(self, batch, train: bool = False):
        seqs, signal = self.unpack_batch(batch)
        B = seqs.shape[0]
        bos = torch.full((B, 1), self.model.bos_token, dtype=torch.long, device=seqs.device)
        input_tokens = torch.cat([bos, seqs[:, :-1]], dim=1)  # shifted right
        drop_mask = None
        if train and self.hparams.cfg_drop_prob > 0:
            # CFG: drop the whole signal of a random fraction of the sequences
            drop_mask = torch.rand(B, device=seqs.device) < self.hparams.cfg_drop_prob
        logits, _ = self.model(input_tokens, signal=signal, drop_mask=drop_mask)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), seqs.reshape(-1))
        acc = (logits.argmax(dim=-1) == seqs).float().mean()
        return loss, acc

    def training_step(self, batch, batch_idx):
        loss, acc = self._shared_step(batch, train=True)
        self.log("train_loss", loss, prog_bar=True, on_step=True, on_epoch=True)
        self.log("train_acc", acc, on_step=False, on_epoch=True)
        return loss

    def validation_step(self, batch, batch_idx):
        loss, acc = self._shared_step(batch)
        self.log("val_loss", loss, prog_bar=True, on_epoch=True)
        self.log("val_acc", acc, on_epoch=True)
        return loss

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.hparams.lr)

        def lr_lambda(step):
            if self.hparams.warmup_steps <= 0:
                return 1.0
            return min(step / self.hparams.warmup_steps, 1.0)

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "step"}}