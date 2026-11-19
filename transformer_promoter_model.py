"""Decoder-only, signal-prefix-conditioned autoregressive Transformer for promoters."""
import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl

NUCLEOTIDES = ["A", "C", "G", "T"]


def tokens_to_seqs(tokens):
    tokens = tokens.detach().cpu().numpy()
    return ["".join(NUCLEOTIDES[int(t)] for t in row) for row in tokens]


def apply_signal_transform(signal, transform):
    if transform == "none":
        return signal
    if transform == "log1p":
        return torch.sign(signal) * torch.log1p(signal.abs())
    raise ValueError(f"Unknown signal_transform: {transform}")


@torch.no_grad()
def print_signal_stats(loader, name, max_batches=20):
    chunks = []
    for i, batch in enumerate(loader):
        chunks.append(batch[:, :, 4].float().flatten())
        if i + 1 >= max_batches:
            break
    if not chunks:
        print(f"[signal stats | {name}] empty dataset")
        return
    x = torch.cat(chunks)
    qs = torch.quantile(x[:16_000_000], torch.tensor([0.01, 0.5, 0.99, 0.999]))
    print(f"[signal stats | {name}] n={x.numel():,} min={x.min():.4g} max={x.max():.4g} mean={x.mean():.4g} std={x.std():.4g} | p1={qs[0]:.4g} p50={qs[1]:.4g} p99={qs[2]:.4g} p99.9={qs[3]:.4g}")


def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


class CachedCausalSelfAttention(nn.Module):
    def __init__(self, d_model=384, n_heads=6, dropout=0.1):
        super().__init__()
        if d_model % n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out = nn.Linear(d_model, d_model)
        self.dropout = dropout

    def forward(self, x, past_kv=None, use_cache=False):
        # x: (B,T,D); past_kv stores keys/values for all earlier positions.
        B, T, D = x.shape
        qkv = self.qkv(x).view(B, T, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # B,H,T,HD
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        if past_kv is not None:
            k = torch.cat([past_kv[0], k], dim=2)
            v = torch.cat([past_kv[1], v], dim=2)
        present = (k, v) if use_cache else None
        # During full-sequence training, apply a triangular causal mask. During
        # cached decoding, each query is the newest token and all keys are past/current.
        if past_kv is None:
            y = F.scaled_dot_product_attention(q, k, v, dropout_p=self.dropout if self.training else 0.0, is_causal=True)
        else:
            y = F.scaled_dot_product_attention(q, k, v, dropout_p=self.dropout if self.training else 0.0, is_causal=False)
        y = y.transpose(1, 2).contiguous().view(B, T, D)
        return self.out(y), present


class TransformerBlock(nn.Module):
    def __init__(self, d_model=384, n_heads=6, ff_mult=4, dropout=0.1):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CachedCausalSelfAttention(d_model, n_heads, dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(nn.Linear(d_model, ff_mult*d_model), nn.GELU(), nn.Dropout(dropout), nn.Linear(ff_mult*d_model, d_model), nn.Dropout(dropout))
        self.resid_dropout = nn.Dropout(dropout)

    def forward(self, x, past_kv=None, use_cache=False):
        a, present = self.attn(self.ln1(x), past_kv=past_kv, use_cache=use_cache)
        x = x + self.resid_dropout(a)
        x = x + self.ff(self.ln2(x))
        return x, present


class PromoterTransformer(nn.Module):
    """Decoder-only Transformer. Signal is a prefix, so every DNA position can
    attend to the entire signal while DNA attention remains strictly causal."""
    def __init__(self, d_model=384, n_layers=7, n_heads=6, ff_mult=4, dropout=0.1,
                 max_length=1024, signal_transform="none"):
        super().__init__()
        self.vocab_size = 4
        self.d_model = d_model
        self.max_length = max_length
        self.signal_transform = signal_transform
        self.signal_proj = nn.Sequential(nn.Linear(1, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.dna_proj = nn.Linear(4, d_model, bias=False)
        self.bos = nn.Parameter(torch.zeros(d_model))
        self.signal_type = nn.Parameter(torch.zeros(1, 1, d_model))
        self.dna_type = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos_emb = nn.Embedding(2 * max_length, d_model)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([TransformerBlock(d_model, n_heads, ff_mult, dropout) for _ in range(n_layers)])
        self.final_ln = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 4, bias=False)
        nn.init.normal_(self.pos_emb.weight, std=0.02)
        nn.init.normal_(self.bos, std=0.02)

    def _signal_embeddings(self, signal):
        signal = apply_signal_transform(signal.float(), self.signal_transform)
        return self.signal_proj(signal.unsqueeze(-1)) + self.signal_type

    def _dna_embeddings(self, dna_onehot=None, token_ids=None, positions=None, is_bos=None):
        if token_ids is not None:
            x = self.dna_proj(F.one_hot(token_ids.clamp(0, 3), num_classes=4).float())
        else:
            x = self.dna_proj(dna_onehot.float())
        if is_bos is not None:
            x = torch.where(is_bos[..., None], self.bos.view(1, 1, -1), x)
        x = x + self.dna_type
        if positions is not None:
            x = x + self.pos_emb(positions)
        return x

    def forward(self, seqs, signal, use_cache=False):
        """Training: seqs (B,L) token ids; returns logits (B,L,4), predicting seqs."""
        B, L = seqs.shape
        if L > self.max_length:
            raise ValueError(f"Sequence length {L} exceeds max_length={self.max_length}")
        # Signal prefix has positions 0..L-1. DNA inputs occupy L..2L-1.
        sig = self._signal_embeddings(signal) + self.pos_emb(torch.arange(L, device=seqs.device))[None]
        shifted = torch.zeros((B, L), dtype=torch.long, device=seqs.device)
        if L > 1:
            shifted[:, 1:] = seqs[:, :-1]
        dna = self.dna_proj(F.one_hot(shifted, num_classes=4).float()) + self.dna_type
        dna[:, 0] = self.bos + self.dna_type[0, 0]
        dna_pos = torch.arange(L, 2*L, device=seqs.device)
        dna = dna + self.pos_emb(dna_pos)[None]
        x = self.drop(torch.cat([sig, dna], dim=1))
        for block in self.blocks:
            x, _ = block(x)
        logits = self.head(self.final_ln(x[:, L:, :]))
        return logits

    @torch.no_grad()
    def generate(self, signal, temperature=1.0, top_k=0):
        """Autoregressively sample (B,L) tokens using a KV cache. Signal prefix
        is processed once; each subsequent step processes only one DNA token."""
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        if top_k < 0:
            raise ValueError("top_k must be non-negative")
        self.eval()
        B, L = signal.shape
        if L > self.max_length:
            raise ValueError(f"Signal length {L} exceeds max_length={self.max_length}")
        sig = self._signal_embeddings(signal)
        sig_pos = torch.arange(L, device=signal.device)
        x = sig + self.pos_emb(sig_pos)[None]
        caches = [None] * len(self.blocks)
        # Prime the KV cache with the complete signal prefix.
        for i, block in enumerate(self.blocks):
            x, caches[i] = block(x, use_cache=True)
        # Feed BOS at the first DNA position; its output predicts base 0.
        dna_pos0 = torch.full((B, 1), L, dtype=torch.long, device=signal.device)
        x = self.bos.view(1, 1, -1).expand(B, 1, -1) + self.dna_type + self.pos_emb(dna_pos0)
        generated = []
        for step in range(L):
            if step > 0:
                tok = generated[-1]
                pos = torch.full((B, 1), L + step, dtype=torch.long, device=signal.device)
                x = self.dna_proj(F.one_hot(tok, num_classes=4).float()) + self.dna_type + self.pos_emb(pos)
            for i, block in enumerate(self.blocks):
                x, caches[i] = block(x, past_kv=caches[i], use_cache=True)
            logits = self.head(self.final_ln(x[:, -1])) / temperature
            if 0 < top_k < logits.shape[-1]:
                values, indices = torch.topk(logits, k=top_k, dim=-1)
                filtered = torch.full_like(logits, float("-inf"))
                logits = filtered.scatter(-1, indices, values)
            tok = torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)
            generated.append(tok)
        return torch.cat(generated, dim=1)


class PromoterTransformerLightningModule(pl.LightningModule):
    def __init__(self, d_model=384, n_layers=7, n_heads=6, ff_mult=4, dropout=0.1,
                 max_length=1024, signal_transform="none", lr=5e-4, warmup_steps=1000):
        super().__init__()
        self.save_hyperparameters()
        self.model = PromoterTransformer(d_model=d_model, n_layers=n_layers, n_heads=n_heads,
            ff_mult=ff_mult, dropout=dropout, max_length=max_length, signal_transform=signal_transform)

    @staticmethod
    def unpack_batch(batch):
        seqs = torch.argmax(batch[:, :, :4], dim=-1)
        signal = batch[:, :, 4]
        return seqs, signal

    def _shared_step(self, batch):
        seqs, signal = self.unpack_batch(batch)
        logits = self.model(seqs, signal)
        loss = F.cross_entropy(logits.reshape(-1, 4), seqs.reshape(-1))
        acc = (logits.argmax(-1) == seqs).float().mean()
        return loss, acc

    def training_step(self, batch, batch_idx):
        loss, acc = self._shared_step(batch)
        self.log("train_loss", loss, prog_bar=True, on_step=True, on_epoch=True, batch_size=batch.shape[0])
        self.log("train_acc", acc, on_step=False, on_epoch=True, batch_size=batch.shape[0])
        return loss

    def validation_step(self, batch, batch_idx):
        loss, acc = self._shared_step(batch)
        self.log("val_loss", loss, prog_bar=True, on_epoch=True, batch_size=batch.shape[0])
        self.log("val_acc", acc, on_epoch=True, batch_size=batch.shape[0])
        return loss

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.hparams.lr)
        def lr_lambda(step):
            if self.hparams.warmup_steps <= 0:
                return 1.0
            return min((step + 1) / self.hparams.warmup_steps, 1.0)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "step"}}
