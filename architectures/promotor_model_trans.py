
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class GaussianFourierProjection(nn.Module):
    """Fixed Gaussian random Fourier features for time."""

    def __init__(self, embed_dim, scale=16.0):
        super().__init__()
        self.register_buffer("W", torch.randn(embed_dim // 2) * scale)

    def forward(self, t):
        x_proj = t[:, None] * self.W[None, :] * 2 * math.pi
        return torch.cat([torch.sin(x_proj), torch.cos(x_proj)], dim=-1)


class TransformerBlock(nn.Module):
    """Pre-LN bidirectional block with QK-norm and AdaLN time conditioning."""

    def __init__(self, hidden_dim=384, num_heads=6, ff_dim=1600, dropout=0.0):
        super().__init__()
        assert hidden_dim % num_heads == 0

        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.dropout = dropout

        # elementwise_affine=False: scale/shift come from AdaLN instead.
        self.norm1 = nn.LayerNorm(hidden_dim, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(hidden_dim, elementwise_affine=False)

        self.qkv = nn.Linear(hidden_dim, 3 * hidden_dim)
        self.proj = nn.Linear(hidden_dim, hidden_dim)

        # QK-norm: the key stabiliser. Bounds attention logits.
        self.q_norm = nn.LayerNorm(self.head_dim)
        self.k_norm = nn.LayerNorm(self.head_dim)

        self.fc1 = nn.Linear(hidden_dim, ff_dim)
        self.fc2 = nn.Linear(ff_dim, hidden_dim)

        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)

        # AdaLN: 6 modulation vectors (shift/scale/gate per sublayer).
        self.ada = nn.Linear(hidden_dim, 6 * hidden_dim)
        nn.init.zeros_(self.ada.weight)
        nn.init.zeros_(self.ada.bias)   # blocks start as identity

    def attention(self, x):
        B, L, D = x.shape
        qkv = self.qkv(x).reshape(B, L, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)

        q = self.q_norm(q)
        k = self.k_norm(k)

        attn = F.scaled_dot_product_attention(
            q, k, v,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=False,
        )
        attn = attn.transpose(1, 2).contiguous().reshape(B, L, D)
        return self.proj(attn)

    def forward(self, x, time_emb):
        sh1, sc1, g1, sh2, sc2, g2 = self.ada(time_emb).chunk(6, dim=-1)

        h = self.norm1(x) * (1 + sc1[:, None, :]) + sh1[:, None, :]
        x = x + g1[:, None, :].tanh() * self.drop(self.attention(h))

        h = self.norm2(x) * (1 + sc2[:, None, :]) + sh2[:, None, :]
        h = self.fc2(self.drop(self.act(self.fc1(h))))
        x = x + g2[:, None, :].tanh() * self.drop(h)

        return x


class PromoterModel(nn.Module):
    """
    Transformer DFM denoiser for conditional promoter generation.

    x:      (B, L) discrete tokens
    signal: (B, L, 1) conditioning signal
    t:      (B,) flow time
    -> logits: (B, L, vocab_size)
    """

    def __init__(
        self,
        vocab_size,
        hidden_dim=384,
        num_layers=7,
        num_heads=6,
        ff_dim=1600,
        max_length=1024,
        time_embed_dim=256,
        dropout=0.0,
        fourier_scale=16.0,
    ):
        super().__init__()

        self.alphabet_size = vocab_size
        self.hidden_dim = hidden_dim
        self.max_length = max_length
        self.num_layers = num_layers

        self.token_embed = nn.Embedding(vocab_size, hidden_dim)
        self.signal_embed = nn.Linear(1, hidden_dim)
        self.pos_embed = nn.Parameter(torch.randn(1, max_length, hidden_dim) * 0.02)

        self.time_embed = nn.Sequential(
            GaussianFourierProjection(time_embed_dim, scale=fourier_scale),
            nn.Linear(time_embed_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        self.blocks = nn.ModuleList([
            TransformerBlock(hidden_dim, num_heads, ff_dim, dropout)
            for _ in range(num_layers)
        ])

        self.final_norm = nn.LayerNorm(hidden_dim)
        self.final = nn.Linear(hidden_dim, vocab_size)

        self.apply(self._init)
        self._scale_residual_init()

    def _init(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def _scale_residual_init(self):
        # Keep residual-stream variance from growing with depth.
        s = 1.0 / math.sqrt(2 * self.num_layers)
        for b in self.blocks:
            b.proj.weight.data.mul_(s)
            b.fc2.weight.data.mul_(s)
        # AdaLN layers must stay at zero.
        for b in self.blocks:
            nn.init.zeros_(b.ada.weight)
            nn.init.zeros_(b.ada.bias)
        nn.init.zeros_(self.final.weight)
        nn.init.zeros_(self.final.bias)

    def forward(self, x, signal, t):
        B, L = x.shape
        assert L <= self.max_length, f"Sequence length {L} exceeds {self.max_length}"

        h = self.token_embed(x.long()) + self.signal_embed(signal) + self.pos_embed[:, :L, :]
        t_emb = self.time_embed(t)

        for block in self.blocks:
            h = block(h, t_emb)

        return self.final(self.final_norm(h))