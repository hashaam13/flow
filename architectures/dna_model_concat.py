"""
CNN denoiser for discrete flow matching on DNA, with class conditioning by
CONCATENATION to the input sequence (instead of injection into every layer).

Input to the first conv:  [ one-hot(x_t) (V channels) ; class embedding (C channels) ]
                          -> (B, V + C, L)

The class embedding is a learned table of shape (num_classes, C * L), so each
class owns a length-L vector per conditioning channel. With C = 1 the 4 x 500
one-hot matrix becomes 5 x 500 (or 5 x 500 -> 6 x 500 in the mask-source case,
where V = 5).

Time is still injected into every layer (it is not a class condition).
No classifier-free guidance: there is no null class and no dropout of labels.
"""

import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class GaussianFourierProjection(nn.Module):
    """Gaussian random features for encoding time steps."""

    def __init__(self, embed_dim, scale=30.0):
        super().__init__()
        self.W = nn.Parameter(torch.randn(embed_dim // 2) * scale, requires_grad=False)

    def forward(self, x):
        x_proj = x[:, None] * self.W[None, :] * 2 * np.pi
        return torch.cat([torch.sin(x_proj), torch.cos(x_proj)], dim=-1)


class Dense(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.dense = nn.Linear(input_dim, output_dim)

    def forward(self, x):
        return self.dense(x)[...]


class CNNConcatModel(nn.Module):
    def __init__(
        self,
        vocab_size,
        hidden_dim,
        num_cnn_stacks,
        p_dropout,
        num_classes,
        seq_length,
        cond_mode="broadcast",   # "broadcast": cond_dim-vector tiled to every position
                                 # "positional": per-class (cond_channels x seq_length) map
        cond_dim=8,
        cond_channels=1,
    ):
        super().__init__()
        self.alphabet_size = vocab_size
        self.num_cls = num_classes
        self.seq_length = seq_length
        self.cond_mode = cond_mode
        self.cond_channels = cond_channels

        # Labels are 0-indexed.
        if cond_mode == "broadcast":
            # one small learned vector per class, copied to every position
            self.cond_embedder = nn.Embedding(num_classes, cond_dim)
            n_cond = cond_dim
        elif cond_mode == "positional":
            self.cond_embedder = nn.Embedding(num_classes, cond_channels * seq_length)
            n_cond = cond_channels
        else:
            raise ValueError(f"Unknown cond_mode: {cond_mode}")

        # Input conv sees one-hot channels + conditioning channels
        self.linear = nn.Conv1d(
            self.alphabet_size + n_cond, hidden_dim, kernel_size=9, padding=4
        )
        self.time_embedder = nn.Sequential(
            GaussianFourierProjection(embed_dim=hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
        )

        self.num_layers = 5 * num_cnn_stacks
        base_convs = [
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=9, padding=4),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=9, padding=4),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=9, dilation=4, padding=16),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=9, dilation=16, padding=64),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=9, dilation=64, padding=256),
        ]
        self.convs = nn.ModuleList(
            [copy.deepcopy(layer) for layer in base_convs for _ in range(num_cnn_stacks)]
        )
        self.time_layers = nn.ModuleList(
            [Dense(hidden_dim, hidden_dim) for _ in range(self.num_layers)]
        )
        self.norms = nn.ModuleList(
            [nn.LayerNorm(hidden_dim) for _ in range(self.num_layers)]
        )
        self.final_conv = nn.Sequential(
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=1),
            nn.ReLU(),
            nn.Conv1d(hidden_dim, self.alphabet_size, kernel_size=1),
        )
        self.dropout = nn.Dropout(p_dropout)

    def forward(self, x, t, cls):
        """
        x:   (B, L) integer tokens  (or (B, L, V) already one-hot)
        t:   (B,) time
        cls: (B,) integer class labels in [0, num_classes)
        returns logits (B, L, V)
        """
        if x.dim() == 3:
            seq_encoded = x
        else:
            seq_encoded = F.one_hot(x.long(), num_classes=self.alphabet_size).float()
        B, L, _ = seq_encoded.shape

        time_emb = F.relu(self.time_embedder(t))

        # (B, V, L)
        feat = seq_encoded.permute(0, 2, 1)
        # (B, C, L) class conditioning
        emb = self.cond_embedder(cls.long())
        if self.cond_mode == "broadcast":
            cond = emb[:, :, None].expand(-1, -1, L)       # (B, cond_dim, L)
        else:
            cond = emb.view(B, self.cond_channels, L)      # (B, C, L)
        # concatenate along channel axis -> (B, V + C, L)
        feat = torch.cat([feat, cond], dim=1)
        feat = F.relu(self.linear(feat))

        for i in range(self.num_layers):
            h = self.dropout(feat.clone())
            h = h + self.time_layers[i](time_emb)[:, :, None]
            h = self.norms[i](h.permute(0, 2, 1))
            h = F.relu(self.convs[i](h.permute(0, 2, 1)))
            feat = h + feat if h.shape == feat.shape else h

        feat = self.final_conv(feat)
        return feat.permute(0, 2, 1)