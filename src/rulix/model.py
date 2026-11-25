"""
The RULix network: a causal xLSTM encoder with two heads.

    window (B, T, C) --Linear--> xLSTM block stack --> hidden states (B, T, D)
        |-- health head    Linear(D, 3) per step          -> health X'(t), P(healthy)
        |-- dynamics head  cross-attention over the grid  -> log mu, log sigma

The encoder is causal by construction (the mLSTM parallel form is lower
triangular, the sLSTM is recurrent). With left-aligned content and trailing
pads no real step ever sees a pad. The stack has no mask API, masking happens
in the dynamics head only (key padding in the cross-attention).

The dynamics head reads the operator curves off the encoded window with
grid-query cross-attention. Architecturally this follows the
AttentionOperator of OpenFIM (github.com/FIM4Science/OpenFIM @ cee2bb5, MIT)
in its GNOT-style repeated-query branch, reimplemented directly on
``nn.MultiheadAttention``. The operators are predicted in log space and
exponentiated at simulation time.
"""

from __future__ import annotations

from dataclasses import dataclass, fields

import torch
from torch import nn

from xlstm import (
    xLSTMBlockStack, xLSTMBlockStackConfig,
    mLSTMBlockConfig, mLSTMLayerConfig,
    sLSTMBlockConfig, sLSTMLayerConfig, FeedForwardConfig,
)


@dataclass
class ModelConfig:
    in_channels: int = 32
    embedding_dim: int = 512
    num_blocks: int = 4
    context_length: int = 256
    slstm_backend: str = "vanilla"
    dyn_layers: int = 2
    dyn_heads: int = 4


class GridCrossAttention(nn.Module):
    """Grid queries attend over the encoded window, one output vector per
    grid point (see module doc for provenance)."""

    def __init__(self, dim: int, n_layers: int = 2, n_heads: int = 4,
                 out_features: int = 2):
        super().__init__()
        self.query_embed = nn.Sequential(
            nn.Linear(1, dim), nn.GELU(), nn.Linear(dim, dim))
        self.attn = nn.ModuleList(
            nn.MultiheadAttention(dim, n_heads, batch_first=True)
            for _ in range(n_layers))
        self.norm1 = nn.ModuleList(nn.LayerNorm(dim) for _ in range(n_layers))
        self.ff = nn.ModuleList(
            nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(),
                          nn.Linear(4 * dim, dim))
            for _ in range(n_layers))
        self.norm2 = nn.ModuleList(nn.LayerNorm(dim) for _ in range(n_layers))
        self.out = nn.Linear(dim, out_features)

    def forward(self, h, mask, grid):
        # h (B, T, D), mask (B, T) True = valid, grid (G,)
        q = self.query_embed(grid[:, None])[None].expand(h.shape[0], -1, -1)
        for attn, n1, ff, n2 in zip(self.attn, self.norm1, self.ff, self.norm2):
            a, _ = attn(q, h, h, key_padding_mask=~mask, need_weights=False)
            q = n1(q + a)
            q = n2(q + ff(q))
        return self.out(q)                               # (B, G, out_features)


def _stack_config(cfg: ModelConfig) -> xLSTMBlockStackConfig:
    """num_blocks - 1 mLSTM blocks, then one sLSTM block."""
    mlstm = mLSTMBlockConfig(mlstm=mLSTMLayerConfig(
        conv1d_kernel_size=3, num_heads=4, qkv_proj_blocksize=4))
    slstm = sLSTMBlockConfig(
        slstm=sLSTMLayerConfig(
            backend=cfg.slstm_backend, num_heads=4, conv1d_kernel_size=3,
            bias_init="powerlaw_blockdependent"),
        feedforward=FeedForwardConfig(proj_factor=1.3, act_fn="gelu"))
    return xLSTMBlockStackConfig(
        mlstm_block=mlstm, slstm_block=slstm, slstm_at=[cfg.num_blocks - 1],
        context_length=cfg.context_length, embedding_dim=cfg.embedding_dim,
        num_blocks=cfg.num_blocks)


class RULixModel(nn.Module):
    def __init__(self, cfg: ModelConfig | None = None):
        super().__init__()
        self.cfg = cfg = cfg or ModelConfig()
        D = cfg.embedding_dim
        self.in_proj = nn.Linear(cfg.in_channels, D)
        self.encoder = xLSTMBlockStack(_stack_config(cfg))
        self.dyn_head = GridCrossAttention(
            D, n_layers=cfg.dyn_layers, n_heads=cfg.dyn_heads, out_features=2)
        self.health_head = nn.Linear(D, 3)
        self.scale_proj = nn.Linear(2 * cfg.in_channels, D)

    def encode(self, x, mean, std):
        """Causal hidden states (B, T, D) from normalised inputs and statistics."""
        return self.encoder(self.in_proj(x) + self.scale_proj(torch.cat([mean, std], dim=-1)))

    def forward(self, x, mean, std, mask, grid) -> dict:
        """x (B, T, C) normalised windows with their statistics mean and std
        (log std) per step, mask (B, T) True = real step, grid (G,) query
        locations for the dynamics head."""
        h = self.encode(x, mean, std)
        health = self.health_head(h)
        return {
            "sde_mu": self.dyn_head(h, mask, grid),
            "health_mu": health[..., 0],
            "health_log_std": health[..., 1].clamp(-5.0, 0.0),
            "health_logit0": health[..., 2],
        }


def load_checkpoint(path, map_location="cpu") -> RULixModel:
    """Load a RULix checkpoint."""
    ckpt = torch.load(path, map_location=map_location, weights_only=True)
    cfg = ckpt["config"]
    known = {f.name for f in fields(ModelConfig)}
    mcfg = ModelConfig(**{k: v for k, v in cfg.items() if k in known})
    model = RULixModel(mcfg)
    model.load_state_dict(ckpt["state_dict"])
    return model
