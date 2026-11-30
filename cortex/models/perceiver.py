"""Perceiver encoder: cross-attention from spike tokens into a learned latent
array, then self-attention within it (Jaegle et al. 2021, Perceiver IO).

The fixed-size latent array is what makes the model independent of how many
neurons a session records.

Shapes:
    tokens:  (B, E, hidden_dim)  padded spike tokens, with a (B, E) validity mask
    latents: (B, L, latent_dim)
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import Tensor, nn

from cortex.models.config import CortexConfig


def attend(q: Tensor, k: Tensor, v: Tensor, heads: int, mask: Tensor | None = None) -> Tensor:
    """Multi-head scaled dot-product attention on (B, N, D) tensors.

    Args:
        q:     (B, Lq, D)
        k, v:  (B, Lk, D)
        heads: number of heads; must divide D
        mask:  (B, Lk) bool, True where k/v positions are valid
    Returns:
        (B, Lq, D)
    """
    q, k, v = (rearrange(t, "b n (h d) -> b h n d", h=heads) for t in (q, k, v))
    attn_mask = None if mask is None else mask[:, None, None, :]
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
    return rearrange(out, "b h n d -> b n (h d)")


class CrossAttentionBlock(nn.Module):
    """Latents attend to spike tokens (pre-norm, residual)."""

    def __init__(self, config: CortexConfig) -> None:
        super().__init__()
        d = config.latent_dim
        self.heads = config.cross_attn_heads
        self.norm_q = nn.LayerNorm(d)
        self.norm_kv = nn.LayerNorm(config.hidden_dim)
        self.q_proj = nn.Linear(d, d, bias=False)
        self.kv_proj = nn.Linear(config.hidden_dim, 2 * d, bias=False)
        self.out_proj = nn.Linear(d, d, bias=False)
        self.drop = nn.Dropout(config.dropout)

    def forward(self, latents: Tensor, tokens: Tensor, mask: Tensor | None = None) -> Tensor:
        """(B, L, D_lat), (B, E, D_hid), (B, E) -> (B, L, D_lat)"""
        k, v = self.kv_proj(self.norm_kv(tokens)).chunk(2, dim=-1)
        out: Tensor = self.out_proj(
            attend(self.q_proj(self.norm_q(latents)), k, v, self.heads, mask)
        )
        dropped: Tensor = self.drop(out)
        return latents + dropped


class SelfAttentionBlock(nn.Module):
    """Standard pre-norm transformer block over the latent array."""

    def __init__(self, config: CortexConfig) -> None:
        super().__init__()
        d = config.latent_dim
        self.heads = config.num_heads
        self.norm_attn = nn.LayerNorm(d)
        self.qkv_proj = nn.Linear(d, 3 * d, bias=False)
        self.out_proj = nn.Linear(d, d, bias=False)
        self.norm_mlp = nn.LayerNorm(d)
        hidden = int(d * config.mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(d, hidden, bias=False), nn.GELU(), nn.Linear(hidden, d, bias=False)
        )
        self.drop = nn.Dropout(config.dropout)

    def forward(self, x: Tensor) -> Tensor:
        """(B, L, D) -> (B, L, D)"""
        q, k, v = self.qkv_proj(self.norm_attn(x)).chunk(3, dim=-1)
        x = x + self.drop(self.out_proj(attend(q, k, v, self.heads)))
        out: Tensor = x + self.drop(self.mlp(self.norm_mlp(x)))
        return out


class PerceiverEncoder(nn.Module):
    """Cross-attention into learned latents, then num_layers self-attention blocks."""

    def __init__(self, config: CortexConfig) -> None:
        super().__init__()
        self.latents = nn.Parameter(torch.randn(config.num_latents, config.latent_dim) * 0.02)
        self.cross_attn = CrossAttentionBlock(config)
        self.self_attn_blocks = nn.ModuleList(
            SelfAttentionBlock(config) for _ in range(config.num_layers)
        )
        self.final_norm = nn.LayerNorm(config.latent_dim)

    def forward(self, tokens: Tensor, mask: Tensor | None = None) -> Tensor:
        """(B, E, D_hid), (B, E) -> (B, L, D_lat)"""
        x = self.cross_attn(self.latents.expand(tokens.shape[0], -1, -1), tokens, mask)
        for block in self.self_attn_blocks:
            x = block(x)
        out: Tensor = self.final_norm(x)
        return out
