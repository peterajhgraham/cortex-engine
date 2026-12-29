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


def attend(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    heads: int,
    mask: Tensor | None = None,
    causal: bool = False,
) -> Tensor:
    """Multi-head scaled dot-product attention on (B, N, D) tensors.

    Args:
        q:     (B, Lq, D)
        k, v:  (B, Lk, D)
        heads: number of heads; must divide D
        mask:  (B, Lk) bool, True where k/v positions are valid, or (B, Lq, Lk) per query
        causal: query i sees positions <= i only (no mask)
    Returns:
        (B, Lq, D)
    """
    q, k, v = (rearrange(t, "b n (h d) -> b h n d", h=heads) for t in (q, k, v))
    if mask is not None:
        mask = mask[:, None, None, :] if mask.ndim == 2 else mask[:, None]
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=causal)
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
        """(B, L, D_lat), (B, E, D_hid), (B, E) or (B, L, E) -> (B, L, D_lat)"""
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
        self.causal = config.causal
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
        x = x + self.drop(self.out_proj(attend(q, k, v, self.heads, causal=self.causal)))
        out: Tensor = x + self.drop(self.mlp(self.norm_mlp(x)))
        return out


class RecurrentBlock(nn.Module):
    """SelfAttentionBlock with a unidirectional GRU over the time-ordered latents
    in place of the attention."""

    def __init__(self, config: CortexConfig) -> None:
        super().__init__()
        d = config.latent_dim
        self.norm_gru = nn.LayerNorm(d)
        self.gru = nn.GRU(d, d, batch_first=True)
        self.norm_mlp = nn.LayerNorm(d)
        hidden = int(d * config.mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(d, hidden, bias=False), nn.GELU(), nn.Linear(hidden, d, bias=False)
        )
        self.drop = nn.Dropout(config.dropout)

    def forward(self, x: Tensor) -> Tensor:
        """(B, T, D) -> (B, T, D)"""
        x = x + self.drop(self.gru(self.norm_gru(x))[0])
        out: Tensor = x + self.drop(self.mlp(self.norm_mlp(x)))
        return out


class PerceiverEncoder(nn.Module):
    """Latents that read the spikes, then num_layers blocks over the latents.

    By default the latents are learned and read by cross-attention. With a rate
    path (config.rate_path) the time-ordered rate latents replace them or join them.
    """

    def __init__(self, config: CortexConfig) -> None:
        super().__init__()
        self.rate_path = config.rate_path
        if self.rate_path in ("off", "latents"):
            self.latents = nn.Parameter(torch.randn(config.num_latents, config.latent_dim) * 0.02)
        if self.rate_path != "only":
            self.cross_attn = CrossAttentionBlock(config)
        self.self_attn_blocks = nn.ModuleList(
            RecurrentBlock(config) if i < config.recurrent_layers else SelfAttentionBlock(config)
            for i in range(config.num_layers)
        )
        self.final_norm = nn.LayerNorm(config.latent_dim)

    def forward(
        self,
        tokens: Tensor | None,
        mask: Tensor | None = None,
        rates: Tensor | None = None,
        token_bins: Tensor | None = None,
    ) -> Tensor:
        """Args:
            tokens: (B, E, D_hid), or None with rate_path "only"
            mask: (B, E) validity of the tokens
            rates: (B, T, D_lat) rate latents, with a rate path
            token_bins: (B, E) time bin of every token, for rate_path "tokens"
        Returns:
            (B, L, D_lat); L is T, or num_latents + T for "latents" (rate latents last)
        """
        if self.rate_path == "only":
            x = _given(rates)
        elif self.rate_path == "tokens":
            x = self._read_own_bin(_given(rates), _given(tokens), _given(mask), _given(token_bins))
        else:
            tokens = _given(tokens)
            x = self.cross_attn(self.latents.expand(tokens.shape[0], -1, -1), tokens, mask)
            if self.rate_path == "latents":
                x = torch.cat([x, _given(rates)], dim=1)
        for block in self.self_attn_blocks:
            x = block(x)
        out: Tensor = self.final_norm(x)
        return out

    def _read_own_bin(
        self, rates: Tensor, tokens: Tensor, mask: Tensor, token_bins: Tensor
    ) -> Tensor:
        """Each rate latent attends to the tokens of its own bin; an empty bin reads nothing."""
        bins = torch.arange(rates.shape[1], device=rates.device)
        own = mask[:, None, :] & (token_bins[:, None, :] == bins[None, :, None])  # (B, T, E)
        some = own.any(-1, keepdim=True)
        read: Tensor = self.cross_attn(rates, tokens, own | ~some)  # no all-False row: it is NaN
        return torch.where(some, read, rates)


def _given(x: Tensor | None) -> Tensor:
    if x is None:
        raise ValueError("this rate_path needs an input that was not passed")
    return x
