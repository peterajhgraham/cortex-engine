"""Model configuration, validated by Pydantic.

Three reference sizes:
    Cortex-XS  ~5M params   5 layers, 256 dim,  4 heads, 128 latents
    Cortex-S  ~25M params   7 layers, 512 dim,  8 heads, 256 latents
    Cortex-M  ~80M params  11 layers, 768 dim, 12 heads, 384 latents
"""

from __future__ import annotations

from pydantic import BaseModel, Field, model_validator


class CortexConfig(BaseModel, frozen=True):
    """Architecture of a Cortex model."""

    # Tokens (one per spike event)
    hidden_dim: int = Field(..., gt=0)
    max_neurons: int = Field(..., gt=0)
    max_time_bins: int = Field(..., gt=0)
    spike_value_buckets: int = Field(8, gt=0)

    # Perceiver latent array
    num_latents: int = Field(..., gt=0)
    latent_dim: int = Field(..., gt=0)
    cross_attn_heads: int = Field(..., gt=0)
    num_layers: int = Field(..., gt=0)
    num_heads: int = Field(..., gt=0)
    mlp_ratio: float = Field(4.0, gt=0)

    # Heads
    behavior_dim: int = Field(..., gt=0)
    use_masked_spike_head: bool = True

    # Triton kernels (CUDA only; PyTorch fallback elsewhere)
    use_kernels: bool = False

    @model_validator(mode="after")
    def _heads_divide_latent_dim(self) -> CortexConfig:
        for name in ("num_heads", "cross_attn_heads"):
            if self.latent_dim % getattr(self, name):
                raise ValueError(f"latent_dim ({self.latent_dim}) must be divisible by {name}")
        return self


CORTEX_XS = CortexConfig(
    hidden_dim=256,
    max_neurons=512,
    max_time_bins=1024,
    num_latents=128,
    latent_dim=256,
    cross_attn_heads=4,
    num_layers=5,
    num_heads=4,
    behavior_dim=2,
)

CORTEX_S = CortexConfig(
    hidden_dim=512,
    max_neurons=512,
    max_time_bins=1024,
    num_latents=256,
    latent_dim=512,
    cross_attn_heads=8,
    num_layers=7,
    num_heads=8,
    behavior_dim=2,
)

CORTEX_M = CortexConfig(
    hidden_dim=768,
    max_neurons=512,
    max_time_bins=1024,
    num_latents=384,
    latent_dim=768,
    cross_attn_heads=12,
    num_layers=11,
    num_heads=12,
    behavior_dim=2,
)
