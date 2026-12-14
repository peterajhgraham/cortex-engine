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
    # Multi-session: one learned vector per session, added to every token of that
    # session's units (0 = single-session model, no session table).
    num_sessions: int = Field(0, ge=0)

    # Perceiver latent array
    num_latents: int = Field(..., gt=0)
    latent_dim: int = Field(..., gt=0)
    cross_attn_heads: int = Field(..., gt=0)
    num_layers: int = Field(..., gt=0)
    num_heads: int = Field(..., gt=0)
    mlp_ratio: float = Field(4.0, gt=0)
    dropout: float = Field(0.0, ge=0, lt=1)  # residual dropout in every attention/MLP block

    # Heads
    behavior_dim: int = Field(..., gt=0)
    # One readout vector per behaviour dimension. The default (False) shares one
    # readout across dimensions, as every checkpoint before 2026-12 was trained;
    # with near-uniform attention at init that predicts vx = vy and stalls
    # training on a seed-dependent plateau (benchmarks/training/experiments).
    per_dim_readout: bool = False
    use_masked_spike_head: bool = False  # self-supervised pretraining head (training only)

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


def config_from_checkpoint(
    stored: object, default: CortexConfig = CORTEX_S, heads: bool = False
) -> CortexConfig:
    """Rebuild the CortexConfig pickled in a checkpoint under the current schema.

    Older checkpoints carry fields that no longer exist and lack newer ones;
    re-validating their attributes drops the former and defaults the latter.
    heads=False (inference) drops the training-only masked-spike head.
    """
    config = default if stored is None else CortexConfig.model_validate(dict(vars(stored)))
    return config if heads else config.model_copy(update={"use_masked_spike_head": False})
