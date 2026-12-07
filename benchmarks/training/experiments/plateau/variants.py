"""Model modifications for the plateau experiments."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from cortex.models import CortexModel


class PerDimOut(nn.Module):
    """(B, behavior_dim, d) -> (B, behavior_dim, 1): one projection per output dim."""

    def __init__(self, n: int, d: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(n, d))
        nn.init.uniform_(self.weight, -(d**-0.5), d**-0.5)  # nn.Linear's default range

    def forward(self, x: Tensor) -> Tensor:
        return torch.einsum("bnd,nd->bn", x, self.weight)[..., None]


def apply(name: str, model: CortexModel) -> None:
    cfg = model.config
    for part in name.split("+"):
        if part == "base":
            continue
        elif part == "perdim":  # separate readout per behaviour dimension
            model.behavior_head.out_proj = PerDimOut(cfg.behavior_dim, cfg.latent_dim)
        elif part == "lat1":  # latents at unit scale (survive the cross-attn residual)
            with torch.no_grad():
                model.encoder.latents.normal_(0.0, 1.0)
        elif part == "q1":  # behaviour queries at unit scale (non-uniform attention at init)
            with torch.no_grad():
                model.behavior_head.query.normal_(0.0, 1.0)
        elif part == "emb1":  # token embeddings at unit scale
            with torch.no_grad():
                for e in (
                    model.tokenizer.neuron_emb,
                    model.tokenizer.time_emb,
                    model.tokenizer.value_emb,
                ):
                    e.weight.normal_(0.0, 1.0)
        else:
            raise ValueError(part)
