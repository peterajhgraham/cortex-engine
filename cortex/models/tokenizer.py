"""Spike tokenizer: each (neuron_id, time_bin, value) event becomes one token.

token = neuron_emb[neuron_id] + time_emb[time_bin] + value_emb[value]
        (+ session_emb[session of neuron_id] when config.num_sessions > 0)

The same factorisation as POYO. Neuron identity is learned rather than tied
to electrode geometry, which is what lets one model span sessions. With
`use_kernels` on CUDA, the three lookups run as one fused Triton kernel during
inference; the kernel has no backward, so with gradients enabled the PyTorch
lookups run instead (otherwise the tables would silently get no gradient).

`cortex.kernels`, a leaf package that imports nothing from the repo, is
imported lazily on that path only.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from cortex.models.config import CortexConfig


class SpikeTokenizer(nn.Module):
    """Embed spike events as (E, hidden_dim) tokens."""

    def __init__(self, config: CortexConfig) -> None:
        super().__init__()
        self.use_kernels = config.use_kernels
        self.neuron_emb = nn.Embedding(config.max_neurons, config.hidden_dim)
        self.time_emb = nn.Embedding(config.max_time_bins, config.hidden_dim)
        self.value_emb = nn.Embedding(config.spike_value_buckets, config.hidden_dim)
        for emb in (self.neuron_emb, self.time_emb, self.value_emb):
            nn.init.normal_(emb.weight, std=0.02)
        # Created only for multi-session models, so single-session models (and
        # their seeded initialisation) are unchanged.
        self.session_emb: nn.Embedding | None = None
        if config.num_sessions > 0:
            self.session_emb = nn.Embedding(config.num_sessions, config.hidden_dim)
            nn.init.normal_(self.session_emb.weight, std=0.02)
            # Session index of every neuron row; set from a UnitRegistry.
            self.register_buffer("unit_session", torch.zeros(config.max_neurons, dtype=torch.int64))

    def _sessions_of(self, neuron_ids: Tensor) -> Tensor:
        """(E,) neuron rows -> (E,) session index (multi-session models only)."""
        unit_session: Tensor = self.get_buffer("unit_session")
        return unit_session[neuron_ids]

    def unit_embedding(self, neuron_ids: Tensor) -> Tensor:
        """(E,) int64 -> (E, hidden_dim): neuron row plus its session vector, if any."""
        out: Tensor = self.neuron_emb(neuron_ids)
        if self.session_emb is not None:
            out = out + self.session_emb(self._sessions_of(neuron_ids))
        return out

    def forward(self, neuron_ids: Tensor, time_bins: Tensor, values: Tensor) -> Tensor:
        """(E,), (E,), (E,) int64 -> (E, hidden_dim)"""
        if not neuron_ids.shape == time_bins.shape == values.shape:
            raise ValueError(
                f"shape mismatch: neuron_ids={neuron_ids.shape}, "
                f"time_bins={time_bins.shape}, values={values.shape}"
            )
        if self.use_kernels and neuron_ids.is_cuda and not torch.is_grad_enabled():
            from cortex.kernels.tokenizer import fused_tokenizer

            fused: Tensor = fused_tokenizer(
                self.neuron_emb.weight,
                self.time_emb.weight,
                self.value_emb.weight,
                neuron_ids,
                time_bins,
                values,
            )
            if self.session_emb is not None:
                fused = fused + self.session_emb(self._sessions_of(neuron_ids))
            return fused
        out: Tensor = (
            self.unit_embedding(neuron_ids) + self.time_emb(time_bins) + self.value_emb(values)
        )
        return out
