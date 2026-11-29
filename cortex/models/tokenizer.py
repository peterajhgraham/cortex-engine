"""Spike tokenizer: each (neuron_id, time_bin, value) event becomes one token.

token = neuron_emb[neuron_id] + time_emb[time_bin] + value_emb[value]

The same factorisation as POYO. Neuron identity is learned rather than tied
to electrode geometry, which is what lets one model span sessions. With
`use_kernels` on CUDA, the three lookups run as one fused Triton kernel.
"""

from __future__ import annotations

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

    def forward(self, neuron_ids: Tensor, time_bins: Tensor, values: Tensor) -> Tensor:
        """(E,), (E,), (E,) int64 -> (E, hidden_dim)"""
        if not neuron_ids.shape == time_bins.shape == values.shape:
            raise ValueError(
                f"shape mismatch: neuron_ids={neuron_ids.shape}, "
                f"time_bins={time_bins.shape}, values={values.shape}"
            )
        if self.use_kernels and neuron_ids.is_cuda:
            from cortex.kernels.tokenizer import fused_tokenizer

            return fused_tokenizer(
                self.neuron_emb.weight,
                self.time_emb.weight,
                self.value_emb.weight,
                neuron_ids,
                time_bins,
                values,
            )
        out: Tensor = (
            self.neuron_emb(neuron_ids) + self.time_emb(time_bins) + self.value_emb(values)
        )
        return out
