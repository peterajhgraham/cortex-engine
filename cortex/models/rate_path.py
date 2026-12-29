"""Rate path: one time-ordered latent per token bin, a sum over the bin's spikes.

    latent[t] = time[t] + sum over events e in bin t of scale(value_e) * vector[neuron_e]

This is a linear map of the bin's spike-count vector, the input layer of the GRU
and Transformer baselines, computed from events: it never sees how many neurons
a session has, and a bin without spikes still has its latent. Cross-attention
cannot do this, because softmax weights sum to 1 however many spikes there are.
"""

from __future__ import annotations

import torch
from einops import rearrange
from torch import Tensor, nn

from cortex.models.config import CortexConfig


class RatePath(nn.Module):
    """(E,) spike events -> (B, max_time_bins, latent_dim) time-ordered latents."""

    def __init__(self, config: CortexConfig) -> None:
        super().__init__()
        self.n_bins = config.max_time_bins
        self.scale = config.rate_scale
        self.neuron_emb = nn.Embedding(config.max_neurons, config.latent_dim)
        # The spread of nn.Linear(137, d), the baselines' input layer on MC_Maze.
        nn.init.normal_(self.neuron_emb.weight, std=0.05)
        # Learned position at the scale of the Transformer baseline's (N(0, 1)); also the
        # bias of the sum, so it is what an empty bin contributes.
        self.time_emb = nn.Parameter(torch.randn(self.n_bins, config.latent_dim))

    def forward(
        self, neuron_ids: Tensor, time_bins: Tensor, values: Tensor, rows: Tensor, n_rows: int
    ) -> Tensor:
        """Sum the events of every (row, time bin); a value of 0 adds nothing.

        Args:
            neuron_ids, time_bins, values, rows: (E,) int64, in any order;
                time_bins < max_time_bins, rows < n_rows
        Returns:
            (n_rows, max_time_bins, latent_dim)
        """
        weight = values.to(self.neuron_emb.weight.dtype)
        if self.scale == "sqrt":
            weight = weight.sqrt()
        elif self.scale == "log":
            weight = weight.log1p()
        vectors = self.neuron_emb(neuron_ids) * weight[:, None]
        sums = vectors.new_zeros(n_rows * self.n_bins, vectors.shape[1]).index_add(
            0, rows * self.n_bins + time_bins, vectors
        )
        out: Tensor = rearrange(sums, "(b t) d -> b t d", t=self.n_bins) + self.time_emb
        return out
