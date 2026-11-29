"""Cortex: spike tokenizer -> Perceiver encoder -> decoder heads."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from cortex.models.config import CortexConfig
from cortex.models.perceiver import PerceiverEncoder, attend
from cortex.models.tokenizer import SpikeTokenizer


class BehaviorDecoder(nn.Module):
    """One learned query per behavioral dimension attends to the latents and
    is projected to a scalar."""

    def __init__(self, config: CortexConfig) -> None:
        super().__init__()
        d = config.latent_dim
        self.heads = config.num_heads
        self.query = nn.Parameter(torch.randn(config.behavior_dim, d) * 0.02)
        self.norm = nn.LayerNorm(d)
        self.q_proj = nn.Linear(d, d, bias=False)
        self.kv_proj = nn.Linear(d, 2 * d, bias=False)
        self.out_proj = nn.Linear(d, 1, bias=False)

    def forward(self, latents: Tensor) -> Tensor:
        """(B, L, D) -> (B, behavior_dim)"""
        k, v = self.kv_proj(self.norm(latents)).chunk(2, dim=-1)
        q = self.q_proj(self.query).expand(latents.shape[0], -1, -1)
        out: Tensor = self.out_proj(attend(q, k, v, self.heads)).squeeze(-1)
        return out


class MaskedSpikeHead(nn.Module):
    """Placeholder self-supervised head: mean-pooled latents -> spike-value logits.

    Not yet a real masked-spike objective (see ROADMAP.md): no data path
    produces `masked_spike_targets`, so its loss never runs in training.
    """

    def __init__(self, config: CortexConfig) -> None:
        super().__init__()
        self.proj = nn.Linear(config.latent_dim, config.spike_value_buckets)

    def forward(self, latents: Tensor) -> Tensor:
        """(B, L, D) -> (B, spike_value_buckets)"""
        out: Tensor = self.proj(latents.mean(dim=1))
        return out


class CortexModel(nn.Module):
    """Perceiver-style neural decoder over variable-length spike events."""

    def __init__(self, config: CortexConfig) -> None:
        super().__init__()
        self.config = config
        self.tokenizer = SpikeTokenizer(config)
        self.encoder = PerceiverEncoder(config)
        self.behavior_head = BehaviorDecoder(config)
        self.masked_spike_head = MaskedSpikeHead(config) if config.use_masked_spike_head else None

    def forward(
        self,
        neuron_ids: Tensor,
        time_bins: Tensor,
        values: Tensor,
        batch_indices: Tensor,
        return_aux: bool = False,
    ) -> dict[str, Tensor]:
        """Decode a flat batch of spike events.

        Args:
            neuron_ids, time_bins, values: (E,) int64 event fields
            batch_indices: (E,) int64, which batch element each event belongs to
            return_aux: also return masked-spike logits (if the head exists)
        Returns:
            {"behavior": (B, behavior_dim)} plus "masked_spike_logits":
            (B, spike_value_buckets) when return_aux
        """
        tokens, mask = pack_events(self.tokenizer(neuron_ids, time_bins, values), batch_indices)
        latents = self.encoder(tokens, mask)
        out = {"behavior": self.behavior_head(latents)}
        if return_aux and self.masked_spike_head is not None:
            out["masked_spike_logits"] = self.masked_spike_head(latents)
        return out


def pack_events(flat: Tensor, batch_indices: Tensor) -> tuple[Tensor, Tensor]:
    """Scatter flat (E, D) tokens into a padded (B, E_max, D) batch.

    Vectorised: each event's slot is its rank within its batch element,
    computed with a stable sort and a cumulative count, so there is no Python
    loop and only the two .item() syncs needed to size the output.

    Returns:
        tokens (B, E_max, D) and mask (B, E_max), True at real events
    """
    if batch_indices.numel() == 0:
        return flat.new_zeros(1, 0, flat.shape[-1]), flat.new_zeros(1, 0, dtype=torch.bool)

    counts = torch.bincount(batch_indices)
    batch_size, max_events = counts.numel(), int(counts.max().item())

    order = torch.argsort(batch_indices, stable=True)
    rows = batch_indices[order]
    starts = torch.cumsum(counts, 0) - counts
    cols = torch.arange(rows.numel(), device=flat.device) - starts[rows]

    tokens = flat.new_zeros(batch_size, max_events, flat.shape[-1])
    mask = torch.zeros(batch_size, max_events, dtype=torch.bool, device=flat.device)
    tokens[rows, cols] = flat[order]
    mask[rows, cols] = True
    return tokens, mask
