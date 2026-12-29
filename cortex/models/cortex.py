"""Cortex: spike input -> encoder -> decoder heads.

The trained model the README scores (`make train-cortex`) sums spikes per time bin
(rate_path) and reads the bins with recurrent blocks. The XS / S / M presets are the
first version: a spike tokenizer and a Perceiver encoder.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, NamedTuple, cast

import torch
from torch import Tensor, nn

from cortex.models.config import CORTEX_S, CortexConfig, config_from_checkpoint
from cortex.models.perceiver import PerceiverEncoder, attend
from cortex.models.rate_path import RatePath
from cortex.models.tokenizer import SpikeTokenizer


class PerDimReadout(nn.Module):
    """Project each behaviour query's output with its own weight vector.

    weight: (behavior_dim, d), initialised like nn.Linear(d, 1).
    """

    def __init__(self, behavior_dim: int, d: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(behavior_dim, d))
        bound = d**-0.5
        nn.init.uniform_(self.weight, -bound, bound)

    def forward(self, x: Tensor) -> Tensor:
        """(B, behavior_dim, d) -> (B, behavior_dim, 1)"""
        return torch.einsum("bnd,nd->bn", x, self.weight).unsqueeze(-1)


class BehaviorDecoder(nn.Module):
    """One learned query per behavioral dimension attends to the latents and
    is projected to a scalar.

    With config.per_dim_readout each dimension has its own projection;
    otherwise one projection is shared (the layout of older checkpoints).
    """

    def __init__(self, config: CortexConfig) -> None:
        super().__init__()
        d = config.latent_dim
        self.heads = config.num_heads
        self.query = nn.Parameter(torch.randn(config.behavior_dim, d) * 0.02)
        self.norm = nn.LayerNorm(d)
        self.q_proj = nn.Linear(d, d, bias=False)
        self.kv_proj = nn.Linear(d, 2 * d, bias=False)
        self.out_proj: nn.Module = (
            PerDimReadout(config.behavior_dim, d)
            if config.per_dim_readout
            else nn.Linear(d, 1, bias=False)
        )

    def forward(self, latents: Tensor) -> Tensor:
        """(B, L, D) -> (B, behavior_dim)"""
        k, v = self.kv_proj(self.norm(latents)).chunk(2, dim=-1)
        q = self.q_proj(self.query).expand(latents.shape[0], -1, -1)
        out: Tensor = self.out_proj(attend(q, k, v, self.heads)).squeeze(-1)
        return out


class LastStepReadout(nn.Module):
    """One linear readout of the time-ordered latents, taken at the last bin."""

    def __init__(self, config: CortexConfig) -> None:
        super().__init__()
        self.proj = nn.Linear(config.latent_dim, config.behavior_dim)

    def steps(self, latents: Tensor) -> Tensor:
        """(B, T, D) -> (B, T, behavior_dim): the readout at every bin"""
        out: Tensor = self.proj(latents)
        return out

    def forward(self, latents: Tensor) -> Tensor:
        """(B, T, D) -> (B, behavior_dim)"""
        return self.steps(latents[:, -1])


class MaskedSpikeHead(nn.Module):
    """Self-supervised head: predict the spike-count bucket at query positions.

    A query is a (neuron, time bin) pair embedded with the tokenizer's neuron
    and time tables (but not the value, which is what it predicts). Queries
    attend into the latents of their own window, so the encoder has to
    represent where and when spikes happen; a residual keeps the query's own
    identity in the output. Used for pretraining and as an
    optional auxiliary loss; inference never builds it.
    """

    def __init__(self, config: CortexConfig) -> None:
        super().__init__()
        d = config.latent_dim
        self.heads = config.num_heads
        self.q_proj = nn.Linear(config.hidden_dim, d, bias=False)
        self.norm = nn.LayerNorm(d)
        self.kv_proj = nn.Linear(d, 2 * d, bias=False)
        self.out_norm = nn.LayerNorm(d)
        self.out = nn.Linear(d, config.spike_value_buckets)

    def forward(self, latents: Tensor, query_tokens: Tensor, query_batch: Tensor) -> Tensor:
        """(B, L, D), (Q, hidden_dim), (Q,) sorted batch index -> (Q, spike_value_buckets)"""
        q, mask = pack_events(self.q_proj(query_tokens), query_batch)
        k, v = self.kv_proj(self.norm(latents[: len(q)])).chunk(2, dim=-1)
        # Query residual (as in the Perceiver IO decoder): without it the output
        # is a convex mix of latent values and cannot depend on the query's
        # neuron directly, so the head collapses to the bucket marginal.
        h = q + attend(q, k, v, self.heads)
        out: Tensor = self.out(self.out_norm(h[mask]))
        return out


class CortexModel(nn.Module):
    """Neural decoder over variable-length spike events; the config picks the encoder."""

    def __init__(self, config: CortexConfig) -> None:
        super().__init__()
        self.config = config
        if config.rate_path != "only":
            self.tokenizer = SpikeTokenizer(config)
        self.rates = None if config.rate_path == "off" else RatePath(config)
        self.encoder = PerceiverEncoder(config)
        self.behavior_head: BehaviorDecoder | LastStepReadout = (
            LastStepReadout(config) if config.last_step_readout else BehaviorDecoder(config)
        )
        self.masked_spike_head = MaskedSpikeHead(config) if config.use_masked_spike_head else None

    def forward(
        self,
        neuron_ids: Tensor,
        time_bins: Tensor,
        values: Tensor,
        batch_indices: Tensor,
        queries: tuple[Tensor, Tensor, Tensor] | None = None,
        steps: bool = False,
    ) -> dict[str, Tensor]:
        """Decode a flat batch of spike events.

        Args:
            neuron_ids, time_bins, values: (E,) int64 event fields
            batch_indices: (E,) int64, which batch element each event belongs to;
                sorted, with at least one event per element (see pack_events)
            queries: optional (neuron_ids, time_bins, batch_indices), each (Q,),
                batch-sorted, for the masked-spike head
            steps: also decode at every time bin (needs config.last_step_readout and causal)
        Returns:
            {"behavior": (B, behavior_dim)}, plus "spike_logits":
            (Q, spike_value_buckets) when queries are given and the head exists,
            and "behavior_steps": (B, max_time_bins, behavior_dim) with `steps`
        """
        latents = self._encode(neuron_ids, time_bins, values, batch_indices)
        out = {"behavior": self.behavior_head(latents)}
        if steps:
            if not isinstance(self.behavior_head, LastStepReadout):
                raise ValueError("per-step outputs need config.last_step_readout")
            if not self.config.causal:
                raise ValueError("per-step outputs need config.causal, or a step sees later spikes")
            out["behavior_steps"] = self.behavior_head.steps(latents)
        if queries is not None and self.masked_spike_head is not None:
            qn, qt, qb = queries
            q_tokens = self.tokenizer.unit_embedding(qn) + self.tokenizer.time_emb(qt)
            out["spike_logits"] = self.masked_spike_head(latents, q_tokens, qb)
        return out

    def _encode(
        self, neuron_ids: Tensor, time_bins: Tensor, values: Tensor, batch_indices: Tensor
    ) -> Tensor:
        """Flat events -> latents (see forward)."""
        if self.rates is None:
            return self._latents(
                *pack_events(self.tokenizer(neuron_ids, time_bins, values), batch_indices)
            )
        n_rows = int(batch_indices[-1]) + 1
        rates = self.rates(neuron_ids, time_bins, values, batch_indices, n_rows)
        if self.config.rate_path == "only":
            return self._latents(None, None, rates)
        tokens, mask = pack_events(self.tokenizer(neuron_ids, time_bins, values), batch_indices)
        token_bins = mask.new_zeros(mask.shape, dtype=time_bins.dtype)
        token_bins[mask] = time_bins
        return self._latents(tokens, mask, rates, token_bins)

    def _latents(self, *args: Tensor | None) -> Tensor:
        out: Tensor = self.encoder(*args)
        return out

    def forward_padded(
        self, neuron_ids: Tensor, time_bins: Tensor, values: Tensor, mask: Tensor
    ) -> Tensor:
        """Behaviour from events already padded to (B, E), the static-shape forward.

        No pack_events, so no host sync and no data-dependent shape: what
        torch.compile with CUDA graphs needs. Only cross-attention and the rate
        path's sums mix events, and both ignore slots where `mask` is False, so
        padded slots (any valid indices) cannot change a row's output. Rows are independent,
        and every row needs at least one True (an all-False row gives NaN).

        Args:
            neuron_ids, time_bins, values: (B, E) int64
            mask: (B, E) bool, True at real events
        Returns:
            (B, behavior_dim)
        """
        b, e = mask.shape
        flat = neuron_ids.reshape(-1), time_bins.reshape(-1), values.reshape(-1)
        rates = None
        if self.rates is not None:
            rows = torch.arange(b, device=mask.device).repeat_interleave(e, output_size=b * e)
            rates = self.rates(flat[0], flat[1], flat[2] * mask.reshape(-1), rows, b)
        tokens = None
        if self.config.rate_path != "only":
            tokens = self.tokenizer(*flat).view(b, e, -1)
        out: Tensor = self.behavior_head(self._latents(tokens, mask, rates, time_bins))
        return out


def unwrap_state_dict(payload: Any) -> dict[str, Tensor]:
    """The model state dict inside any checkpoint this repo writes.

    Accepts {"model_state_dict": ...} (train_benchmark), {"model": ...}
    (training.checkpoint) or a bare state dict, and strips the "_orig_mod."
    prefix torch.compile adds to parameter names.
    """
    state = payload.get("model_state_dict") or payload.get("model") or payload
    return {k.removeprefix("_orig_mod."): v for k, v in state.items()}


def load_weights(model: CortexModel, state: dict[str, Tensor]) -> None:
    """Load a checkpoint strictly, except for the training-only masked-spike head.

    Head weights are dropped when the model has no head or their shapes differ
    (pre-2026-11 checkpoints carry an untrained stub head), and a missing head is
    left at its initialisation (e.g. fine-tuning a pretrained encoder).
    """
    prefix = "masked_spike_head."
    own = model.state_dict()
    kept = {
        k: v
        for k, v in state.items()
        if not k.startswith(prefix) or (k in own and own[k].shape == v.shape)
    }
    missing, unexpected = model.load_state_dict(kept, strict=False)
    if unexpected or any(not k.startswith(prefix) for k in missing):
        raise RuntimeError(f"checkpoint mismatch: missing={missing} unexpected={unexpected}")


def pack_events(flat: Tensor, batch_indices: Tensor) -> tuple[Tensor, Tensor]:
    """Scatter flat (E, D) tokens into a padded (B, E_max, D) batch.

    batch_indices must be sorted (collate_events, drop_events and mask_spikes
    keep them sorted), so an event's slot is its index minus the index of its
    element's first event: no sort, no copy of `flat`, and one host sync to
    size the output and check the order. B is max(batch_indices) + 1, so every
    element needs at least one event: a trailing empty element would shrink
    the batch, and an empty one in the middle gets an all-False mask row, for
    which attention returns NaN. Real windows always hold events, and serving
    skips empty ones.

    Returns:
        tokens (B, E_max, D) and mask (B, E_max), True at real events
    Raises:
        ValueError: batch_indices is not sorted
    """
    if batch_indices.numel() == 0:
        return flat.new_zeros(1, 0, flat.shape[-1]), flat.new_zeros(1, 0, dtype=torch.bool)

    counts = torch.bincount(batch_indices)
    max_events, n_unsorted = torch.stack([counts.max(), (batch_indices.diff() < 0).sum()]).tolist()
    if n_unsorted:
        raise ValueError("batch_indices must be sorted")
    starts = torch.cumsum(counts, 0) - counts
    cols = torch.arange(batch_indices.numel(), device=flat.device) - starts[batch_indices]

    tokens = flat.new_zeros(counts.numel(), max_events, flat.shape[-1])
    mask = torch.zeros(counts.numel(), max_events, dtype=torch.bool, device=flat.device)
    tokens[batch_indices, cols] = flat
    mask[batch_indices, cols] = True
    return tokens, mask


_LFS_POINTER = b"version https://git-lfs"


def is_lfs_pointer(path: str | Path) -> bool:
    """Whether `path` is a git-lfs pointer file, which a clone holds until `make checkpoints`."""
    with Path(path).open("rb") as f:
        return f.read(len(_LFS_POINTER)) == _LFS_POINTER


def read_checkpoint(path: str | Path, map_location: torch.device | str = "cpu") -> dict[str, Any]:
    """torch.load a checkpoint, failing clearly when the file is missing or not fetched.

    `path` is a .pt file or a single-process training checkpoint directory
    (cortex.training.checkpoint). The payload is any layout unwrap_state_dict
    accepts, optionally with "config" (a CortexConfig) and "protocol" entries.

    Raises:
        FileNotFoundError: the file is missing or is an unfetched git-lfs pointer.
        ValueError: `path` is a sharded (multi-GPU) checkpoint directory, which
            only cortex.training.checkpoint.load_checkpoint can read.
    """
    file = Path(path)
    if file.is_dir():
        if not (file / "checkpoint.pt").exists() and (file / "shards").exists():
            raise ValueError(
                f"{path} is a sharded (multi-GPU) checkpoint; load it under torch.distributed "
                "with cortex.training.checkpoint.load_checkpoint"
            )
        file = file / "checkpoint.pt"
    if not file.is_file():
        raise FileNotFoundError(f"checkpoint not found: {path}")
    if is_lfs_pointer(file):
        raise FileNotFoundError(f"{path} is a git-lfs pointer, not weights; run `make checkpoints`")
    return cast(dict[str, Any], torch.load(file, map_location=map_location, weights_only=False))


class LoadedCheckpoint(NamedTuple):
    """A model in eval mode with its weights, the config it was built from, and its protocol."""

    model: CortexModel
    config: CortexConfig
    protocol: dict[str, Any]


def load_checkpoint_model(
    path: str | Path, device: torch.device | str = "cpu", default: CortexConfig = CORTEX_S
) -> LoadedCheckpoint:
    """Build the model a checkpoint describes and load its weights (see read_checkpoint).

    The architecture is the CortexConfig stored with the weights (`default` for
    checkpoints without one), minus the training-only masked-spike head. The
    protocol is the training-data description saved next to the weights
    (window, token_bin_ms, ...), empty if there is none.
    """
    payload = read_checkpoint(path, map_location=device)
    config = config_from_checkpoint(payload.get("config"), default)
    model = CortexModel(config).to(device).eval()
    load_weights(model, unwrap_state_dict(payload))
    return LoadedCheckpoint(model, config, dict(payload.get("protocol") or {}))


def grow_embeddings(model: CortexModel, max_neurons: int, num_sessions: int) -> CortexModel:
    """A copy with room for more neuron rows and sessions (e.g. a new fine-tuning session).

    Existing rows and session vectors are copied unchanged. New neuron rows keep
    the fresh model's random initialisation; each new session vector starts at
    the mean of the existing ones (doc §2), so a new session begins at a shared,
    learned offset rather than from noise.
    """
    old = model.config
    if max_neurons < old.max_neurons or num_sessions < max(old.num_sessions, 1):
        raise ValueError("grow_embeddings can only add rows and sessions")
    grown = CortexModel(
        old.model_copy(update={"max_neurons": max_neurons, "num_sessions": num_sessions})
    )
    new_state = grown.state_dict()
    with torch.no_grad():
        for k, v in model.state_dict().items():
            if k in ("tokenizer.neuron_emb.weight", "rates.neuron_emb.weight"):
                new_state[k][: v.shape[0]] = v
            elif k == "tokenizer.session_emb.weight":
                new_state[k][: v.shape[0]] = v
                new_state[k][v.shape[0] :] = v.mean(0)
            elif k == "tokenizer.unit_session":
                new_state[k][: v.shape[0]] = v
            else:
                new_state[k] = v
    grown.load_state_dict(new_state)
    return grown
