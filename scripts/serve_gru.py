"""The real server with a plain GRU behind it, to time it in the same live test as Cortex.

Only the network differs: the app, the queue, the batching, the event checks and the
re-binning are cortex.serve's. Used by `scripts/latency_test.py --gru` and
`scripts/verify_serving.py --gru`, with the checkpoints of
`scripts/tune_baseline.py gru export` (the small GRU) or `scripts/eval_beat_gru.py export`
(the one of Cortex's size). It is a benchmark, not a second product.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor, nn

from cortex.models.config import CortexConfig
from cortex.serve import app as server
from cortex.serve.worker import LoadedModel
from cortex.training.baselines import CausalGRU, GRUDecoder

# The sliding protocol the baseline was trained with (benchmarks/training/sliding_window.json).
WINDOW_MS, BIN_MS = 600, 50
PROTOCOL = {
    "protocol": "sliding_window",
    "window_ms": WINDOW_MS,
    "stride_ms": 50,
    "token_bin_ms": BIN_MS,
}
N_BINS = WINDOW_MS // BIN_MS


class EventGRU(nn.Module):
    """A plain GRU fed from spike events, with CortexModel's call signature."""

    def __init__(self, gru: GRUDecoder | CausalGRU, n_bins: int) -> None:
        super().__init__()
        self.gru = gru
        self.n_bins = n_bins

    def forward(
        self, neuron_ids: Tensor, time_bins: Tensor, values: Tensor, batch_indices: Tensor
    ) -> dict[str, Tensor]:
        """Events -> the (B, n_bins, n_neurons) counts the GRU was trained on -> (B, D)."""
        n_rows, n_neurons = int(batch_indices[-1]) + 1, self.gru.gru.input_size
        counts = torch.zeros(n_rows, self.n_bins, n_neurons, device=values.device)
        counts.index_put_((batch_indices, time_bins, neuron_ids), values.float(), accumulate=True)
        out = self.gru(counts)
        return {"behavior": out[:, -1] if out.ndim == 3 else out}


def load_gru(
    config: CortexConfig, checkpoint_path: str | None = None, device: torch.device | None = None
) -> LoadedModel:
    """cortex.serve.worker.load_model_with_protocol for a plain GRU's checkpoint.

    The returned config only carries the limits the worker checks events against. Its top
    value bucket is out of reach, because the GRU was trained on unclipped counts.
    """
    if checkpoint_path is None:
        raise ValueError("a GRU server needs a checkpoint")
    ckpt: dict[str, Any] = torch.load(checkpoint_path, map_location=device or "cpu")
    gru = (CausalGRU if "hidden" in ckpt["model"] else GRUDecoder)(**ckpt["model"])
    gru.load_state_dict(ckpt["state"])
    limits = config.model_copy(
        update={
            "max_neurons": ckpt["model"]["n_neurons"],
            "max_time_bins": N_BINS,
            "behavior_dim": gru.head.out_features,
            "spike_value_buckets": 2**31,
        }
    )
    model = EventGRU(gru, N_BINS).to(device or "cpu").eval()
    return LoadedModel(model, limits, dict(PROTOCOL))


server.load_model_with_protocol = load_gru  # what the app calls at startup
app = server.app
