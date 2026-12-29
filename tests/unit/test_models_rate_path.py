"""Tests for the rate path: time-ordered latents that sum each bin's spikes."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch
from torch import Tensor

from cortex.models import CortexConfig, CortexModel
from cortex.models.config import CORTEX_XS, config_from_checkpoint
from cortex.models.cortex import grow_embeddings, pack_events
from cortex.models.rate_path import RatePath
from cortex.serve.worker import InferenceWorker, load_model_with_protocol

T, N, B = 6, 11, 3
MODES = ["only", "tokens", "latents"]


def _config(**changes: Any) -> CortexConfig:
    small = {
        "hidden_dim": 16,
        "latent_dim": 16,
        "max_neurons": N,
        "max_time_bins": T,
        "num_latents": 4,
        "num_layers": 2,
        "cross_attn_heads": 2,
        "num_heads": 2,
        "per_dim_readout": True,
    }
    return CortexConfig(**{**CORTEX_XS.model_dump(), **small, "rate_path": "only", **changes})


def _model(**changes: Any) -> CortexModel:
    torch.manual_seed(0)
    return CortexModel(_config(**changes)).eval()


def _counts(seed: int = 0) -> Tensor:
    """(B, T, N) counts with different event totals per row and one silent bin."""
    g = torch.Generator().manual_seed(seed)
    counts = torch.poisson(torch.full((B, T, N), 0.6), generator=g).long().clamp(max=7)
    counts[1, 2] = 0
    counts[2, :, 4:] = 0
    return counts


def _events(counts: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """(neuron_ids, time_bins, values, batch_indices), batch-sorted."""
    b, t, n = counts.nonzero(as_tuple=True)
    return n, t, counts[b, t, n], b


@pytest.mark.parametrize("scale", ["linear", "sqrt", "log"])
def test_rate_latents_are_the_linear_map_of_the_count_vectors(scale: str) -> None:
    path = RatePath(_config(rate_scale=scale))
    counts = _counts()
    x = counts.float()
    x = {"linear": x, "sqrt": x.sqrt(), "log": x.log1p()}[scale]
    n, t, v, b = _events(counts)
    torch.testing.assert_close(
        path(n, t, v, b, B), x @ path.neuron_emb.weight + path.time_emb, rtol=1e-5, atol=1e-6
    )


@pytest.mark.parametrize("mode", MODES)
def test_event_order_within_a_window_does_not_matter(mode: str) -> None:
    model = _model(rate_path=mode)
    n, t, v, b = _events(_counts())
    order = torch.randperm(len(n), generator=torch.Generator().manual_seed(1))
    order = order[torch.argsort(b[order], stable=True)]
    shuffled = model(n[order], t[order], v[order], b[order])["behavior"]
    torch.testing.assert_close(shuffled, model(n, t, v, b)["behavior"], rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("mode", MODES)
def test_room_for_more_neurons_does_not_change_the_output(mode: str) -> None:
    model = _model(rate_path=mode)
    if mode == "only":  # no tokenizer, so no session table to grow
        grown = CortexModel(model.config.model_copy(update={"max_neurons": 2 * N})).eval()
        state = model.state_dict()
        new = grown.state_dict()["rates.neuron_emb.weight"].clone()
        new[:N] = state["rates.neuron_emb.weight"]
        grown.load_state_dict({**state, "rates.neuron_emb.weight": new})
    else:
        model = _model(rate_path=mode, num_sessions=1)
        grown = grow_embeddings(model, 2 * N, 2).eval()
    events = _events(_counts())
    torch.testing.assert_close(grown(*events)["behavior"], model(*events)["behavior"])


@pytest.mark.parametrize("mode", MODES)
def test_padded_forward_equals_the_packed_one(mode: str) -> None:
    model = _model(rate_path=mode)
    n, t, v, b = _events(_counts())
    width = int(torch.bincount(b).max()) + 5
    padded = torch.randint(1, T, (3, B, width))  # junk in the padded slots
    mask = torch.zeros(B, width, dtype=torch.bool)
    for row in range(B):
        k = int((b == row).sum())
        padded[:, row, :k] = torch.stack((n, t, v))[:, b == row]
        mask[row, :k] = True
    torch.testing.assert_close(
        model.forward_padded(*padded, mask), model(n, t, v, b)["behavior"], rtol=1e-4, atol=1e-5
    )


@pytest.mark.parametrize("mode", ["only", "tokens"])
@pytest.mark.parametrize("recurrent", [0, 1, 2])
def test_causal_steps_never_see_a_later_bin(mode: str, recurrent: int) -> None:
    model = _model(rate_path=mode, causal=True, last_step_readout=True, recurrent_layers=recurrent)
    counts = _counts()
    later = counts.clone()
    later[:, 4:] = 5
    a, b = (model(*_events(c), steps=True) for c in (counts, later))
    torch.testing.assert_close(a["behavior_steps"][:, :4], b["behavior_steps"][:, :4])
    assert (a["behavior_steps"][:, 4:] - b["behavior_steps"][:, 4:]).abs().min() > 0
    torch.testing.assert_close(a["behavior_steps"][:, -1], a["behavior"])


def test_time_order_options_need_time_ordered_latents() -> None:
    for option in ({"causal": True}, {"recurrent_layers": 1}, {"last_step_readout": True}):
        for mode in ("off", "latents"):
            with pytest.raises(ValueError, match="rate_path"):
                _config(rate_path=mode, **option)


NEW_FIELDS = ("rate_path", "rate_scale", "causal", "recurrent_layers", "last_step_readout")


def test_a_checkpoint_from_before_the_rate_path_loads_and_decodes_as_before(tmp_path: Path) -> None:
    model = _model(rate_path="off")
    stored = model.config.model_copy()
    for field in NEW_FIELDS:
        del stored.__dict__[field]  # as pickled by the version without it
    assert config_from_checkpoint(stored, default=CORTEX_XS) == model.config
    path = tmp_path / "old.pt"
    torch.save({"config": stored, "model_state_dict": model.state_dict()}, path)
    loaded = load_model_with_protocol(CORTEX_XS, str(path), torch.device("cpu")).model
    n, t, v, b = _events(_counts())
    # The model as it was: learned latents read the tokens, blocks mix them, queries decode them.
    tokens, mask = pack_events(model.tokenizer(n, t, v), b)
    x = model.encoder.cross_attn(model.encoder.latents.expand(B, -1, -1), tokens, mask)
    for block in model.encoder.self_attn_blocks:
        x = block(x)
    want = model.behavior_head(model.encoder.final_norm(x))
    torch.testing.assert_close(loaded(n, t, v, b)["behavior"], want, rtol=0, atol=0)


def test_a_recurrent_checkpoint_is_served_as_it_decodes_offline(tmp_path: Path) -> None:
    model = _model(causal=True, last_step_readout=True, recurrent_layers=2)
    path = tmp_path / "rate.pt"
    torch.save({"config": model.config, "model_state_dict": model.state_dict()}, path)
    served, config, _ = load_model_with_protocol(CORTEX_XS, str(path), torch.device("cpu"))
    counts, factor = _counts(), 10
    worker = InferenceWorker(served, config, torch.device("cpu"), time_rebin=factor)
    worker.warmup(1)
    payloads = []
    for row in range(B):
        # Spikes of a bin spread over its native bins, sent out of time order.
        events = [
            {"neuron_id": int(n), "time_bin": int(t) * factor + i, "value": 1}
            for t, n in counts[row].nonzero()
            for i in range(int(counts[row, t, n]))
        ]
        payloads.append({"request_id": str(row), "events": events[::-1]})
    got = torch.tensor([r["behavior"] for r in worker.infer(payloads)])
    worker.shutdown()
    torch.testing.assert_close(got, model(*_events(counts))["behavior"], rtol=1e-4, atol=1e-5)
