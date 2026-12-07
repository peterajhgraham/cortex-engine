"""End-to-end smoke test: model forward pass on synthetic events."""

from __future__ import annotations

import pytest
import torch

from cortex.models import CortexConfig, CortexModel
from cortex.models.config import CORTEX_XS


def test_cortex_xs_forward_pass() -> None:
    """The smallest model should run forward on CPU with synthetic events."""
    config = CORTEX_XS
    model = CortexModel(config)
    model.eval()

    torch.manual_seed(0)
    E = 128
    batch_size = 4
    neuron_ids = torch.randint(0, config.max_neurons, (E,), dtype=torch.int64)
    time_bins = torch.randint(0, config.max_time_bins, (E,), dtype=torch.int64)
    values = torch.randint(0, config.spike_value_buckets, (E,), dtype=torch.int64)
    batch_indices = torch.randint(0, batch_size, (E,), dtype=torch.int64).sort().values

    with torch.no_grad():
        out = model(neuron_ids, time_bins, values, batch_indices)

    assert "behavior" in out
    behavior_batch = int(batch_indices.max().item()) + 1
    assert out["behavior"].shape == (behavior_batch, config.behavior_dim)
    assert torch.isfinite(out["behavior"]).all()


def test_config_rejects_heads_not_dividing_latent_dim() -> None:
    import pytest

    with pytest.raises(ValueError, match="divisible by num_heads"):
        CortexConfig(**{**CORTEX_XS.model_dump(), "num_heads": 3})


def test_tokenizer_shape_validation() -> None:
    """Tokenizer rejects mismatched index shapes."""
    import pytest

    from cortex.models import SpikeTokenizer

    tok = SpikeTokenizer(CORTEX_XS)
    n = torch.zeros(10, dtype=torch.int64)
    t = torch.zeros(11, dtype=torch.int64)
    v = torch.zeros(10, dtype=torch.int64)
    with pytest.raises(ValueError, match="shape mismatch"):
        tok(n, t, v)


def _events(config: CortexConfig, n: int = 64, batch: int = 3, seed: int = 0) -> tuple:
    g = torch.Generator().manual_seed(seed)
    return (
        torch.randint(0, config.max_neurons, (n,), generator=g),
        torch.randint(0, 12, (n,), generator=g),
        torch.randint(0, config.spike_value_buckets, (n,), generator=g),
        torch.randint(0, batch, (n,), generator=g).sort().values,
    )


def test_single_session_model_has_no_session_table() -> None:
    """num_sessions=0 (default) keeps the parameter set and seeded init of old models."""
    torch.manual_seed(0)
    a = CortexModel(CORTEX_XS)
    assert a.tokenizer.session_emb is None
    assert not any("session" in k for k in a.state_dict())


def test_session_vector_is_added_to_its_units() -> None:
    config = CORTEX_XS.model_copy(update={"max_neurons": 8, "num_sessions": 2})
    tok = CortexModel(config).tokenizer
    tok.unit_session.copy_(torch.tensor([0, 0, 0, 1, 1, 1, 1, 1]))
    ids = torch.tensor([1, 5])
    assert tok.session_emb is not None
    expected = tok.neuron_emb(ids) + tok.session_emb(torch.tensor([0, 1]))
    torch.testing.assert_close(tok.unit_embedding(ids), expected)


def test_fold_session_embeddings_gives_identical_outputs() -> None:
    from cortex.models.cortex import fold_session_embeddings

    config = CORTEX_XS.model_copy(update={"max_neurons": 16, "num_sessions": 3})
    model = CortexModel(config).eval()
    model.tokenizer.unit_session.copy_(torch.arange(16) % 3)
    with torch.no_grad():
        model.tokenizer.session_emb.weight.normal_()  # type: ignore[union-attr]
    folded = fold_session_embeddings(model).eval()
    assert folded.config.num_sessions == 0 and folded.tokenizer.session_emb is None
    events = _events(config)
    with torch.no_grad():
        torch.testing.assert_close(folded(*events)["behavior"], model(*events)["behavior"])


def test_grow_embeddings_keeps_old_rows_and_outputs() -> None:
    from cortex.models.cortex import grow_embeddings

    config = CORTEX_XS.model_copy(update={"max_neurons": 10, "num_sessions": 2})
    model = CortexModel(config).eval()
    model.tokenizer.unit_session.copy_(torch.tensor([0] * 4 + [1] * 6))
    grown = grow_embeddings(model, max_neurons=14, num_sessions=3).eval()
    tok = grown.tokenizer
    assert tok.session_emb is not None and model.tokenizer.session_emb is not None
    torch.testing.assert_close(tok.neuron_emb.weight[:10], model.tokenizer.neuron_emb.weight)
    torch.testing.assert_close(
        tok.session_emb.weight[2], model.tokenizer.session_emb.weight.mean(0)
    )
    events = _events(config)  # ids < 10: only old units
    with torch.no_grad():
        torch.testing.assert_close(grown(*events)["behavior"], model(*events)["behavior"])
    with pytest.raises(ValueError):
        grow_embeddings(model, max_neurons=8, num_sessions=3)
