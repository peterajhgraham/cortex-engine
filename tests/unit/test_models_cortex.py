"""End-to-end smoke test: model forward pass on synthetic events."""

from __future__ import annotations

from pathlib import Path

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


def test_config_rejects_unknown_fields() -> None:
    """A misspelled Hydra override must fail, not train the default architecture."""
    with pytest.raises(ValueError, match="per_dim_readouts"):
        CortexConfig(**{**CORTEX_XS.model_dump(), "per_dim_readouts": True})


def test_pack_events_rejects_unsorted_batch_indices() -> None:
    from cortex.models.cortex import pack_events

    with pytest.raises(ValueError, match="sorted"):
        pack_events(torch.zeros(4, 3), torch.tensor([0, 1, 0, 1]))


def test_read_checkpoint_refuses_missing_and_unfetched_files(tmp_path: Path) -> None:
    from cortex.models.cortex import read_checkpoint

    with pytest.raises(FileNotFoundError, match="not found"):
        read_checkpoint(tmp_path / "missing.pt")
    pointer = tmp_path / "pointer.pt"
    pointer.write_text("version https://git-lfs.github.com/spec/v1\noid sha256:0\nsize 1\n")
    with pytest.raises(FileNotFoundError, match="make checkpoints"):
        read_checkpoint(pointer)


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


def _tiny(per_dim: bool) -> CortexConfig:
    return CORTEX_XS.model_copy(
        update={"num_latents": 8, "num_layers": 1, "per_dim_readout": per_dim}
    )


def test_shared_readout_ties_behavior_dims_when_queries_match() -> None:
    """The legacy shared readout cannot tell behaviour dims apart until the
    queries' attention differs; the per-dim readout can from the first step.
    This tie is what caused the seed-dependent training plateau."""
    from cortex.models.cortex import BehaviorDecoder

    latents = torch.randn(3, 8, CORTEX_XS.latent_dim)
    for per_dim, tied in ((False, True), (True, False)):
        torch.manual_seed(0)
        head = BehaviorDecoder(_tiny(per_dim))
        with torch.no_grad():
            head.query[1] = head.query[0]
            out = head(latents)
        assert out.shape == (3, CORTEX_XS.behavior_dim)
        assert torch.allclose(out[:, 0], out[:, 1]) is tied


def test_per_dim_readout_off_by_default_for_old_checkpoints() -> None:
    """A pickled config from before the field existed rebuilds with the shared
    readout, so its (1, d) out_proj weight still loads strictly."""
    from types import SimpleNamespace

    from cortex.models.config import config_from_checkpoint
    from cortex.models.cortex import load_weights

    fields = _tiny(False).model_dump()
    del fields["per_dim_readout"]
    config = config_from_checkpoint(SimpleNamespace(**fields))
    assert config.per_dim_readout is False
    old = CortexModel(_tiny(False)).state_dict()
    assert old["behavior_head.out_proj.weight"].shape == (1, CORTEX_XS.latent_dim)
    load_weights(CortexModel(config), old)
    import pytest

    with pytest.raises(RuntimeError):
        load_weights(CortexModel(_tiny(True)), old)
