"""End-to-end smoke test: model forward pass on synthetic events."""

from __future__ import annotations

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
