"""Correctness tests for INT8 quantization.

Structure:

  Group 1 — ActivationStats:
      Verify percentile computation and update semantics.

  Group 2 — QuantizedLinear:
      Verify weight quantization/dequantization round-trip error bounds.
      Verify output shape, dtype, and bias handling.
      Verify that QuantizedLinear reproduces nn.Linear within quantization error.

  Group 3 — derive_scales / attach hooks:
      Verify that hooks record the correct number of batches.
      Verify that scales are non-zero and finite.
      Verify per-channel weight scale has the correct shape.

  Group 4 — convert_model:
      Verify that nn.Linear layers are replaced with QuantizedLinear.
      Verify that LayerNorm, embeddings, etc. are NOT replaced.
      Verify that the converted model produces finite output.

  Group 5 — model_weight_bytes:
      Verify that INT8 model uses less memory than float32.
      Verify the reduction is approximately 4x for linear layers.

  Group 6 — int8 GEMM:
      Verify the torch._int_mm path matches fake-quant W8A8, including the
      zero-padded shapes CUDA needs, and that it keeps weights and bytes.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from cortex.quantization.calibrate import (
    ActivationStats,
    LayerScales,
    QuantizedLinear,
    attach_calibration_hooks,
    convert_model,
    count_quantized_linears,
    derive_scales,
    model_weight_bytes,
    remove_calibration_hooks,
)

# ── Group 1: ActivationStats ──────────────────────────────────────────────────


class TestActivationStats:
    def test_empty_percentile(self):
        stats = ActivationStats()
        assert stats.percentile_99 == 1.0

    def test_single_update(self):
        stats = ActivationStats()
        x = torch.tensor([1.0, -2.0, 3.0])
        stats.update(x)
        assert stats.n_batches == 1
        # 99th percentile of 1 element is that element
        assert stats.percentile_99 == pytest.approx(3.0, abs=1e-5)

    def test_many_updates_percentile(self):
        stats = ActivationStats()
        # 99 batches with abs_max=1.0, 1 batch with abs_max=100.0
        for _ in range(99):
            stats.update(torch.ones(10))
        stats.update(torch.full((10,), 100.0))
        assert stats.n_batches == 100
        # nearest rank 99 of 100: the outlier batch is excluded
        assert stats.percentile_99 == 1.0

    def test_few_batches_percentile_is_the_max(self):
        stats = ActivationStats()
        for v in range(1, 9):  # 8 batches, as 256 calibration trials at batch 32 give
            stats.update(torch.tensor([float(v)]))
        assert stats.percentile_99 == 8.0

    def test_abs_max_taken(self):
        stats = ActivationStats()
        x = torch.tensor([-5.0, 1.0, 2.0])
        stats.update(x)
        assert stats.percentile_99 == pytest.approx(5.0, abs=1e-5)


# ── Group 2: QuantizedLinear ──────────────────────────────────────────────────


class TestQuantizedLinear:
    def _make_layer(self, in_f: int = 32, out_f: int = 16, bias: bool = False):
        linear = nn.Linear(in_f, out_f, bias=bias)
        nn.init.normal_(linear.weight, std=0.5)
        scales = LayerScales(
            weight_scale=linear.weight.detach().float().abs().amax(dim=1).clamp(min=1e-8) / 127.0,
            act_scale=0.01,
        )
        return QuantizedLinear.from_linear(linear, scales), linear, scales

    def test_output_shape(self):
        ql, _, _ = self._make_layer(32, 16)
        x = torch.randn(8, 32)
        out = ql(x)
        assert out.shape == (8, 16)

    def test_output_dtype_preserved(self):
        for dtype in (torch.float32, torch.float16):
            ql, _, _ = self._make_layer(16, 8)
            x = torch.randn(4, 16, dtype=dtype)
            out = ql(x)
            assert out.dtype == dtype

    def test_matches_float_within_quantization_error(self):
        """Weight-only INT8 output stays close to the float layer's."""
        torch.manual_seed(0)
        in_f, out_f = 64, 32
        linear = nn.Linear(in_f, out_f, bias=False)
        nn.init.normal_(linear.weight, std=1.0)
        scales = LayerScales(
            weight_scale=linear.weight.detach().float().abs().amax(dim=1).clamp(min=1e-8) / 127.0,
            act_scale=0.01,
        )
        ql = QuantizedLinear.from_linear(linear, scales)

        x = torch.randn(16, in_f)
        ref = linear(x)
        out = ql(x)

        # Max error is bounded by 0.5 x scale x |x|_max per output neuron
        # In practice much tighter; we just verify it's in a reasonable range
        max_err = (out - ref).abs().max().item()
        assert max_err < 1.0, f"Max quant error {max_err:.4f} seems too large"


# ── Group 3: attach_calibration_hooks / derive_scales ────────────────────────


class TestCalibration:
    def _small_model(self) -> nn.Module:
        return nn.Sequential(
            nn.Linear(16, 32),
            nn.ReLU(),
            nn.Linear(32, 8),
        )

    def test_hooks_attached_to_all_linears(self):
        model = self._small_model()
        hooks = attach_calibration_hooks(model)
        n_linear = sum(1 for m in model.modules() if isinstance(m, nn.Linear))
        assert len(hooks) == n_linear

    def test_hooks_record_batches(self):
        model = self._small_model()
        hooks = attach_calibration_hooks(model)

        with torch.no_grad():
            for _ in range(5):
                model(torch.randn(4, 16))

        remove_calibration_hooks(hooks)
        # Each layer sees each batch
        for hook in hooks.values():
            assert hook.stats.n_batches == 5

    def test_remove_hooks_stops_recording(self):
        model = self._small_model()
        hooks = attach_calibration_hooks(model)

        with torch.no_grad():
            model(torch.randn(4, 16))

        remove_calibration_hooks(hooks)

        with torch.no_grad():
            model(torch.randn(4, 16))  # should NOT be recorded

        for hook in hooks.values():
            assert hook.stats.n_batches == 1  # only the first batch

    def test_derive_scales_all_finite(self):
        model = self._small_model()
        hooks = attach_calibration_hooks(model)

        with torch.no_grad():
            for _ in range(3):
                model(torch.randn(4, 16))

        remove_calibration_hooks(hooks)
        scales = derive_scales(model, hooks)

        for name, s in scales.items():
            assert torch.isfinite(s.weight_scale).all(), f"weight_scale not finite for {name}"
            assert s.act_scale > 0, f"act_scale non-positive for {name}"

    def test_derive_scales_weight_scale_shape(self):
        model = self._small_model()
        hooks = attach_calibration_hooks(model)

        with torch.no_grad():
            model(torch.randn(4, 16))

        remove_calibration_hooks(hooks)
        scales = derive_scales(model, hooks)

        for name, module in model.named_modules():
            if isinstance(module, nn.Linear) and name in scales:
                assert scales[name].weight_scale.shape == (
                    module.out_features,
                ), f"weight_scale shape mismatch for {name}"

    def test_no_scales_without_forward(self):
        """If calibration never ran, derive_scales should return empty dict."""
        model = self._small_model()
        hooks = attach_calibration_hooks(model)
        remove_calibration_hooks(hooks)
        scales = derive_scales(model, hooks)
        assert len(scales) == 0


# ── Group 4: convert_model ────────────────────────────────────────────────────


class TestConvertModel:
    def _calibrated_small_model(self) -> tuple[nn.Module, dict]:
        model = nn.Sequential(
            nn.Linear(16, 32),
            nn.LayerNorm(32),
            nn.ReLU(),
            nn.Linear(32, 8),
        )
        hooks = attach_calibration_hooks(model)
        with torch.no_grad():
            for _ in range(3):
                model(torch.randn(4, 16))
        remove_calibration_hooks(hooks)
        scales = derive_scales(model, hooks)
        return model, scales

    def test_linears_replaced(self):
        model, scales = self._calibrated_small_model()
        n_linear_before = sum(1 for m in model.modules() if isinstance(m, nn.Linear))
        convert_model(model, scales, inplace=True)
        n_linear_after = sum(1 for m in model.modules() if isinstance(m, nn.Linear))
        n_quant = sum(1 for m in model.modules() if isinstance(m, QuantizedLinear))
        assert n_linear_after == 0
        assert n_quant == n_linear_before

    def test_layer_norm_preserved(self):
        model, scales = self._calibrated_small_model()
        convert_model(model, scales, inplace=True)
        n_ln = sum(1 for m in model.modules() if isinstance(m, nn.LayerNorm))
        assert n_ln == 1

    def test_converted_model_produces_finite_output(self):
        model, scales = self._calibrated_small_model()
        convert_model(model, scales, inplace=True)
        model.eval()
        with torch.no_grad():
            out = model(torch.randn(8, 16))
        assert torch.isfinite(out).all()

    def test_not_inplace_leaves_original_unchanged(self):
        model, scales = self._calibrated_small_model()
        model_q = convert_model(model, scales, inplace=False)
        # Original still has plain nn.Linear
        assert any(isinstance(m, nn.Linear) for m in model.modules())
        # Copy has QuantizedLinear
        assert any(isinstance(m, QuantizedLinear) for m in model_q.modules())

    def test_count_quantized_linears(self):
        model, scales = self._calibrated_small_model()
        convert_model(model, scales, inplace=True)
        n_quant, n_total = count_quantized_linears(model)
        assert n_quant == n_total  # all linear layers were quantized
        assert n_quant == 2


# ── Group 5: model_weight_bytes ───────────────────────────────────────────────


class TestModelWeightBytes:
    def test_reduction_approximately_4x_for_pure_linear_model(self):
        """A model with only Linear layers should see ~4x weight reduction.

        convert_model walks named_children(), so the model root must be a
        container (e.g., nn.Sequential), not a bare nn.Linear.
        """
        # Large enough to make the approximation good; bias and scale buffers add small overhead
        model = nn.Sequential(nn.Linear(512, 512, bias=False))
        fp_bytes = model_weight_bytes(model)

        hooks = attach_calibration_hooks(model)
        with torch.no_grad():
            model(torch.randn(4, 512))
        remove_calibration_hooks(hooks)
        scales = derive_scales(model, hooks)
        convert_model(model, scales, inplace=True)
        int8_bytes = model_weight_bytes(model)

        # int8 weights: 512*512*1 = 262144 bytes
        # fp32 weights: 512*512*4 = 1048576 bytes
        # scale buffer: 512*4 = 2048 bytes (small overhead)
        reduction = fp_bytes / int8_bytes
        assert 2.5 < reduction < 5.0, f"Expected ~4x reduction, got {reduction:.2f}x"


def test_w8a8_fake_quant_uses_activation_scale() -> None:
    from cortex.quantization.calibrate import LayerScales, QuantizedLinear

    torch.manual_seed(0)
    lin = torch.nn.Linear(64, 32)
    w_scale = lin.weight.detach().abs().amax(dim=1) / 127.0
    x = torch.randn(16, 64)
    act_scale = float(x.abs().max()) / 127.0
    scales = LayerScales(weight_scale=w_scale, act_scale=act_scale)

    w8 = QuantizedLinear.from_linear(lin, scales)
    w8a8 = QuantizedLinear.from_linear(lin, scales, quantize_activations=True)
    assert w8.act_scale is None and w8a8.act_scale == act_scale
    assert "W8A8" in repr(w8a8)

    ref = lin(x)
    # W8A8 is noisier than weight-only but still close
    err_w8 = (w8(x) - ref).abs().max()
    err_w8a8 = (w8a8(x) - ref).abs().max()
    assert err_w8a8 > err_w8
    assert err_w8a8 < 0.05
    # Exactly equals weight-only applied to the fake-quantized input
    xq = (x / act_scale).round().clamp(-127, 127) * act_scale
    torch.testing.assert_close(w8a8(x), w8(xq))


# ── Group 6: int8 GEMM (W8A8 through torch._int_mm) ──────────────────────────


def _w8a8_pair(in_f: int, out_f: int, bias: bool) -> tuple[QuantizedLinear, QuantizedLinear]:
    """(fake-quant, int8 GEMM) layers sharing weights and scales."""
    torch.manual_seed(0)
    lin = nn.Linear(in_f, out_f, bias=bias)
    scales = LayerScales(
        weight_scale=lin.weight.detach().abs().amax(dim=1).clamp(min=1e-8) / 127,
        act_scale=3.0 / 127,  # inputs below are N(0, 1): a few clip at +-3
    )
    fake = QuantizedLinear.from_linear(lin, scales, quantize_activations=True)
    gemm = QuantizedLinear.from_linear(lin, scales, quantize_activations=True, int8_gemm=True)
    return fake, gemm


# (in, out, leading input dims): Cortex shapes plus every case CUDA pads
# (rows <= 16, in or out not a multiple of 8), incl. the behaviour readout (d -> 1).
_GEMM_SHAPES = [
    (64, 32, (32,)),
    (256, 768, (2, 128)),
    (512, 1, (2, 2)),
    (256, 256, (2,)),
    (63, 5, (3,)),
    (24, 40, (2, 7)),
    (100, 9, (17,)),
]


@pytest.mark.parametrize("pad", [False, True])
@pytest.mark.parametrize("in_f,out_f,lead", _GEMM_SHAPES)
@pytest.mark.parametrize("bias", [False, True])
def test_int8_gemm_matches_fake_quant(
    monkeypatch: pytest.MonkeyPatch,
    in_f: int,
    out_f: int,
    lead: tuple[int, ...],
    bias: bool,
    pad: bool,
) -> None:
    """Same ints in, exact int32 sums: only float rounding separates the two paths.
    pad=True forces the zero-padding CUDA needs, so it is checked on CPU too."""
    from functools import partial

    from cortex.quantization import calibrate

    monkeypatch.setattr(calibrate, "int8_mm", partial(calibrate.int8_mm, pad=pad))
    fake, gemm = _w8a8_pair(in_f, out_f, bias)
    x = torch.randn(*lead, in_f)
    ref, out = fake(x), gemm(x)
    assert out.shape == (*lead, out_f) and out.dtype == x.dtype
    torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5 * float(ref.abs().max()))


@pytest.mark.parametrize("m,k,n", [(1, 8, 8), (16, 63, 5), (17, 64, 1), (40, 100, 9), (0, 8, 8)])
def test_int8_mm_padding_is_exact(m: int, k: int, n: int) -> None:
    from cortex.quantization.calibrate import int8_mm

    g = torch.Generator().manual_seed(0)
    a = torch.randint(-127, 128, (m, k), generator=g, dtype=torch.int8)
    b = torch.randint(-127, 128, (n, k), generator=g, dtype=torch.int8).t()  # (k, n) view
    ref = a.int() @ b.int()
    for pad in (False, True):
        out = int8_mm(a, b, pad=pad)
        assert out.dtype == torch.int32
        assert torch.equal(out, ref)


def test_int8_gemm_keeps_weights_and_bytes() -> None:
    """Holding weight_int8 transposed in memory changes neither its values nor the
    reported bytes, and the int8 GEMM output stays in the input's dtype."""
    fake, gemm = _w8a8_pair(64, 48, bias=True)
    assert torch.equal(gemm.weight_int8, fake.weight_int8)
    assert gemm.weight_int8.t().is_contiguous()
    assert model_weight_bytes(gemm) == model_weight_bytes(fake)
    assert "int8 GEMM" in repr(gemm)
    gemm.load_state_dict(fake.state_dict())  # checkpoints are interchangeable
    x = torch.randn(32, 64)
    torch.testing.assert_close(gemm(x), fake(x), rtol=1e-5, atol=1e-5)
    assert gemm(x.to(torch.bfloat16)).dtype == torch.bfloat16


def test_convert_model_int8_gemm() -> None:
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(16, 32), nn.GELU(), nn.Linear(32, 8))
    hooks = attach_calibration_hooks(model)
    with torch.no_grad():
        for _ in range(3):
            model(torch.randn(4, 16))
    remove_calibration_hooks(hooks)
    scales = derive_scales(model, hooks)

    with pytest.raises(ValueError, match="quantize_activations"):
        convert_model(model, scales, inplace=False, int8_gemm=True)
    fake = convert_model(model, scales, inplace=False, quantize_activations=True)
    gemm = convert_model(model, scales, inplace=False, quantize_activations=True, int8_gemm=True)
    layers = [m for m in gemm.modules() if isinstance(m, QuantizedLinear)]
    assert len(layers) == 2 and all(m.int8_gemm for m in layers)
    assert not any(m.int8_gemm for m in fake.modules() if isinstance(m, QuantizedLinear))
    x = torch.randn(8, 16)
    with torch.no_grad():
        torch.testing.assert_close(gemm(x), fake(x), rtol=1e-4, atol=1e-4)


@pytest.mark.gpu
@pytest.mark.parametrize("in_f,out_f,lead", _GEMM_SHAPES)
def test_int8_gemm_matches_fake_quant_cuda(in_f: int, out_f: int, lead: tuple[int, ...]) -> None:
    """cuBLASLt path, including the shapes it only takes after padding."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    fake, gemm = _w8a8_pair(in_f, out_f, bias=True)
    fake, gemm = fake.cuda(), gemm.cuda()
    assert gemm.weight_int8.t().is_contiguous()  # .cuda() keeps the transposed layout
    x = torch.randn(*lead, in_f, device="cuda")
    ref = fake(x)
    torch.testing.assert_close(gemm(x), ref, rtol=1e-5, atol=1e-5 * float(ref.abs().max()))
