"""Post-training INT8 quantization of every nn.Linear.

Weights: symmetric per-output-channel INT8,
    scale_w[c] = max|W[c, :]| / 127,  W_int8 = round(W / scale_w)  (error <= scale_w / 2)
Per-channel scales matter because output rows span very different ranges.

Activations: one per-tensor scale per layer, the 99th percentile (nearest
rank) of the per-batch input abs-max over calibration batches / 127. With
fewer than 100 batches that is the largest abs-max seen. It is used only in
W8A8 mode, which fake-quantizes inputs (the numerics of a true INT8 GEMM
without the kernel); weight-only mode needs no calibration data at all.

Embeddings and LayerNorms stay in float. Dequantization happens in each
forward pass, so this saves storage, not compute or peak memory.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.hooks import RemovableHandle


@dataclass
class ActivationStats:
    """Per-batch input abs-max of one layer during calibration."""

    abs_max_history: list[float] = field(default_factory=list)

    def update(self, x: Tensor) -> None:
        self.abs_max_history.append(float(x.detach().abs().max()))

    @property
    def n_batches(self) -> int:
        return len(self.abs_max_history)

    @property
    def percentile_99(self) -> float:
        """Nearest-rank 99th percentile of the per-batch abs-max.

        With 100+ batches one outlier batch cannot set the scale; with fewer
        the rank rounds up to the maximum.
        """
        if not self.abs_max_history:
            return 1.0
        vals = sorted(self.abs_max_history)
        rank = -(-99 * len(vals) // 100)  # ceil(0.99 n) in exact integer arithmetic
        return vals[rank - 1]


@dataclass
class CalibrationHook:
    """Forward pre-hook recording a layer's input statistics."""

    stats: ActivationStats = field(default_factory=ActivationStats)
    handle: RemovableHandle | None = None

    def __call__(self, module: nn.Module, args: tuple[Tensor, ...]) -> None:
        if args:
            self.stats.update(args[0])

    def remove(self) -> None:
        if self.handle is not None:
            self.handle.remove()
            self.handle = None


def attach_calibration_hooks(model: nn.Module) -> dict[str, CalibrationHook]:
    """Hook every nn.Linear; returns {module name: hook}."""
    hooks: dict[str, CalibrationHook] = {}
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            hook = hooks[name] = CalibrationHook()
            hook.handle = module.register_forward_pre_hook(hook)
    return hooks


def remove_calibration_hooks(hooks: dict[str, CalibrationHook]) -> None:
    for hook in hooks.values():
        hook.remove()


@dataclass
class LayerScales:
    weight_scale: Tensor  # (out_features,)
    act_scale: float


def derive_scales(model: nn.Module, hooks: dict[str, CalibrationHook]) -> dict[str, LayerScales]:
    """INT8 scales for every hooked nn.Linear that saw at least one calibration batch."""
    return {
        name: LayerScales(
            weight_scale=(
                module.weight.detach().float().abs().amax(dim=1).clamp(min=1e-8) / 127
            ).cpu(),
            act_scale=max(hooks[name].stats.percentile_99, 1e-8) / 127,
        )
        for name, module in model.named_modules()
        if isinstance(module, nn.Linear) and name in hooks and hooks[name].stats.n_batches
    }


class QuantizedLinear(nn.Module):
    """nn.Linear with INT8 weights (buffers), dequantized on the fly."""

    weight_int8: Tensor
    weight_scale: Tensor
    bias: Tensor | None

    def __init__(
        self,
        weight_int8: Tensor,  # (out, in) int8
        weight_scale: Tensor,  # (out,) float32
        bias: Tensor | None,
        act_scale: float | None = None,  # None = weight-only; float = W8A8
    ) -> None:
        super().__init__()
        self.out_features, self.in_features = weight_int8.shape
        self.act_scale = act_scale
        self.register_buffer("weight_int8", weight_int8)
        self.register_buffer("weight_scale", weight_scale)
        self.register_buffer("bias", bias)

    @classmethod
    def from_linear(
        cls, linear: nn.Linear, scales: LayerScales, quantize_activations: bool = False
    ) -> QuantizedLinear:
        w = linear.weight.detach().float()
        scale = scales.weight_scale.to(w.device)
        w_int8 = (w / scale[:, None]).round().clamp(-127, 127).to(torch.int8)
        bias = None if linear.bias is None else linear.bias.detach().clone()
        return cls(w_int8, scale, bias, scales.act_scale if quantize_activations else None)

    def forward(self, x: Tensor) -> Tensor:
        """(..., in_features) -> (..., out_features), in x.dtype."""
        if self.act_scale is not None:
            x = (x / self.act_scale).round().clamp(-127, 127) * self.act_scale
        w = self.weight_int8.float() * self.weight_scale[:, None]
        return F.linear(x, w.to(x.dtype), self.bias)

    def extra_repr(self) -> str:
        mode = "INT8 W8A8" if self.act_scale is not None else "INT8 weight-only"
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.bias is not None}, quantized={mode}"
        )


def convert_model(
    model: nn.Module,
    scales: dict[str, LayerScales],
    inplace: bool = True,
    quantize_activations: bool = False,
) -> nn.Module:
    """Replace each nn.Linear that has scales with a QuantizedLinear.

    quantize_activations selects W8A8 instead of weight-only.
    """
    if not inplace:
        model = copy.deepcopy(model)
    for name, module in list(model.named_modules()):
        if isinstance(module, nn.Linear) and name in scales:
            parent_name, _, child = name.rpartition(".")
            parent = model.get_submodule(parent_name)
            setattr(
                parent,
                child,
                QuantizedLinear.from_linear(module, scales[name], quantize_activations),
            )
    return model


def model_weight_bytes(model: nn.Module) -> int:
    """Bytes held by all parameters and buffers."""
    tensors = [*model.parameters(), *model.buffers()]
    return sum(t.numel() * t.element_size() for t in tensors)


def count_quantized_linears(model: nn.Module) -> tuple[int, int]:
    """(QuantizedLinear count, QuantizedLinear + nn.Linear count)."""
    n_quant = sum(isinstance(m, QuantizedLinear) for m in model.modules())
    n_float = sum(isinstance(m, nn.Linear) for m in model.modules())
    return n_quant, n_quant + n_float
