"""INT8 GEMM speed and memory at Cortex serving shapes, on CUDA, CPU or MPS.

Layer level: every nn.Linear call a Cortex forward makes at each batch size and
--events events per request (shapes and inputs recorded with forward hooks, so
they are the real ones), in five modes:

  fp32, bf16       F.linear with fp32 / bf16 weights and inputs
  INT8 dequant     QuantizedLinear weight-only, the default path: INT8 weights
                   dequantized to fp32 on every call
  W8A8 fake-quant  the path behind the committed W8A8 accuracy reports
  W8A8 int8 GEMM   int8 x int8 -> int32 via torch._int_mm, then rescaled

with each layer's weight + buffer bytes and the int8 GEMM output's max |diff|
from fake-quant. Model level: forward latency of --whole-model in each mode, its
weight + buffer bytes and, on CUDA, the peak memory a forward allocates on top
of what is resident.

Weights are random unless a checkpoint path is given (latency does not depend on
weight values). Activation scales come from calibration forwards on random
events. The quantized modes take fp32 inputs, as the serving model runs in fp32.

Usage:
    python scripts/bench_int8_gemm.py --device cuda --out benchmarks/quantization/a10/int8_gemm.md
        [--models s xs | CKPT ...] [--whole-model s | CKPT]
        [--batch-sizes 1 2 4 8 16 32] [--events 256]

--out is the markdown report; the JSON goes next to it.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import re
import statistics
import time
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn

from cortex.models import CortexModel
from cortex.models.config import PRESETS, CortexConfig, config_from_checkpoint
from cortex.models.cortex import load_weights, read_checkpoint, unwrap_state_dict
from cortex.quantization.calibrate import (
    LayerScales,
    QuantizedLinear,
    attach_calibration_hooks,
    convert_model,
    derive_scales,
    model_weight_bytes,
    remove_calibration_hooks,
)
from cortex.utils.device import hardware_name, select_device
from cortex.utils.logging import configure_logging

SIZES = {256: "Cortex-XS", 512: "Cortex-S", 768: "Cortex-M"}  # by latent_dim
MODES = {
    "fp32": "fp32",
    "bf16": "bf16",
    "int8_dequant": "INT8 dequant",
    "w8a8_fake": "W8A8 fake-quant",
    "int8_gemm": "W8A8 int8 GEMM",
}
CALIB_BATCHES = 4


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


@torch.no_grad()
def time_ms(
    fn: Callable[[], object], device: torch.device, warmup: int, repeats: int, min_repeat_ms: float
) -> float:
    """Median ms per call; each repeat runs enough calls to last min_repeat_ms."""
    for _ in range(warmup):
        fn()
    _sync(device)
    t0 = time.perf_counter()
    fn()
    _sync(device)
    one = (time.perf_counter() - t0) * 1e3
    inner = max(1, math.ceil(min_repeat_ms / max(one, 1e-3)))
    samples = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        for _ in range(inner):
            fn()
        _sync(device)
        samples.append((time.perf_counter() - t0) * 1e3 / inner)
    return statistics.median(samples)


@torch.no_grad()
def transient_peak_bytes(fn: Callable[[], object], device: torch.device) -> int | None:
    """Peak bytes one call allocates above what was resident before it (CUDA only)."""
    if device.type != "cuda":
        return None
    _sync(device)
    before = torch.cuda.memory_allocated(device)
    torch.cuda.reset_peak_memory_stats(device)
    fn()
    _sync(device)
    return torch.cuda.max_memory_allocated(device) - before


def make_events(
    config: CortexConfig, batch: int, events: int, seed: int, device: torch.device
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Batch-sorted random events, MC_Maze-like ranges (137 neurons, 120 bins)."""
    g = torch.Generator().manual_seed(seed)
    n = batch * events
    neuron_ids = torch.randint(0, min(137, config.max_neurons), (n,), generator=g)
    time_bins = torch.randint(0, min(120, config.max_time_bins), (n,), generator=g)
    values = torch.randint(1, config.spike_value_buckets, (n,), generator=g)
    batch_indices = torch.arange(batch).repeat_interleave(events)
    return (
        neuron_ids.to(device),
        time_bins.to(device),
        values.to(device),
        batch_indices.to(device),
    )


def load_model(spec: str, device: torch.device) -> tuple[str, CortexModel]:
    """A preset key (random weights) or a checkpoint path (its config and weights)."""
    if spec in PRESETS:
        torch.manual_seed(0)
        model = CortexModel(PRESETS[spec])
        label = SIZES.get(model.config.latent_dim, spec)
    else:
        state = read_checkpoint(spec)
        model = CortexModel(config_from_checkpoint(state.get("config")))
        load_weights(model, unwrap_state_dict(state))
        label = f"{SIZES.get(model.config.latent_dim, 'Cortex')} ({Path(spec).name})"
    return label, model.to(device).eval()


@torch.no_grad()
def calibrate(model: CortexModel, events: int, device: torch.device) -> dict[str, LayerScales]:
    hooks = attach_calibration_hooks(model)
    for seed in range(CALIB_BATCHES):
        model(*make_events(model.config, 8, events, 1000 + seed, device))
    remove_calibration_hooks(hooks)
    return derive_scales(model, hooks)


@torch.no_grad()
def record_linear_calls(
    model: CortexModel, inputs: tuple[Tensor, ...]
) -> list[tuple[list[str], nn.Linear, Tensor]]:
    """One forward; per distinct (input shape, out_features, bias): the layer names, the
    first such layer and its input."""
    calls: dict[tuple[Any, ...], tuple[list[str], nn.Linear, Tensor]] = {}
    handles = []
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):

            def hook(m: nn.Module, args: tuple[Tensor, ...], name: str = name) -> None:
                assert isinstance(m, nn.Linear)
                x = args[0]
                key = (tuple(x.shape), m.out_features, m.bias is not None)
                if key in calls:
                    calls[key][0].append(name)
                else:
                    calls[key] = ([name], m, x.detach().clone())

            handles.append(module.register_forward_pre_hook(hook))
    try:
        model(*inputs)
    finally:
        for h in handles:
            h.remove()
    return list(calls.values())


def _layer_pattern(names: list[str]) -> str:
    """The layers sharing a shape, with block indices folded: `a.*.qkv_proj, b.q_proj`."""
    return ", ".join(dict.fromkeys(re.sub(r"\.\d+\.", ".*.", n) for n in names))


@torch.no_grad()
def bench_layers(
    label: str,
    model: CortexModel,
    scales: dict[str, LayerScales],
    batch: int,
    events: int,
    device: torch.device,
    timing: dict[str, Any],
) -> list[dict[str, Any]]:
    rows = []
    inputs = make_events(model.config, batch, events, seed=batch, device=device)
    for names, linear, x in record_linear_calls(model, inputs):
        s = scales[names[0]]
        variants: dict[str, nn.Module] = {
            "fp32": linear,
            "bf16": copy.deepcopy(linear).to(torch.bfloat16),
            "int8_dequant": QuantizedLinear.from_linear(linear, s),
            "w8a8_fake": QuantizedLinear.from_linear(linear, s, quantize_activations=True),
            "int8_gemm": QuantizedLinear.from_linear(
                linear, s, quantize_activations=True, int8_gemm=True
            ),
        }
        x32 = x.float()
        fns: dict[str, Callable[[], object]] = {
            m: partial(v, x32.to(torch.bfloat16) if m == "bf16" else x32)
            for m, v in variants.items()
        }
        ref = variants["w8a8_fake"](x32)
        rows.append(
            {
                "model": label,
                "batch": batch,
                "events": events,
                "layers": names,
                "pattern": _layer_pattern(names),
                "calls_per_forward": len(names),
                "M": x.numel() // linear.in_features,
                "K": linear.in_features,
                "N": linear.out_features,
                "ms": {m: time_ms(fn, device, **timing) for m, fn in fns.items()},
                "weight_bytes": {m: model_weight_bytes(v) for m, v in variants.items()},
                "transient_peak_bytes": {
                    m: transient_peak_bytes(fn, device) for m, fn in fns.items()
                },
                "gemm_vs_fake_max_abs": float((variants["int8_gemm"](x32) - ref).abs().max()),
                "fake_max_abs": float(ref.abs().max()),
            }
        )
    return rows


@torch.no_grad()
def bench_whole_model(
    label: str,
    variants: dict[str, nn.Module],
    config: CortexConfig,
    batch: int,
    events: int,
    device: torch.device,
    timing: dict[str, Any],
) -> dict[str, Any]:
    inputs = make_events(config, batch, events, seed=batch, device=device)
    fns: dict[str, Callable[[], object]] = {m: partial(v, *inputs) for m, v in variants.items()}
    fp32 = variants["fp32"](*inputs)["behavior"]
    fake = variants["w8a8_fake"](*inputs)["behavior"]
    gemm = variants["int8_gemm"](*inputs)["behavior"]
    return {
        "model": label,
        "batch": batch,
        "events": events,
        "ms": {m: time_ms(fn, device, **timing) for m, fn in fns.items()},
        "weight_bytes": {m: model_weight_bytes(v) for m, v in variants.items()},
        "transient_peak_bytes": {m: transient_peak_bytes(fn, device) for m, fn in fns.items()},
        "gemm_vs_fake_max_abs": float((gemm - fake).abs().max()),
        "fake_vs_fp32_max_abs": float((fake - fp32).abs().max()),
        "fake_max_abs": float(fake.abs().max()),
    }


def model_variants(model: CortexModel, scales: dict[str, LayerScales]) -> dict[str, nn.Module]:
    return {
        "fp32": model,
        "bf16": copy.deepcopy(model).to(torch.bfloat16),
        "int8_dequant": convert_model(model, scales, inplace=False),
        "w8a8_fake": convert_model(model, scales, inplace=False, quantize_activations=True),
        "int8_gemm": convert_model(
            model, scales, inplace=False, quantize_activations=True, int8_gemm=True
        ),
    }


def per_forward_totals(layer_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Sum of every linear call's time in one forward, per (model, batch, events)."""
    totals: dict[tuple[str, int, int], dict[str, float]] = {}
    for r in layer_rows:
        t = totals.setdefault((r["model"], r["batch"], r["events"]), dict.fromkeys(MODES, 0.0))
        for m in MODES:
            t[m] += r["ms"][m] * r["calls_per_forward"]
    return [{"model": k[0], "batch": k[1], "events": k[2], "ms": v} for k, v in totals.items()]


def _fmt_bytes(n: int | None, unit: float, digits: int) -> str:
    return "—" if n is None else f"{n / unit:.{digits}f}"


def render(report: dict[str, Any], command: str) -> str:
    heads = " | ".join(MODES.values())
    seps = "|".join("---" for _ in MODES)
    md = [
        "# INT8 GEMM: latency and weight memory at Cortex serving shapes",
        "",
        f"Measured {report['date']} on {report['device']} (torch {report['torch']}, "
        f"CUDA {report['cuda']}). Batch sizes {report['batch_sizes']}, {report['events']} "
        "events per request; random events, MC_Maze-like ranges. Times are the median ms "
        "per call. Quantized modes take fp32 inputs.",
        "",
        "INT8 dequant is the default `QuantizedLinear` (weight-only, dequantized to fp32 "
        "every call); W8A8 fake-quant is the path behind the committed accuracy reports; "
        "W8A8 int8 GEMM runs `torch._int_mm` (int8 x int8 -> int32) and rescales. On CUDA "
        "it zero-pads operands the kernel rejects (rows <= 16, dims not a multiple of 8).",
        "",
        "## All linear layers of one forward (sum over layer calls)",
        "",
        f"| Model | Batch | Events | {heads} | int8 GEMM vs fp32 | vs bf16 |",
        f"|---|---|---|{seps}|---|---|",
    ]
    for r in report["per_forward"]:
        ms = r["ms"]
        md.append(
            f"| {r['model']} | {r['batch']} | {r['events']} | "
            + " | ".join(f"{ms[m]:.3f}" for m in MODES)
            + f" | {ms['fp32'] / ms['int8_gemm']:.2f}× | {ms['bf16'] / ms['int8_gemm']:.2f}× |"
        )
    md += [
        "",
        "## Whole-model forward",
        "",
        "Max abs output differences: int8 GEMM vs fake-quant (float rounding, which can "
        "flip an activation's int8 rounding in a later layer) next to fake-quant vs fp32 "
        "(the quantization error itself), and the largest output.",
        "",
        f"| Model | Batch | Events | {heads} | int8 GEMM vs fp32 | vs bf16 "
        "| GEMM − fake | fake − fp32 | output max |",
        f"|---|---|---|{seps}|---|---|---|---|---|",
    ]
    for r in report["whole_model"]:
        ms = r["ms"]
        md.append(
            f"| {r['model']} | {r['batch']} | {r['events']} | "
            + " | ".join(f"{ms[m]:.3f}" for m in MODES)
            + f" | {ms['fp32'] / ms['int8_gemm']:.2f}× | {ms['bf16'] / ms['int8_gemm']:.2f}× "
            f"| {r['gemm_vs_fake_max_abs']:.1e} | {r['fake_vs_fp32_max_abs']:.1e} "
            f"| {r['fake_max_abs']:.2f} |"
        )
    if report["whole_model"]:
        first = report["whole_model"][0]
        md += [
            "",
            f"Weight + buffer memory, {first['model']} (MB): "
            + ", ".join(f"{MODES[m]} {_fmt_bytes(first['weight_bytes'][m], 1e6, 1)}" for m in MODES)
            + ".",
            "",
            "Peak memory one forward allocates above what is resident (MB, CUDA only):",
            "",
            f"| Model | Batch | Events | {heads} |",
            f"|---|---|---|{seps}|",
        ]
        for r in report["whole_model"]:
            p = r["transient_peak_bytes"]
            md.append(
                f"| {r['model']} | {r['batch']} | {r['events']} | "
                + " | ".join(_fmt_bytes(p[m], 1e6, 1) for m in MODES)
                + " |"
            )
    md += [
        "",
        "## Per layer",
        "",
        "`calls` is how many layers of the forward have this shape. Weight memory is one "
        "layer's weight + buffer bytes (KB). The last column is the int8 GEMM output's max "
        "abs difference from fake-quant on the same input, and the largest output.",
        "",
        f"| Model | Batch | Layers | calls | M×K×N | {heads} | fp32 / bf16 / int8 KB "
        "| GEMM − fake (output max) |",
        f"|---|---|---|---|---|{seps}|---|---|",
    ]
    for r in report["layers"]:
        ms, wb = r["ms"], r["weight_bytes"]
        md.append(
            f"| {r['model']} | {r['batch']} | `{r['pattern']}` | {r['calls_per_forward']} "
            f"| {r['M']}×{r['K']}×{r['N']} | "
            + " | ".join(f"{ms[m]:.4f}" for m in MODES)
            + f" | {wb['fp32'] / 1e3:.1f} / {wb['bf16'] / 1e3:.1f} / {wb['int8_gemm'] / 1e3:.1f} "
            f"| {r['gemm_vs_fake_max_abs']:.2e} ({r['fake_max_abs']:.2e}) |"
        )
    md += ["", "Reproduce:", "", "```bash", command, "```", ""]
    return "\n".join(md)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--device", default="auto")
    p.add_argument(
        "--models", nargs="+", default=["s", "xs"], help="preset keys or checkpoint paths"
    )
    p.add_argument("--whole-model", default="s", help="preset key or checkpoint path; '' skips")
    p.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32])
    p.add_argument("--events", type=int, default=256, help="events per request")
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--repeats", type=int, default=15)
    p.add_argument("--min-repeat-ms", type=float, default=5.0)
    p.add_argument("--out", type=Path, required=True, help="markdown report; JSON goes next to it")
    args = p.parse_args(argv)
    configure_logging(level="WARNING")
    device = select_device(args.device)
    timing = {"warmup": args.warmup, "repeats": args.repeats, "min_repeat_ms": args.min_repeat_ms}

    layer_rows: list[dict[str, Any]] = []
    for spec in args.models:
        label, model = load_model(spec, device)
        scales = calibrate(model, args.events, device)
        for batch in args.batch_sizes:
            layer_rows += bench_layers(label, model, scales, batch, args.events, device, timing)
            print(f"layers {label} batch {batch} done")

    whole_rows: list[dict[str, Any]] = []
    if args.whole_model:
        label, model = load_model(args.whole_model, device)
        scales = calibrate(model, args.events, device)
        variants = model_variants(model, scales)
        for batch in args.batch_sizes:
            whole_rows.append(
                bench_whole_model(label, variants, model.config, batch, args.events, device, timing)
            )
            print(f"whole model {label} batch {batch}: {whole_rows[-1]['ms']}")

    report = {
        "device": hardware_name(device),
        "device_type": device.type,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "date": time.strftime("%Y-%m-%d"),
        "batch_sizes": args.batch_sizes,
        "events": args.events,
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "modes": MODES,
        "per_forward": per_forward_totals(layer_rows),
        "whole_model": whole_rows,
        "layers": layer_rows,
    }
    command = (
        f"python scripts/bench_int8_gemm.py --device {args.device} --out {args.out} "
        f"--models {' '.join(args.models)} --whole-model '{args.whole_model}' "
        f"--batch-sizes {' '.join(map(str, args.batch_sizes))} --events {args.events} "
        f"--warmup {args.warmup} --repeats {args.repeats} --min-repeat-ms {args.min_repeat_ms}"
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(render(report, command))
    args.out.with_suffix(".json").write_text(json.dumps(report, indent=2))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
