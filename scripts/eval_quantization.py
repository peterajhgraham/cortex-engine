"""INT8 accuracy on real data: R² of a trained Cortex checkpoint, fp32 vs bf16 vs INT8.

This is the measurement Phase 2 asks for ("INT8 loses < 1% R² vs fp16"), on a
trained checkpoint and real MC_Maze trials, instead of random weights and
synthetic inputs.

  - Calibration: activation statistics from `--calib-trials` TRAIN trials (train
    windows for a sliding checkpoint), never val, as the project plan prescribes.
  - Modes: fp32, bf16 (autocast), INT8 weight-only (per-channel), INT8 W8A8
    (weights + calibrated per-tensor activations, fake-quantized). --int8-gemm
    adds W8A8 run as a real int8 matmul (torch._int_mm), on the same scales.
  - Metric: R² on the val split, under the protocol the checkpoint was trained
    with (read from the checkpoint; pass --legacy-acausal for older ones that
    did not record it).

Usage:
    python scripts/eval_quantization.py --checkpoint PATH --out REPORT.md [--legacy-acausal]
        [--int8-gemm]

--out is required: every committed report has its own file, and a default
would silently overwrite one of them. The JSON goes next to it.
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader, Subset

from cortex.data.nlb import (
    MC_MAZE_NWB,
    NLBDataset,
    TrialAlignedDataset,
    build_trial_aligned_datasets,
    collate_events,
    load_sessions,
)
from cortex.models import CortexModel
from cortex.models.config import CortexConfig, config_from_checkpoint
from cortex.models.cortex import load_weights, read_checkpoint, unwrap_state_dict
from cortex.quantization.calibrate import (
    QuantizedLinear,
    attach_calibration_hooks,
    convert_model,
    count_quantized_linears,
    derive_scales,
    model_weight_bytes,
    remove_calibration_hooks,
)
from cortex.training.eval import r2_score
from cortex.utils.device import hardware_name
from cortex.utils.logging import configure_logging

SIZES = {256: "Cortex-XS", 512: "Cortex-S", 768: "Cortex-M"}  # by latent_dim
BIN_MS = 5


def train_and_val(
    protocol: dict[str, Any], config: CortexConfig, data_root: Path
) -> tuple[NLBDataset, NLBDataset] | tuple[TrialAlignedDataset, TrialAlignedDataset]:
    """The checkpoint's train set, without its holdout, and val, at its token width."""
    token_bin_ms = protocol.get("token_bin_ms", BIN_MS)
    if protocol.get("protocol") == "sliding_window":
        sessions = load_sessions(data_root, "000128", BIN_MS, config.max_neurons, download=False)
        train, val = (
            NLBDataset(
                sessions,
                split,
                BIN_MS,
                protocol["window_ms"],
                protocol["stride_ms"],
                config.max_neurons,
                config.spike_value_buckets,
                holdout_frac=protocol.get("holdout_frac", 0.0),
                holdout_seed=protocol.get("seed", 0),
                token_bin_ms=token_bin_ms,
            )
            for split in ("train", "val")
        )
        return train, val
    return build_trial_aligned_datasets(
        data_root / MC_MAZE_NWB,
        window_ms=protocol["window_ms"],
        target_offset_ms=protocol["target_offset_ms"],
        post_target_ms=protocol["post_target_ms"],
        token_bin_ms=token_bin_ms,
    )


@torch.no_grad()
def _r2(model: torch.nn.Module, loader: DataLoader[Any], autocast_bf16: bool = False) -> float:
    model.eval()
    preds, trues = [], []
    for b in loader:
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast_bf16):
            out = model(b["neuron_ids"], b["time_bins"], b["values"], b["batch_indices"])
        preds.append(out["behavior"].float())
        trues.append(b["behavior"].float())
    return r2_score(torch.cat(trues), torch.cat(preds))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--data-root", default="./data")
    p.add_argument("--legacy-acausal", action="store_true")
    p.add_argument("--calib-trials", type=int, default=256)
    p.add_argument("--out", type=Path, required=True, help="markdown report; JSON goes next to it")
    p.add_argument(
        "--int8-gemm", action="store_true", help="add a W8A8 row run as a real int8 matmul"
    )
    args = p.parse_args()
    configure_logging(level="WARNING")
    torch.manual_seed(0)

    state = read_checkpoint(args.checkpoint)
    protocol = state.get("protocol") or (
        {"window_ms": 600, "target_offset_ms": 0, "post_target_ms": 500}
        if args.legacy_acausal
        else None
    )
    if protocol is None:
        raise ValueError("checkpoint has no protocol metadata; pass --legacy-acausal if it is old")

    config = config_from_checkpoint(state.get("config"))  # architecture saved with the weights
    train_ds, val_ds = train_and_val(protocol, config, Path(args.data_root))
    unit = "windows" if isinstance(val_ds, NLBDataset) else "trials"
    calib_idx = torch.randperm(len(train_ds))[: args.calib_trials].tolist()
    calib = DataLoader(Subset(train_ds, calib_idx), batch_size=32, collate_fn=collate_events)
    val = DataLoader(val_ds, batch_size=64, collate_fn=collate_events)

    fp32 = CortexModel(config)
    load_weights(fp32, unwrap_state_dict(state))
    fp32.eval()

    hooks = attach_calibration_hooks(fp32)
    with torch.no_grad():
        for b in calib:
            fp32(b["neuron_ids"], b["time_bins"], b["values"], b["batch_indices"])
    remove_calibration_hooks(hooks)
    scales = derive_scales(fp32, hooks)

    w8 = convert_model(copy.deepcopy(fp32), scales)
    w8a8 = convert_model(copy.deepcopy(fp32), scales, quantize_activations=True)
    n_q, n_lin = count_quantized_linears(w8)

    fp32_bytes = model_weight_bytes(fp32)
    modes = [
        ("fp32", fp32, False, fp32_bytes),
        ("bf16 (autocast)", fp32, True, fp32_bytes // 2),
        ("INT8 weight-only", w8, False, model_weight_bytes(w8)),
        ("INT8 W8A8 (fake-quant)", w8a8, False, model_weight_bytes(w8a8)),
    ]
    if args.int8_gemm:
        gemm = convert_model(copy.deepcopy(fp32), scales, quantize_activations=True, int8_gemm=True)
        modes.append(("INT8 W8A8 (int8 GEMM)", gemm, False, model_weight_bytes(gemm)))
    rows: list[dict[str, Any]] = []
    for name, model, bf16, nbytes in modes:
        t0 = time.perf_counter()
        r2 = _r2(model, val, autocast_bf16=bf16)
        rows.append({"mode": name, "r2": r2, "bytes": nbytes, "eval_s": time.perf_counter() - t0})
        print(f"{name:>24}: R²={r2:.4f}  {nbytes / 1e6:.1f} MB")

    ref = rows[1]["r2"]  # the plan's comparison point is fp16/bf16
    name = "Cortex" if config.rate_path == "only" else SIZES.get(config.latent_dim, "Cortex")
    n_int8 = sum(m.weight_int8.numel() for m in w8.modules() if isinstance(m, QuantizedLinear))
    share = n_int8 / sum(p.numel() for p in fp32.parameters())
    kept = "embeddings, norms and GRU layers" if config.recurrent_layers else "embeddings and norms"
    md = [
        f"# INT8 Quantization: {name} on real MC_Maze trials",
        "",
        f"Measured {time.strftime('%Y-%m-%d')} on {hardware_name(torch.device('cpu'))}. "
        f"Checkpoint `{args.checkpoint}`, protocol {protocol}.",
        f"Calibration: {len(calib_idx)} train {unit}. Evaluation: {len(val_ds)} val {unit}.",
        f"Quantized {n_q}/{n_lin} `nn.Linear` layers, {share:.0%} of the parameters "
        f"({kept} stay fp32).",
        "",
        "| Mode | Val R² | Δ R² vs bf16 | Relative Δ | Weight + buffer memory |",
        "|---|---|---|---|---|",
    ]
    for r in rows:
        d = r["r2"] - ref
        md.append(
            f"| {r['mode']} | {r['r2']:.4f} | {d:+.4f} | {100 * d / ref:+.2f}% "
            f"| {r['bytes'] / 1e6:.1f} MB |"
        )
    md += [
        "",
        "bf16 memory is computed (half of fp32), not measured: autocast keeps fp32 master",
        "weights. Weight-only INT8 dequantizes to fp32 on every forward pass, so it saves",
        "storage but not peak memory or time. W8A8 is simulated (fake-quant) to measure the",
        "accuracy a true INT8 GEMM would have; it gives no speedup on its own.",
        *(
            [
                "The int8 GEMM row runs the same W8A8 numerics as a real int8 x int8 -> int32",
                "matmul (`torch._int_mm`); per layer it differs from fake-quant only by float",
                "rounding, which can flip an activation's int8 rounding in a later layer.",
            ]
            if args.int8_gemm
            else []
        ),
        "",
        "Reproduce:",
        "",
        "```bash",
        f"python scripts/eval_quantization.py --checkpoint {args.checkpoint} --out {args.out}"
        + (f" --calib-trials {args.calib_trials}" if args.calib_trials != 256 else "")
        + (" --legacy-acausal" if args.legacy_acausal else "")
        + (" --int8-gemm" if args.int8_gemm else ""),
        "```",
        "",
    ]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(md))
    args.out.with_suffix(".json").write_text(
        json.dumps({"protocol": protocol, "rows": rows, "quantized_layers": [n_q, n_lin]}, indent=2)
    )
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
