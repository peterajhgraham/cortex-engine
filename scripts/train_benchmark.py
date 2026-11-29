"""Train a Cortex model on MC_Maze trial-aligned windows (single process, no Hydra).

This is what `make train-xs / train-s / train-m` run. Writes
benchmarks/training/cortex_<model>_train.json (loss/eval curves, step timing,
protocol, hardware) and cortex_<model>_final.pt. Causal protocol by default.
For multi-GPU FSDP training use `make train-fsdp`.

    python scripts/train_benchmark.py --model s [--max-steps 2000] [--legacy-acausal]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from cortex.data.nlb import build_trial_aligned_datasets, collate_events
from cortex.models import CortexModel
from cortex.models.config import CORTEX_M, CORTEX_S, CORTEX_XS
from cortex.training.eval import evaluate
from cortex.training.train import build_optimizer, build_scheduler, compute_loss
from cortex.utils.device import select_device
from cortex.utils.logging import configure_logging, get_logger

MODELS = {"xs": CORTEX_XS, "s": CORTEX_S, "m": CORTEX_M}
NWB = "./data/000128/sub-Jenkins/sub-Jenkins_ses-full_desc-train_behavior+ecephys.nwb"
log = get_logger(__name__)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=MODELS, default="s")
    p.add_argument("--max-steps", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--warmup-steps", type=int, default=200)
    p.add_argument("--nwb-path", default=NWB)
    p.add_argument("--out-dir", type=Path, default=Path("benchmarks/training"))
    p.add_argument("--window-ms", type=int, default=600)
    p.add_argument("--target-offset-ms", type=int, default=0)
    p.add_argument("--legacy-acausal", action="store_true", help="window -100..+500 ms (sees the future)")
    args = p.parse_args()
    configure_logging(level="INFO")
    torch.manual_seed(args.seed)
    config = MODELS[args.model]

    protocol: dict[str, Any] = {
        "window_ms": 600 if args.legacy_acausal else args.window_ms,
        "target_offset_ms": args.target_offset_ms,
        "post_target_ms": 500 if args.legacy_acausal else 0,
    }
    protocol["causal"] = protocol["post_target_ms"] == 0
    device = select_device(args.device)

    train_ds, val_ds = build_trial_aligned_datasets(
        Path(args.nwb_path),
        window_ms=protocol["window_ms"],
        target_offset_ms=protocol["target_offset_ms"],
        post_target_ms=protocol["post_target_ms"],
        max_neurons=config.max_neurons,
        spike_value_buckets=config.spike_value_buckets,
    )
    train_loader = DataLoader(train_ds, args.batch_size, shuffle=True, collate_fn=collate_events)
    val_loader = DataLoader(val_ds, args.batch_size, shuffle=False, collate_fn=collate_events)

    model = CortexModel(config).to(device)
    optim_cfg = OmegaConf.create({"lr": args.lr, "weight_decay": 0.01, "betas": [0.9, 0.95]})
    optimizer = build_optimizer(model, optim_cfg)
    scheduler = build_scheduler(optimizer, args.warmup_steps, args.max_steps)
    n_params = sum(p.numel() for p in model.parameters())
    log.info("train_start", device=str(device), params_m=round(n_params / 1e6, 2), **protocol)

    step, step_ms, loss_log, eval_log = 0, [], [], []
    t_start = time.time()
    while step < args.max_steps:
        for batch in train_loader:
            model.train()
            t0 = time.time()
            batch = {k: v.to(device) for k, v in batch.items()}
            loss, components = compute_loss(model, batch, behavior_weight=1.0, masked_spike_weight=0.1)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            step_ms.append((time.time() - t0) * 1000)
            step += 1

            if step % 100 == 0:
                loss_log.append({"step": step, "loss": loss.item(), **components})
                log.info("train_step", step=step, loss=round(loss.item(), 4), step_ms=round(step_ms[-1], 1))
            if step % 500 == 0 or step == args.max_steps:
                r = evaluate(model, val_loader, device)
                eval_log.append({"step": step, "r2_velocity": r.r2_velocity, "mse_velocity": r.mse_velocity})
            if step >= args.max_steps:
                break

    step_ms.sort()
    summary = {
        "model": f"Cortex-{args.model.upper()}",
        "params_M": round(n_params / 1e6, 2),
        "device": str(device),
        "hardware": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
        "protocol": protocol,
        "max_steps": args.max_steps,
        "seed": args.seed,
        "batch_size": args.batch_size,
        "train_trials": len(train_ds),
        "val_trials": len(val_ds),
        "final_r2_velocity": eval_log[-1]["r2_velocity"],
        "total_elapsed_s": round(time.time() - t_start, 1),
        "avg_step_ms": round(sum(step_ms) / len(step_ms), 1),
        "p99_step_ms": round(step_ms[int(0.99 * len(step_ms))], 1),
        "loss_log": loss_log,
        "eval_log": eval_log,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / f"cortex_{args.model}_train.json").write_text(json.dumps(summary, indent=2))
    ckpt = args.out_dir / f"cortex_{args.model}_final.pt"
    torch.save({"model_state_dict": model.state_dict(), "config": config, "protocol": protocol}, ckpt)
    log.info("train_done", final_r2=summary["final_r2_velocity"], checkpoint=str(ckpt))


if __name__ == "__main__":
    main()
