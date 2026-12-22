"""Plateau diagnostics: train Cortex-XS (32 latents, 2 layers, 50 ms tokens) like
train_benchmark and log, every 50 steps, train loss, cross-attention entropy
(as a fraction of the uniform entropy) and holdout R². Val is never touched.

    PYTHONPATH=benchmarks/training/experiments/plateau \
        python benchmarks/training/experiments/plateau/diag.py --seed 1 --variant perdim --out out.json
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from einops import rearrange
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Subset

from cortex.data.nlb import MC_MAZE_NWB, build_trial_aligned_datasets, collate_events
from cortex.models import CortexModel
from cortex.models.config import CORTEX_XS
from cortex.training.eval import evaluate
from cortex.training.train import build_optimizer, build_scheduler, compute_loss

REPO = Path(__file__).resolve().parents[4]


def cross_entropy_frac(model: CortexModel, batch: dict[str, torch.Tensor]) -> float:
    """Mean cross-attention entropy / log(#valid tokens): 1.0 = uniform."""
    from cortex.models.cortex import pack_events

    with torch.no_grad():
        tok, mask = pack_events(
            model.tokenizer(batch["neuron_ids"], batch["time_bins"], batch["values"]),
            batch["batch_indices"],
        )
        ca = model.encoder.cross_attn
        lat = model.encoder.latents.expand(tok.shape[0], -1, -1)
        k, _ = ca.kv_proj(ca.norm_kv(tok)).chunk(2, dim=-1)
        q = ca.q_proj(ca.norm_q(lat))
        q, k = (rearrange(t, "b n (h d) -> b h n d", h=ca.heads) for t in (q, k))
        logits = q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1])
        logits = logits.masked_fill(~mask[:, None, None, :], float("-inf"))
        p = logits.softmax(-1)
        h = -(p * p.clamp_min(1e-12).log()).sum(-1)  # (B, H, L)
        n = mask.sum(-1).float().log()[:, None, None]
        return float((h / n).mean())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--variant", default="base")
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--latents", type=int, default=32)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    config = CORTEX_XS.model_copy(update={"num_latents": args.latents, "num_layers": args.layers})
    train_ds, _ = build_trial_aligned_datasets(
        Path("data") / MC_MAZE_NWB,
        train_target_offsets_ms=None,
        window_ms=600,
        target_offset_ms=0,
        post_target_ms=0,
        token_bin_ms=50,
        max_neurons=config.max_neurons,
        spike_value_buckets=config.spike_value_buckets,
    )
    rng = np.random.default_rng(args.seed)
    trials = sorted(set(train_ds.trial_ids))
    holdout = set(rng.choice(trials, size=int(len(trials) * 0.1), replace=False).tolist())
    fit_idx = [i for i, t in enumerate(train_ds.trial_ids) if t not in holdout]
    hold_idx = [i for i, t in enumerate(train_ds.trial_ids) if t in holdout]
    train_loader = DataLoader(
        Subset(train_ds, fit_idx), 32, shuffle=True, collate_fn=collate_events
    )
    hold_loader = DataLoader(Subset(train_ds, hold_idx), 32, collate_fn=collate_events)
    gen = torch.Generator().manual_seed(args.seed)

    model = CortexModel(config)
    import variants

    variants.apply(args.variant, model)
    opt = build_optimizer(
        model, OmegaConf.create({"lr": args.lr, "weight_decay": 0.01, "betas": [0.9, 0.95]})
    )
    sched = build_scheduler(opt, args.warmup, args.steps)
    probe = collate_events([train_ds[i] for i in fit_idx[:64]])
    log, losses, step, t0 = [], [], 0, time.time()
    while step < args.steps:
        for batch in train_loader:
            model.train()
            loss, _ = compute_loss(
                model, batch, behavior_weight=1.0, masked_spike_weight=0.0, generator=gen
            )
            loss.backward()
            if (step + 1) % 50 == 0:
                groups: dict[str, float] = {}
                for n, prm in model.named_parameters():
                    if prm.grad is not None:
                        g = (
                            "encoder.self_attn"
                            if n.startswith("encoder.self")
                            else ".".join(n.split(".")[:2])
                        )
                        groups[g] = groups.get(g, 0.0) + float(prm.grad.pow(2).sum())
                group_norms = {k: round(v**0.5, 2) for k, v in groups.items()}
            gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
            opt.step()
            opt.zero_grad(set_to_none=True)
            sched.step()
            losses.append(loss.item())
            step += 1
            if step % 50 == 0:
                rec = {
                    "step": step,
                    "loss": round(float(np.mean(losses[-50:])), 4),
                    "grad_norm": round(gn, 3),
                    "xattn_entropy": round(cross_entropy_frac(model, probe), 4),
                    "groups": group_norms,
                }
                if step % 100 == 0:
                    rec["holdout_r2"] = round(
                        evaluate(model, hold_loader, torch.device("cpu")).r2_velocity, 4
                    )
                log.append(rec)
                print(json.dumps(rec), flush=True)
            if step >= args.steps:
                break
    # Record the output path relative to the repo so the committed JSON carries
    # no machine-specific directories; outside the repo only the file name is kept.
    out = args.out.resolve()
    recorded = vars(args) | {"out": out.relative_to(REPO) if out.is_relative_to(REPO) else out.name}
    args.out.write_text(
        json.dumps(
            {
                "args": {k: str(v) for k, v in recorded.items()},
                "log": log,
                "seconds": round(time.time() - t0, 1),
            },
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
