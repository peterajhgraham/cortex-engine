"""Two-process FSDP2 run of run_training_loop on CPU / gloo.

Checks what a sharded run hands back: every rank logs the same evals, and
rank 0's selected state is a full, unsharded state dict that loads into a bare
model and reproduces the holdout score it was chosen on.
"""

from __future__ import annotations

import json
import os
import socket
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

WORLD = 2


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _worker(rank: int, port: int, out_dir: str) -> None:
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=WORLD)
    try:
        import numpy as np
        from omegaconf import OmegaConf
        from torch.utils.data import DataLoader
        from torch.utils.data.distributed import DistributedSampler

        from cortex.data.nlb import NLBDataset, SessionData, collate_events
        from cortex.models import CortexConfig, CortexModel
        from cortex.training.eval import evaluate
        from cortex.training.train import (
            TrainState,
            build_optimizer,
            build_scheduler,
            maybe_wrap_fsdp,
            run_training_loop,
        )

        config = CortexConfig(
            hidden_dim=64,
            num_layers=2,
            num_heads=2,
            num_latents=16,
            latent_dim=64,
            cross_attn_heads=2,
            max_neurons=64,
            max_time_bins=64,
            behavior_dim=2,
        )
        rng = np.random.default_rng(0)
        t = np.arange(400, dtype=np.float32) / 399.0
        session = SessionData(
            "synth",
            rng.poisson(lam=0.3, size=(400, 32)).astype(np.int32),
            np.stack([np.sin(t * 6.28), np.cos(t * 6.28)], axis=1).astype(np.float32),
            neuron_id_offset=0,
        )
        ds = NLBDataset([session], "train", 5, 100, 25, config.max_neurons)
        sampler = DistributedSampler(ds, num_replicas=WORLD, rank=rank, seed=0)
        train = DataLoader(ds, batch_size=4, sampler=sampler, collate_fn=collate_events)
        held = DataLoader(ds, batch_size=8, shuffle=False, collate_fn=collate_events)

        torch.manual_seed(0)
        model = maybe_wrap_fsdp(CortexModel(config), enable_mixed_precision=False)
        optimizer = build_optimizer(
            model, OmegaConf.create({"lr": 3e-3, "weight_decay": 0.0, "betas": [0.9, 0.95]})
        )
        cfg = OmegaConf.create(
            {
                "training": {
                    "grad_accum_steps": 1,
                    "max_steps": 6,
                    "behavior_loss_weight": 1.0,
                    "masked_spike_loss_weight": 0.0,
                    "grad_clip": 1.0,
                    "eval_every": 3,
                    "checkpoint_every": 0,
                }
            }
        )
        result = run_training_loop(
            model=model,
            optimizer=optimizer,
            scheduler=build_scheduler(optimizer, warmup_steps=1, max_steps=6),
            train_loader=train,
            val_loader=held,
            cfg=cfg,  # type: ignore[arg-type]
            state=TrainState(step=0, epoch=0, best_holdout_r2=float("-inf")),
            device=torch.device("cpu"),
            checkpoint_dir=None,
            wandb_run=None,
            holdout_loader=held,
            keep_best_state=True,
        )
        report: dict[str, object] = {"eval_log": result.eval_log}
        if rank == 0:
            assert result.best_state is not None
            bare = CortexModel(config)
            bare.load_state_dict(result.best_state)  # strict: full, unsharded keys and shapes
            report["reloaded_holdout_r2"] = evaluate(bare, held, torch.device("cpu")).r2_velocity
            report["best_holdout_r2"] = result.best_holdout_r2
        else:
            report["best_state_len"] = len(result.best_state or {})
        Path(out_dir, f"rank{rank}.json").write_text(json.dumps(report))
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_available(), reason="torch.distributed unavailable")
def test_fsdp_loop_returns_a_full_selected_state_on_rank0(tmp_path: Path) -> None:
    ctx = mp.get_context("spawn")
    port = _free_port()
    procs = [ctx.Process(target=_worker, args=(r, port, str(tmp_path))) for r in range(WORLD)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=180)
    hung = [p for p in procs if p.is_alive()]
    for p in hung:
        p.kill()
    assert not hung, "FSDP training loop deadlocked"
    assert all(p.exitcode == 0 for p in procs), [p.exitcode for p in procs]

    r0 = json.loads((tmp_path / "rank0.json").read_text())
    r1 = json.loads((tmp_path / "rank1.json").read_text())
    assert [e["step"] for e in r0["eval_log"]] == [3, 6]
    assert r0["eval_log"] == r1["eval_log"]
    assert r0["reloaded_holdout_r2"] == pytest.approx(r0["best_holdout_r2"], abs=1e-5)
    assert r1["best_state_len"] == 0
