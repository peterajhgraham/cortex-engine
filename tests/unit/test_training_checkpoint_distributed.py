"""Two-process sharded (DCP) checkpoint round trip on CPU / gloo.

Guards against the deadlock where only rank 0 called the collective dcp.save.
Each rank runs in its own process; a hang surfaces as a join timeout.
"""

from __future__ import annotations

import os
import socket
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn

WORLD = 2


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _worker(rank: int, port: int, ckpt_dir: str) -> None:
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=WORLD)
    try:
        from cortex.training.checkpoint import load_checkpoint
        from cortex.training.train import TrainState, _checkpoint

        torch.manual_seed(0)
        model = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 2))
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        model(torch.randn(4, 8)).sum().backward()
        opt.step()

        # Every rank calls _checkpoint, as run_training_loop now does.
        _checkpoint(Path(ckpt_dir), "t", model, opt, TrainState(7, 1, 0.5), wandb_run=None)

        fresh = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 2))
        state = load_checkpoint(Path(ckpt_dir) / "t", fresh)
        for a, b in zip(model.parameters(), fresh.parameters(), strict=True):
            assert torch.equal(a, b)
        assert state["step"] == 7
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_available(), reason="torch.distributed unavailable")
def test_sharded_checkpoint_all_ranks_no_deadlock(tmp_path: Path) -> None:
    ctx = mp.get_context("spawn")
    port = _free_port()
    procs = [
        ctx.Process(target=_worker, args=(r, port, str(tmp_path / "ckpt"))) for r in range(WORLD)
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=120)
    hung = [p for p in procs if p.is_alive()]
    for p in hung:
        p.kill()
    assert not hung, "checkpoint save/load deadlocked"
    assert all(p.exitcode == 0 for p in procs), [p.exitcode for p in procs]
    assert (tmp_path / "ckpt" / "t" / "shards").exists()
