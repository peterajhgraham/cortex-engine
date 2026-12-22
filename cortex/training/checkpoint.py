"""Checkpoints in a directory: one file in a single process, sharded under
torch.distributed (DCP: each rank writes its shards, and loading can reshard
to a different world size). load_checkpoint detects which layout is present.

They hold model weights, optimizer state and the TrainState, but not the LR
scheduler, the sampler epoch position or the RNG states, and no entry point
resumes from them: they are snapshots for inspection and loading weights, not
resumable training state.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict
from torch.distributed.checkpoint.state_dict_loader import load as dcp_load
from torch.distributed.checkpoint.state_dict_saver import save as dcp_save

from cortex.utils.logging import get_logger

log = get_logger(__name__)

_FILE = "checkpoint.pt"
_SHARDS = "shards"
_STATE = "train_state.pt"


def _distributed() -> bool:
    return dist.is_initialized() and dist.get_world_size() > 1


def save_checkpoint(
    path: Path, model: nn.Module, optimizer: torch.optim.Optimizer, train_state: dict[str, Any]
) -> None:
    """Save model, optimizer and train_state under `path`.

    Call on EVERY rank when distributed: the sharded save is a collective.
    """
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    if _distributed():
        model_sd, optim_sd = get_state_dict(model, optimizer)
        dcp_save({"model": model_sd, "optim": optim_sd}, checkpoint_id=str(path / _SHARDS))
        if dist.get_rank() == 0:
            torch.save(train_state, path / _STATE)
    else:
        state = {"model": model.state_dict(), "optim": optimizer.state_dict(), "state": train_state}
        torch.save(state, path / _FILE)
    log.info("checkpoint_saved", path=str(path), sharded=_distributed())


def load_checkpoint(
    path: Path, model: nn.Module, optimizer: torch.optim.Optimizer | None = None
) -> dict[str, Any]:
    """Load a checkpoint saved by save_checkpoint; returns its train_state."""
    path = Path(path)
    if (path / _FILE).exists():
        ckpt = torch.load(path / _FILE, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"])
        if optimizer is not None:
            optimizer.load_state_dict(ckpt["optim"])
        state: dict[str, Any] = ckpt.get("state", {})
        return state

    if not (path / _SHARDS).exists():
        raise FileNotFoundError(f"No checkpoint at {path}")
    if not dist.is_initialized():
        raise RuntimeError(f"sharded checkpoint at {path} needs torch.distributed initialized")

    optimizers = [] if optimizer is None else [optimizer]
    model_sd, optim_sd = get_state_dict(model, optimizers)
    sd: dict[str, Any] = {"model": model_sd, "optim": optim_sd}
    dcp_load(sd, checkpoint_id=str(path / _SHARDS))
    set_state_dict(model, optimizers, model_state_dict=sd["model"], optim_state_dict=sd["optim"])
    state_file = path / _STATE
    loaded: dict[str, Any] = (
        torch.load(state_file, map_location="cpu", weights_only=False)
        if state_file.exists()
        else {}
    )
    return loaded
