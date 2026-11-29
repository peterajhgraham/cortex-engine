"""Accelerator selection: CUDA, then MPS, then CPU."""

from __future__ import annotations

import os

import torch

from cortex.utils.logging import get_logger

log = get_logger(__name__)


def select_device(preference: str = "auto", local_rank: int = 0) -> torch.device:
    """Resolve "auto" | "cuda" | "mps" | "cpu" to an available torch.device.

    An explicit request for an unavailable backend falls back to CPU (never to
    the other accelerator), with a warning.
    """
    pref = preference.lower()
    if pref in ("auto", "cuda") and torch.cuda.is_available():
        device = torch.device(f"cuda:{local_rank}")
    elif pref in ("auto", "mps") and _mps_ready():
        # Ops without an MPS kernel fall back to CPU instead of raising.
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
        device = torch.device("mps")
    else:
        if pref not in ("auto", "cpu"):
            log.warning("device_unavailable_using_cpu", requested=pref)
        device = torch.device("cpu")
    log.info("device_selected", device=str(device), preference=pref)
    return device


def _mps_ready() -> bool:
    mps = getattr(torch.backends, "mps", None)
    return bool(mps and mps.is_available() and mps.is_built())
