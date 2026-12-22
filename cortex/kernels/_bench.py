"""Shared harness of the kernel benchmarks (bench_*.py): timer, CUDA guard, run metadata."""

from __future__ import annotations

import importlib.util
import sys
import time
from collections.abc import Callable
from typing import Any

import torch

from cortex.utils.logging import get_logger

TRITON_AVAILABLE = importlib.util.find_spec("triton") is not None

_REQUIRES_CUDA = """\
{name}: CUDA required.
Triton kernels run only on CUDA devices; Triton does not support Apple Metal
(MPS) or CPU. To profile the PyTorch reference path on any device:
    python scripts/profile_inference.py --device auto
"""

log = get_logger(__name__)


def median_ms(
    fn: Callable[..., Any], args: tuple[Any, ...], *, warmup: int = 25, iters: int = 100
) -> float:
    """Median milliseconds per call, each call fenced by torch.cuda.synchronize()."""
    for _ in range(warmup):
        fn(*args)
    torch.cuda.synchronize()

    times: list[float] = []
    for _ in range(iters):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn(*args)
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000)

    times.sort()
    return times[len(times) // 2]


def require_cuda_and_triton(name: str) -> None:
    """Exit with status 1 and an explanation unless the kernel path can run."""
    if not torch.cuda.is_available():
        log.error("cuda_required", detail=_REQUIRES_CUDA.format(name=name))
        sys.exit(1)
    if not TRITON_AVAILABLE:
        log.error("triton_unavailable", detail="Triton not installed; cannot benchmark kernels.")
        sys.exit(1)


def run_metadata() -> dict[str, Any]:
    """What a result was measured with: date, GPU, and the software stack."""
    import triton

    return {
        "measured": time.strftime("%Y-%m-%d"),
        "device": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "triton": triton.__version__,
    }
