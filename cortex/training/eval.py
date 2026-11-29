"""Evaluation: R² on hand velocity (the NLB MC_Maze headline metric)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader

from cortex.utils.logging import get_logger

log = get_logger(__name__)

_EVENT_KEYS = ("neuron_ids", "time_bins", "values", "batch_indices")


@dataclass
class EvalResults:
    r2_velocity: float
    mse_velocity: float
    masked_spike_accuracy: float | None
    n_samples: int

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def r2_score(y_true: Tensor, y_pred: Tensor) -> float:
    """R² averaged over output dimensions (one R² per behavioral channel, as in NLB)."""
    return float(r2_score_per_dim(y_true, y_pred).mean())


def r2_score_per_dim(y_true: Tensor, y_pred: Tensor) -> Tensor:
    """(N, D) or (N,) -> (D,) R² per dimension; a constant target scores 0."""
    if y_true.shape != y_pred.shape:
        raise ValueError(f"shape mismatch: {y_true.shape} vs {y_pred.shape}")
    if y_true.ndim == 1:
        y_true, y_pred = y_true[:, None], y_pred[:, None]
    ss_res = ((y_true - y_pred) ** 2).sum(dim=0)
    ss_tot = ((y_true - y_true.mean(dim=0)) ** 2).sum(dim=0)
    r2 = 1 - ss_res / ss_tot.clamp(min=1e-12)
    return torch.where(ss_tot < 1e-12, torch.zeros_like(r2), r2)


@torch.no_grad()
def evaluate(
    model: nn.Module, loader: DataLoader[dict[str, Tensor]], device: torch.device
) -> EvalResults:
    """Behavior R² / MSE over the whole loader, plus masked-spike accuracy if available."""
    model.eval()
    preds, targets = [], []
    correct = total = 0
    for batch in loader:
        out = model(*(batch[k].to(device) for k in _EVENT_KEYS), return_aux=True)
        preds.append(out["behavior"].float().cpu())
        targets.append(batch["behavior"].float())  # labels stay on CPU
        if "masked_spike_logits" in out and "masked_spike_targets" in batch:
            hits = out["masked_spike_logits"].argmax(-1).cpu() == batch["masked_spike_targets"]
            correct, total = correct + int(hits.sum()), total + hits.numel()

    y_pred, y_true = torch.cat(preds), torch.cat(targets)
    results = EvalResults(
        r2_velocity=r2_score(y_true, y_pred),
        mse_velocity=float(((y_true - y_pred) ** 2).mean()),
        masked_spike_accuracy=correct / total if total else None,
        n_samples=len(y_true),
    )
    log.info("eval_complete", **results.as_dict())
    return results
