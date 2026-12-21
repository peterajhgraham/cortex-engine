"""Baseline decoders: Wiener filter (ridge), bidirectional GRU, vanilla Transformer.

All three read dense (B, T, N) spike-count windows built from the same
NLBDataset windows and z-scoring as the Cortex models, so their R² values
are directly comparable.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import TypeVar, cast

import numpy as np
import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader, Dataset, TensorDataset

from cortex.data.nlb import NLBDataset
from cortex.training.eval import r2_score
from cortex.utils.logging import get_logger

log = get_logger(__name__)

M = TypeVar("M", bound=nn.Module)


# ── Models ────────────────────────────────────────────────────────────────────


class WienerFilter(nn.Module):
    """Ridge linear decoder over flattened (lag, neuron) features, fit in closed form."""

    def __init__(self, n_features: int, behavior_dim: int, alpha: float = 1.0) -> None:
        super().__init__()
        self.linear = nn.Linear(n_features, behavior_dim)
        self.alpha = alpha

    def forward(self, x: Tensor) -> Tensor:
        """(B, n_features) -> (B, behavior_dim)"""
        out: Tensor = self.linear(x)
        return out

    @torch.no_grad()
    def fit_closed_form(self, X: Tensor, Y: Tensor) -> None:
        """Ridge with an unpenalized intercept: center, solve, then set the bias.

        W = (Xc^T Xc + alpha I)^-1 Xc^T Yc,  b = mean(Y) - mean(X) W

        Spike-rate features are all non-negative, so without the intercept the
        weights would also have to model the target's offset.
        """
        x_mean, y_mean = X.mean(dim=0), Y.mean(dim=0)
        Xc, Yc = X - x_mean, Y - y_mean
        eye = torch.eye(X.shape[1], device=X.device, dtype=X.dtype)
        W = torch.linalg.solve(Xc.T @ Xc + self.alpha * eye, Xc.T @ Yc)
        self.linear.weight.copy_(W.T)
        self.linear.bias.copy_(y_mean - x_mean @ W)


class GRUDecoder(nn.Module):
    """Bidirectional GRU over time bins; decodes from the final step."""

    def __init__(self, n_neurons: int, hidden_dim: int, num_layers: int, behavior_dim: int) -> None:
        super().__init__()
        self.gru = nn.GRU(
            n_neurons,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=0.1 if num_layers > 1 else 0.0,
        )
        self.head = nn.Linear(2 * hidden_dim, behavior_dim)

    def forward(self, x: Tensor) -> Tensor:
        """(B, T, n_neurons) -> (B, behavior_dim)"""
        out: Tensor = self.head(self.gru(x)[0][:, -1])
        return out


class VanillaTransformer(nn.Module):
    """Pre-norm transformer encoder with one token per time bin and a [CLS] readout."""

    def __init__(
        self,
        n_neurons: int,
        hidden_dim: int,
        num_layers: int,
        num_heads: int,
        max_time_bins: int,
        behavior_dim: int,
    ) -> None:
        super().__init__()
        self.input_proj = nn.Linear(n_neurons, hidden_dim)
        self.cls_token = nn.Parameter(torch.randn(1, 1, hidden_dim) * 0.02)
        self.pos_emb = nn.Embedding(max_time_bins + 1, hidden_dim)
        layer = nn.TransformerEncoderLayer(
            hidden_dim,
            num_heads,
            dim_feedforward=4 * hidden_dim,
            batch_first=True,
            norm_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers, enable_nested_tensor=False)
        self.head = nn.Linear(hidden_dim, behavior_dim)

    def forward(self, x: Tensor) -> Tensor:
        """(B, T, n_neurons) -> (B, behavior_dim)"""
        h = torch.cat([self.cls_token.expand(len(x), -1, -1), self.input_proj(x)], dim=1)
        h = h + self.pos_emb(torch.arange(h.shape[1], device=x.device))
        out: Tensor = self.head(self.encoder(h)[:, 0])
        return out


# ── Dense windows ─────────────────────────────────────────────────────────────


@dataclass
class DenseBatch:
    features: Tensor  # (B, T, N) float32 spike counts
    behavior: Tensor  # (B, behavior_dim) z-scored targets


class DenseWindowDataset(Dataset[DenseBatch]):
    """Dense (window_bins, total_neurons) view of an NLBDataset's windows and targets."""

    def __init__(self, nlb: NLBDataset) -> None:
        self.nlb = nlb
        self.total_neurons = sum(s.bin_counts.shape[1] for s in nlb.sessions)

    def __len__(self) -> int:
        return len(self.nlb)

    def __getitem__(self, idx: int) -> DenseBatch:
        session_idx, start, end = self.nlb._windows[idx]
        s = self.nlb.sessions[session_idx]
        window = s.bin_counts[start:end]
        features = torch.zeros(self.nlb.window_bins, self.total_neurons)
        features[:, s.neuron_id_offset : s.neuron_id_offset + window.shape[1]] = torch.from_numpy(
            window.astype(np.float32)
        )
        target = (s.behavior[end - 1] - self.nlb._behavior_mean) / self.nlb._behavior_std
        return DenseBatch(features, torch.from_numpy(target.astype(np.float32)))


def collate_dense(batch: list[DenseBatch]) -> DenseBatch:
    return DenseBatch(
        torch.stack([b.features for b in batch]), torch.stack([b.behavior for b in batch])
    )


def _collate_pairs(items: list[tuple[Tensor, Tensor]]) -> DenseBatch:
    features, targets = zip(*items, strict=True)
    return DenseBatch(torch.stack(features), torch.stack(targets))


def dense_loader(
    features: Tensor, targets: Tensor, batch_size: int, shuffle: bool = True
) -> DataLoader[tuple[Tensor, ...]]:
    """Loader over in-memory (N, T, n_neurons) windows and (N, D) targets; yields DenseBatch."""
    return DataLoader(
        TensorDataset(features, targets),
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=_collate_pairs,
    )


def make_dense_loader(
    nlb: NLBDataset, batch_size: int, shuffle: bool = True
) -> DataLoader[DenseBatch]:
    return DataLoader(
        DenseWindowDataset(nlb), batch_size=batch_size, shuffle=shuffle, collate_fn=collate_dense
    )


# ── Wiener features and fitting ───────────────────────────────────────────────


def history_features(window_counts: np.ndarray, n_history_bins: int) -> np.ndarray:
    """(T, N) counts -> (n_history_bins * N,) mean rate per (history chunk, neuron).

    Chunks the window in time so the decoder sees *when* neurons fired, not
    only how much; n_history_bins=1 is plain window-mean rates. Chunk-major.
    """
    T, N = window_counts.shape
    if n_history_bins <= 0 or T % n_history_bins:
        raise ValueError(f"n_history_bins={n_history_bins} must be positive and divide T={T}")
    chunks = window_counts.astype(np.float32).reshape(n_history_bins, T // n_history_bins, N)
    return cast(np.ndarray, chunks.mean(axis=1).reshape(-1))


def ridge_cv(
    X: Tensor,
    Y: Tensor,
    alphas: Iterable[float],
    n_folds: int = 5,
    seed: int = 0,
    groups: np.ndarray | None = None,
    score_mask: np.ndarray | None = None,
) -> tuple[float, dict[float, float]]:
    """Choose alpha by k-fold CV R² on the training data; returns (best alpha, {alpha: CV R²}).

    groups: optional (N,) group id per row (e.g. trial). Folds then split whole
        groups, so overlapping windows of one trial never sit on both sides.
    score_mask: optional (N,) bool; fold R² is computed only on these rows
        (e.g. the evaluation offset), while fitting uses every row.
    """
    if len(X) < n_folds:
        raise ValueError(f"need at least n_folds={n_folds} samples, got {len(X)}")
    rng = np.random.default_rng(seed)
    if groups is None:
        folds = torch.chunk(torch.from_numpy(rng.permutation(len(X))), n_folds)
    else:
        fold_of_group = {g: k % n_folds for k, g in enumerate(rng.permutation(np.unique(groups)))}
        fold = np.array([fold_of_group[g] for g in groups])
        folds = tuple(torch.from_numpy(np.flatnonzero(fold == k)) for k in range(n_folds))
    scored = None if score_mask is None else torch.from_numpy(np.asarray(score_mask, dtype=bool))
    scores: dict[float, float] = {}
    for alpha in alphas:
        fold_r2 = []
        for k, val_idx in enumerate(folds):
            train_idx = torch.cat([f for j, f in enumerate(folds) if j != k])
            model = WienerFilter(X.shape[1], Y.shape[1], alpha)
            model.fit_closed_form(X[train_idx], Y[train_idx])
            if scored is not None:
                val_idx = val_idx[scored[val_idx]]
            with torch.no_grad():
                fold_r2.append(r2_score(Y[val_idx], model(X[val_idx])))
        scores[float(alpha)] = float(np.mean(fold_r2))
    return max(scores, key=scores.__getitem__), scores


def _stack(loader: Iterable[DenseBatch]) -> tuple[Tensor, Tensor]:
    batches = list(loader)
    return torch.cat([b.features for b in batches]), torch.cat([b.behavior for b in batches])


@torch.no_grad()
def fit_wiener(
    train_loader: Iterable[DenseBatch],
    val_loader: Iterable[DenseBatch],
    *,
    behavior_dim: int,
    alpha: float = 1.0,
) -> tuple[WienerFilter, float]:
    """Fit ridge on flattened (T * N) windows; returns (model, val R²)."""
    X, Y = _stack(train_loader)
    model = WienerFilter(X[0].numel(), behavior_dim, alpha)
    model.fit_closed_form(X.flatten(1), Y)
    X_val, Y_val = _stack(val_loader)
    r2 = r2_score(Y_val, model(X_val.flatten(1)))
    log.info("wiener_baseline_done", r2=r2, n_train=len(X))
    return model, r2


# ── Gradient-trained baselines ────────────────────────────────────────────────


def train_gru(
    train_loader: Iterable[DenseBatch],
    val_loader: Iterable[DenseBatch],
    *,
    n_neurons: int,
    behavior_dim: int,
    hidden_dim: int = 128,
    num_layers: int = 2,
    lr: float = 1e-3,
    epochs: int = 20,
    device: torch.device | None = None,
) -> tuple[GRUDecoder, float]:
    model = GRUDecoder(n_neurons, hidden_dim, num_layers, behavior_dim)
    return _train(model, train_loader, val_loader, lr, epochs, device)


def train_transformer(
    train_loader: Iterable[DenseBatch],
    val_loader: Iterable[DenseBatch],
    *,
    n_neurons: int,
    behavior_dim: int,
    hidden_dim: int = 128,
    num_layers: int = 4,
    num_heads: int = 4,
    max_time_bins: int = 1024,
    lr: float = 1e-3,
    epochs: int = 20,
    device: torch.device | None = None,
) -> tuple[VanillaTransformer, float]:
    model = VanillaTransformer(
        n_neurons, hidden_dim, num_layers, num_heads, max_time_bins, behavior_dim
    )
    return _train(model, train_loader, val_loader, lr, epochs, device)


def _train(
    model: M,
    train_loader: Iterable[DenseBatch],
    val_loader: Iterable[DenseBatch],
    lr: float,
    epochs: int,
    device: torch.device | None,
) -> tuple[M, float]:
    """AdamW on MSE for `epochs` passes; returns (model, val R²)."""
    device = device or torch.device("cpu")
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    for epoch in range(epochs):
        _epoch(model, train_loader, opt, device, epoch)
    r2 = r2_score(*predict(model, val_loader, device))
    log.info("baseline_val", model=type(model).__name__, r2=r2)
    return model, r2


def fit_on_holdout(
    model: M,
    train_loader: Iterable[DenseBatch],
    holdout_loader: Iterable[DenseBatch],
    lr: float,
    max_epochs: int,
    device: torch.device | None = None,
) -> tuple[M, int, float]:
    """AdamW on MSE for up to `max_epochs` passes, scoring the holdout after each;
    returns the model at the best holdout epoch, that epoch (1-based) and its R²."""
    device = device or torch.device("cpu")
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    best: tuple[float, int, dict[str, Tensor]] = (float("-inf"), 0, {})
    for epoch in range(max_epochs):
        _epoch(model, train_loader, opt, device, epoch)
        r2 = r2_score(*predict(model, holdout_loader, device))
        log.info("baseline_holdout", model=type(model).__name__, epoch=epoch + 1, r2=r2)
        if r2 > best[0]:
            state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            best = (r2, epoch + 1, state)
    model.load_state_dict(best[2])
    return model, best[1], best[0]


def _epoch(
    model: nn.Module,
    loader: Iterable[DenseBatch],
    opt: torch.optim.Optimizer,
    device: torch.device,
    epoch: int,
) -> None:
    model.train()
    loss_fn, losses = nn.MSELoss(), []
    for batch in loader:
        loss = loss_fn(model(batch.features.to(device)), batch.behavior.to(device))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    log.info(
        "baseline_epoch", model=type(model).__name__, epoch=epoch, train_loss=float(np.mean(losses))
    )


@torch.no_grad()
def predict(
    model: nn.Module, loader: Iterable[DenseBatch], device: torch.device
) -> tuple[Tensor, Tensor]:
    """(targets, predictions) of `model` over `loader`, on CPU, in loader order."""
    model.eval()
    pairs = [(b.behavior, model(b.features.to(device)).cpu()) for b in loader]
    return torch.cat([t for t, _ in pairs]), torch.cat([p for _, p in pairs])
