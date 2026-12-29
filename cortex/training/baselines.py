"""Baseline decoders: Wiener filter (ridge), Kalman filter, bidirectional GRU, vanilla Transformer.

All of them read the windows and z-scored targets of the dataset the Cortex
model is scored on (NLBDataset sliding windows or TrialAlignedDataset trials),
as dense spike counts (dense_windows), so their R² values are directly
comparable. CausalGRU is a unidirectional GRU with a readout at every step,
trained on windows (through LastStep) or on streaming segments with a loss at
every step (StreamingSegments, fit_steps_on_holdout). BlockGRU is the same with
Cortex's residual GRU+MLP blocks.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from typing import Protocol, TypeVar, cast

import numpy as np
import torch
from torch import Tensor, nn
from torch.optim.lr_scheduler import LRScheduler
from torch.utils.data import DataLoader, Dataset, TensorDataset

from cortex.data.nlb import SessionData, rebin, training_segments
from cortex.models.config import CORTEX_XS
from cortex.models.perceiver import RecurrentBlock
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


class KalmanFilter(nn.Module):
    """Linear-Gaussian decoder (Wu et al. 2006): hand kinematics drive binned spike counts.

        x_k = A x_{k-1} + a + w,    w ~ N(0, W)
        z_k = H x_{k+lag} + h + q,  q ~ N(0, Q)

    x is the (state_dim,) kinematics at the end of step k, its first `behavior_dim`
    entries the decoded ones; z is the step's (n_neurons,) counts. The state before
    the first step is drawn from N(mean, cov) of the training states. With `lag` > 0
    counts lead the kinematics by that many steps: the filter then tracks the last
    lag + 1 states, so the estimate of x_k still uses every count up to step k. The
    fit is closed form; `shrinkage` in [0, 1] pulls Q towards its diagonal.
    """

    A: Tensor
    a: Tensor
    W: Tensor
    H: Tensor
    h: Tensor
    Q: Tensor
    mean: Tensor
    cov: Tensor

    def __init__(
        self,
        state_dim: int,
        n_neurons: int,
        behavior_dim: int = 2,
        lag: int = 0,
        shrinkage: float = 0.0,
        sqrt_counts: bool = False,
    ) -> None:
        super().__init__()
        if not 0.0 <= shrinkage <= 1.0 or lag < 0:
            raise ValueError(f"need shrinkage in [0, 1] and lag >= 0, got {shrinkage}, {lag}")
        self.behavior_dim, self.lag = behavior_dim, lag
        self.shrinkage, self.sqrt_counts = shrinkage, sqrt_counts
        d, n = state_dim, n_neurons
        for name, shape in {
            "A": (d, d),
            "a": (d,),
            "W": (d, d),
            "H": (n, d),
            "h": (n,),
            "Q": (n, n),
            "mean": (d,),
            "cov": (d, d),
        }.items():
            self.register_buffer(name, torch.zeros(shape, dtype=torch.float64))

    def _observed(self, counts: Tensor) -> Tensor:
        z = counts.to(torch.float64)
        return z.sqrt() if self.sqrt_counts else z

    @torch.no_grad()
    def fit_closed_form(self, sequences: Iterable[tuple[Tensor, Tensor]]) -> None:
        """Maximum likelihood from (K, state_dim) states and (K, n_neurons) counts of
        consecutive steps, one pair per sequence: two least-squares regressions with
        an intercept, their residual covariances, and the mean and covariance of the states."""
        d, n = self.H.shape[1], self.H.shape[0]
        # Second moments of (x_{k-1}, 1, x_k) and of (x_{k+lag}, 1, z_k), summed over sequences.
        trans, obs = (torch.zeros(m, m, dtype=torch.float64) for m in (2 * d + 1, d + 1 + n))
        for states, counts in sequences:
            x, one = states.to(torch.float64), torch.ones(len(states), 1, dtype=torch.float64)
            t = torch.cat([x[:-1], one[1:], x[1:]], dim=1)
            m = len(x) - self.lag
            o = torch.cat([x[self.lag :], one[self.lag :], self._observed(counts)[:m]], dim=1)
            trans += t.T @ t
            obs += o.T @ o

        def regress(moments: Tensor) -> tuple[Tensor, Tensor, Tensor]:
            xx, xy, yy = (
                moments[: d + 1, : d + 1],
                moments[: d + 1, d + 1 :],
                moments[d + 1 :, d + 1 :],
            )
            coef = torch.linalg.solve(xx, xy)
            resid = (yy - coef.T @ xy) / moments[d, d]
            return coef[:d].T, coef[d], (resid + resid.T) / 2

        for name, value in zip("AaW", regress(trans), strict=True):
            getattr(self, name).copy_(value)
        for name, value in zip("HhQ", regress(obs), strict=True):
            getattr(self, name).copy_(value)
        self.Q.copy_((1 - self.shrinkage) * self.Q + self.shrinkage * self.Q.diag().diag())
        self.mean.copy_(obs[d, :d] / obs[d, d])
        self.cov.copy_(obs[:d, :d] / obs[d, d] - torch.outer(self.mean, self.mean))

    @torch.no_grad()
    def filter(self, counts: Tensor) -> Tensor:
        """(B, K, n_neurons) counts from the prior -> (B, K, behavior_dim) float64
        posterior means; the output at step k reads the counts of steps <= k."""
        d, s = len(self.a), len(self.a) * (self.lag + 1)
        # Tracked state: (x_{k+lag}, ..., x_k). The newest block moves, the others shift down.
        A = torch.zeros(s, s, dtype=torch.float64)
        A[:d, :d] = self.A
        A[d:, :-d] = torch.eye(s - d, dtype=torch.float64)
        W = nn.functional.pad(self.W, (0, s - d, 0, s - d))
        a = nn.functional.pad(self.a, (0, s - d))
        mean, P = self.mean.repeat(self.lag + 1), self.cov.repeat(self.lag + 1, self.lag + 1)
        for _ in range(self.lag):
            mean, P = A @ mean + a, A @ P @ A.T + W
        # Counts enter only through H' Q^-1 (z - h), so every update is an s x s solve:
        # gain = P H' (H P H' + Q)^-1 = (I + P H' Q^-1 H)^-1 P H' Q^-1.
        QiH = torch.linalg.solve(self.Q, self.H)
        info = nn.functional.pad((self._observed(counts) - self.h) @ QiH, (0, s - d))
        J = nn.functional.pad(self.H.T @ QiH, (0, s - d, 0, s - d))
        eye = torch.eye(s, dtype=torch.float64)
        x = mean.expand(len(counts), s)
        out = []
        for k in range(counts.shape[1]):
            if k:
                x, P = x @ A.T + a, A @ P @ A.T + W
            P = torch.linalg.solve(eye + P @ J, P)
            P = (P + P.T) / 2
            x = x + (info[:, k] - x @ J) @ P
            out.append(x[:, s - d : s - d + self.behavior_dim])
        return torch.stack(out, dim=1)

    def forward(self, x: Tensor) -> Tensor:
        """(B, K, n_neurons) counts -> (B, behavior_dim) float32 estimate at the last step"""
        return self.filter(x)[:, -1].float()


class GRUDecoder(nn.Module):
    """Bidirectional GRU over time bins; decodes from the output at the final step.

    At that step the backward direction has read only the last bin, so the
    readout gets the whole window through the forward half alone. That is a
    weak use of the backward half, not a causality leak: both see only the
    window. Kept as is because the committed baseline numbers were trained so.
    """

    def __init__(
        self,
        n_neurons: int,
        hidden_dim: int,
        num_layers: int,
        behavior_dim: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.gru = nn.GRU(
            n_neurons,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Linear(2 * hidden_dim, behavior_dim)

    def forward(self, x: Tensor) -> Tensor:
        """(B, T, n_neurons) -> (B, behavior_dim)"""
        out: Tensor = self.head(self.gru(x)[0][:, -1])
        return out


class CausalGRU(nn.Module):
    """Unidirectional GRU with a readout at every step: output g sees inputs <= g."""

    def __init__(
        self, n_neurons: int, hidden: int = 128, layers: int = 2, dropout: float = 0.1
    ) -> None:
        super().__init__()
        self.gru = nn.GRU(n_neurons, hidden, layers, batch_first=True, dropout=dropout)
        self.head = nn.Linear(hidden, 2)

    def forward(self, x: Tensor) -> Tensor:
        """(B, T, N) -> (B, T, 2)"""
        out: Tensor = self.head(self.gru(x)[0])
        return out


class BlockGRU(nn.Module):
    """Cortex's residual GRU+MLP blocks on binned counts: a linear input layer, the blocks,
    a LayerNorm and a readout at every step. Output g sees inputs <= g."""

    def __init__(
        self, n_neurons: int, hidden: int = 256, layers: int = 3, dropout: float = 0.1
    ) -> None:
        super().__init__()
        config = CORTEX_XS.model_copy(update={"latent_dim": hidden, "dropout": dropout})
        self.input_proj = nn.Linear(n_neurons, hidden)
        self.blocks = nn.Sequential(*(RecurrentBlock(config) for _ in range(layers)))
        self.norm = nn.LayerNorm(hidden)
        self.head = nn.Linear(hidden, 2)

    def forward(self, x: Tensor) -> Tensor:
        """(B, T, N) -> (B, T, 2)"""
        out: Tensor = self.head(self.norm(self.blocks(self.input_proj(x))))
        return out


class LastStep(nn.Module):
    """A per-step decoder read at its last step: (B, T, N) -> (B, D), a windowed decoder."""

    def __init__(self, inner: nn.Module) -> None:
        super().__init__()
        self.inner = inner

    def forward(self, x: Tensor) -> Tensor:
        out: Tensor = self.inner(x)[:, -1]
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
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.input_proj = nn.Linear(n_neurons, hidden_dim)
        self.cls_token = nn.Parameter(torch.randn(1, 1, hidden_dim) * 0.02)
        self.pos_emb = nn.Embedding(max_time_bins + 1, hidden_dim)
        layer = nn.TransformerEncoderLayer(
            hidden_dim,
            num_heads,
            dim_feedforward=4 * hidden_dim,
            dropout=dropout,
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


class WindowDataset(Protocol):
    """What dense_windows reads: NLBDataset and TrialAlignedDataset both qualify."""

    targets_normalized: np.ndarray

    def __len__(self) -> int: ...

    def window_counts(self, idx: int) -> np.ndarray: ...


def dense_windows(ds: WindowDataset, rebin_factor: int = 1) -> tuple[Tensor, Tensor]:
    """Every window of a single-session dataset as dense counts, with its targets.

    Returns (N, T // rebin_factor, n_neurons) float32 counts, summed over
    `rebin_factor` native bins, and (N, D) float32 z-scored targets.
    """
    x = np.stack([rebin(ds.window_counts(i), rebin_factor) for i in range(len(ds))])
    return torch.from_numpy(x.astype(np.float32)), torch.from_numpy(ds.targets_normalized)


class LazyDenseWindows(Dataset[tuple[Tensor, Tensor]]):
    """dense_windows one window at a time: for sets too large to hold densely
    (e.g. 5 ms-stride train windows, ~10x the 50 ms set)."""

    def __init__(self, ds: WindowDataset, rebin_factor: int = 1) -> None:
        self.ds, self.rebin_factor = ds, rebin_factor
        self.targets = torch.from_numpy(ds.targets_normalized)

    def __len__(self) -> int:
        return len(self.ds)

    def __getitem__(self, idx: int) -> tuple[Tensor, Tensor]:
        x = rebin(self.ds.window_counts(idx), self.rebin_factor).astype(np.float32)
        return torch.from_numpy(x), self.targets[idx]


@dataclass
class StreamingSegments:
    """Random training segments of one session for a per-step decoder.

    A segment is `seg_steps` input steps of `rebin_factor` native bins, starting
    at a bin that keeps the whole segment clear of holdout, val and test trials
    (training_segments). Step g's target is the velocity in the last native bin
    of step g (the sliding-window convention), z-scored with the train-trial
    statistics; `target_ok` is False outside train trials and where velocity is
    unlabelled, and those steps carry no loss.
    """

    counts: np.ndarray  # (T, N) native-bin spike counts
    target: np.ndarray  # (T, D) float32 z-scored velocity, 0 where not target_ok
    target_ok: np.ndarray  # (T, D) bool
    starts: np.ndarray  # (S,) clean segment starts, native bins
    seg_steps: int
    rebin_factor: int

    @classmethod
    def from_session(
        cls,
        session: SessionData,
        behavior_mean: np.ndarray,
        behavior_std: np.ndarray,
        seg_steps: int,
        rebin_factor: int,
        holdout_frac: float,
        holdout_seed: int,
    ) -> StreamingSegments:
        starts, train_bin = training_segments(
            session,
            seg_steps * rebin_factor,
            holdout_frac=holdout_frac,
            holdout_seed=holdout_seed,
        )
        if not len(starts):
            raise ValueError(
                f"no clean {seg_steps * rebin_factor}-bin segment: every span of that length "
                "touches a holdout, val or test trial; use shorter segments"
            )
        target = ((session.behavior - behavior_mean) / behavior_std).astype(np.float32)
        target_ok = train_bin[:, None] & np.isfinite(target)
        return cls(
            session.bin_counts, np.nan_to_num(target), target_ok, starts, seg_steps, rebin_factor
        )

    def sample(self, rng: np.random.Generator, batch_size: int) -> tuple[Tensor, Tensor, Tensor]:
        """(B, seg_steps, N) float32 inputs, (B, seg_steps, D) targets and their mask."""
        f = self.rebin_factor
        s = rng.choice(self.starts, size=batch_size)
        length = self.seg_steps * f
        x = np.stack([rebin(self.counts[a : a + length], f) for a in s]).astype(np.float32)
        idx = s[:, None] + (np.arange(self.seg_steps) * f + f - 1)[None, :]
        return (
            torch.from_numpy(x),
            torch.from_numpy(self.target[idx]),
            torch.from_numpy(self.target_ok[idx]),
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


def lazy_dense_loader(
    ds: WindowDataset, rebin_factor: int, batch_size: int, shuffle: bool = True
) -> DataLoader[tuple[Tensor, Tensor]]:
    """dense_loader over LazyDenseWindows: the same DenseBatch, built per batch."""
    return DataLoader(
        LazyDenseWindows(ds, rebin_factor),
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=_collate_pairs,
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


Batch = tuple[Tensor, Tensor, Tensor | None]  # inputs, targets, mask of scored targets (or None)


def fit_steps_on_holdout(
    model: M,
    next_batch: Callable[[], Batch],
    score: Callable[[M], float],
    lr: float,
    steps: int,
    eval_every: int,
    select_best: bool = True,
    weight_decay: float = 0.01,
    grad_clip: float | None = None,
    make_scheduler: Callable[[torch.optim.Optimizer], LRScheduler] | None = None,
    betas: tuple[float, float] = (0.9, 0.999),
) -> tuple[M, int, float, list[float]]:
    """AdamW on MSE for `steps` optimizer steps (masked to the scored targets
    when the batch has a mask), calling `score` every `eval_every` steps and at
    the last one. Returns the model at the best-scoring eval (the last one if
    not `select_best`), that eval's step and score, and every eval's score.
    By default the learning rate is constant and gradients are not clipped;
    `grad_clip` is a maximum gradient norm and `make_scheduler` builds a
    per-step schedule around `lr`.

    The step-count analogue of fit_on_holdout, for budgets set in samples or
    compute rather than epochs. Trains where the model is: `next_batch` and `score`
    must use the same device.
    """
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay, betas=betas)
    scheduler = make_scheduler(opt) if make_scheduler else None
    best: tuple[float, int, dict[str, Tensor]] = (float("-inf"), 0, {})
    curve: list[float] = []
    for step in range(steps):
        model.train()
        x, y, ok = next_batch()
        out = model(x)
        loss = nn.functional.mse_loss(out, y) if ok is None else ((out - y) ** 2)[ok].mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if grad_clip is not None:
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        opt.step()
        if scheduler is not None:
            scheduler.step()
        if (step + 1) % eval_every == 0 or step + 1 == steps:
            curve.append(score(model))
            log.info("baseline_step_eval", model=type(model).__name__, step=step + 1, r2=curve[-1])
            if select_best and curve[-1] > best[0]:
                state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                best = (curve[-1], step + 1, state)
    if not select_best:
        return model, steps, curve[-1], curve
    model.load_state_dict(best[2])
    return model, best[1], best[0], curve


def cycle(loader: Iterable[DenseBatch]) -> Iterator[Batch]:
    """Endless (inputs, targets, None) batches from a loader, reshuffled every pass."""
    while True:
        for b in loader:
            yield b.features, b.behavior, None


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
