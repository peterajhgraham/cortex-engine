"""Multi-session data for pretraining (design: docs/multi_session_pretraining.md).

Pieces:
    SessionSpec / SESSIONS   allow-list of recordings, keyed by DANDI asset id
    UnitRegistry             gives every session a contiguous block of rows in the
                             shared neuron-embedding table; append-only
    load_session             read one allowed NWB file (refuses `desc-test` files)
    pretrain_windows         sliding windows that avoid every MC_Maze val/test
                             trial and the MC_Maze holdout trials
    MultiSessionDataset      windows from many sessions as model samples
    build_manifest /
    assert_manifest_clean    record every span read and check it against MC_Maze val

Leakage rules enforced here (doc §3): MC_Maze val and test trials are never read,
the MC_Maze test file is never opened, MC_Maze holdout trials are excluded, and only
allow-listed files are loaded.
"""

from __future__ import annotations

import json
from collections.abc import Collection, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from cortex.data.nlb import (
    Sample,
    TrialAlignedSource,
    _sample,
    load_trial_aligned_source,
    rebin,
    unlabeled_windows,
    velocity_on_bin_grid,
)
from cortex.utils.logging import get_logger

log = get_logger(__name__)

MC_MAZE = "mc_maze"


@dataclass(frozen=True)
class SessionSpec:
    """One allow-listed recording (doc §1)."""

    name: str
    dandiset: str
    path: str  # relative to data_root
    asset_id: str
    subject: str
    date: str
    velocity_key: str = "hand_vel"


SESSIONS: dict[str, SessionSpec] = {
    s.name: s
    for s in (
        SessionSpec(
            MC_MAZE,
            "000128",
            "000128/sub-Jenkins/sub-Jenkins_ses-full_desc-train_behavior+ecephys.nwb",
            "26e85f09-39b7-480f-b337-278a8f034007",
            "Jenkins",
            "2009-09-25",
        ),
        SessionSpec(
            "mc_maze_large",
            "000138",
            "000138/sub-Jenkins/sub-Jenkins_ses-large_desc-train_behavior+ecephys.nwb",
            "e67b57b2-e9ad-4d95-b9e3-1262997360dc",
            "Jenkins",
            "2009-10-06",
        ),
        SessionSpec(
            "mc_maze_medium",
            "000139",
            "000139/sub-Jenkins/sub-Jenkins_ses-medium_desc-train_behavior+ecephys.nwb",
            "7ef450a8-8684-42e2-8598-cd38ca2b2e50",
            "Jenkins",
            "2009-09-29",
        ),
        SessionSpec(
            "mc_maze_small",
            "000140",
            "000140/sub-Jenkins/sub-Jenkins_ses-small_desc-train_behavior+ecephys.nwb",
            "7821971e-c6a4-4568-8773-1bfa205c13f8",
            "Jenkins",
            "2009-09-28",
        ),
        SessionSpec(
            "mc_rtt",
            "000129",
            "000129/sub-Indy/sub-Indy_desc-train_behavior+ecephys.nwb",
            "2ae6bf3c-788b-4ece-8c01-4b4a5680b25b",
            "Indy",
            "2017-02-02",
            velocity_key="finger_vel",
        ),
    )
}
TIER_A = ("mc_maze", "mc_maze_large", "mc_maze_medium", "mc_maze_small", "mc_rtt")


def check_allowed(spec: SessionSpec) -> None:
    """Refuse test files, unknown sessions, and other recordings of MC_Maze's day."""
    if "desc-test" in spec.path:
        raise ValueError(f"{spec.path}: test files are never opened")
    if SESSIONS.get(spec.name) != spec:
        raise ValueError(f"{spec.name} is not in the allow-list")
    mc = SESSIONS[MC_MAZE]
    if spec.name != MC_MAZE and (spec.subject, spec.date) == (mc.subject, mc.date):
        raise ValueError(f"{spec.name} is another recording of MC_Maze's session")


# ── Unit registry ─────────────────────────────────────────────────────────────


@dataclass
class UnitRegistry:
    """Rows of the shared neuron table, one contiguous block per session.

    Append-only: adding a session never renumbers existing rows, so a
    checkpoint's rows keep their meaning when it is fine-tuned on a new session.
    """

    sessions: list[tuple[str, int]] = field(default_factory=list)  # (name, n_units)

    def append(self, name: str, n_units: int) -> None:
        if name in self.names:
            raise ValueError(f"{name} is already registered")
        self.sessions.append((name, n_units))

    @property
    def names(self) -> list[str]:
        return [n for n, _ in self.sessions]

    @property
    def n_units(self) -> int:
        return sum(n for _, n in self.sessions)

    def index(self, name: str) -> int:
        return self.names.index(name)

    def offset(self, name: str) -> int:
        i = self.index(name)
        return sum(n for _, n in self.sessions[:i])

    def size(self, name: str) -> int:
        return self.sessions[self.index(name)][1]

    def unit_session(self, max_neurons: int) -> torch.Tensor:
        """(max_neurons,) int64 session index of each row (unused rows: 0)."""
        out = torch.zeros(max_neurons, dtype=torch.int64)
        for i, (name, n) in enumerate(self.sessions):
            lo = self.offset(name)
            out[lo : lo + n] = i
        return out

    def to_json(self) -> str:
        return json.dumps({"sessions": self.sessions})

    @classmethod
    def from_json(cls, text: str) -> UnitRegistry:
        return cls([(str(n), int(k)) for n, k in json.loads(text)["sessions"]])


# ── Loading ───────────────────────────────────────────────────────────────────


@dataclass
class LoadedSession:
    """An allow-listed session on the native bin grid."""

    spec: SessionSpec
    source: TrialAlignedSource
    velocity: np.ndarray  # (T, 2) binned velocity, NaN where unrecorded
    bin_size_ms: int

    @property
    def n_units(self) -> int:
        return int(self.source.bin_counts.shape[1])


def load_session(spec: SessionSpec, data_root: Path, bin_size_ms: int = 5) -> LoadedSession:
    """Read one allow-listed NWB file (held-in units only)."""
    check_allowed(spec)
    source = load_trial_aligned_source(data_root / spec.path, bin_size_ms, spec.velocity_key)
    velocity = velocity_on_bin_grid(
        source.vel_data,
        source.vel_timestamps,
        source.t0_s,
        len(source.bin_counts),
        bin_size_ms / 1000,
    )
    log.info("session_loaded", session=spec.name, units=source.bin_counts.shape[1])
    return LoadedSession(spec, source, velocity, bin_size_ms)


def holdout_trials(trial_ids: Sequence[int], seed: int, frac: float) -> set[int]:
    """The train trials held out for checkpoint selection (same draw as train_benchmark)."""
    rng = np.random.default_rng(seed)
    trials = sorted(set(trial_ids))
    return set(rng.choice(trials, size=int(len(trials) * frac), replace=False).tolist())


def pretrain_windows(
    session: LoadedSession,
    window_bins: int,
    stride_bins: int,
    exclude_trials: Collection[int] = (),
) -> list[tuple[int, int]]:
    """Sliding (start, end) windows a pretraining run may read.

    MC_Maze: every val and test trial is excluded (plus `exclude_trials`, the
    fine-tuning holdout). Other sessions: their own NLB splits are not ours, so
    only `exclude_trials` is excluded.
    """
    splits = ("val", "test") if session.spec.name == MC_MAZE else ()
    return unlabeled_windows(
        session.source,
        window_bins,
        stride_bins,
        exclude_splits=splits,
        bin_size_ms=session.bin_size_ms,
        exclude_trials=exclude_trials,
    )


def velocity_stats(session: LoadedSession, windows: Sequence[tuple[int, int]]) -> np.ndarray:
    """(2, D) mean and std of the velocity at each window's last bin (NaN ignored)."""
    ends = np.asarray([e - 1 for _, e in windows], dtype=np.int64)
    v = session.velocity[ends] if len(ends) else np.zeros((0, 2), np.float32)
    v = v[np.isfinite(v).all(axis=1)]
    if not len(v):
        return np.stack([np.zeros(2), np.ones(2)]).astype(np.float32)
    return np.stack([v.mean(0), v.std(0).clip(min=1e-6)]).astype(np.float32)


class MultiSessionDataset(Dataset[Sample]):
    """Windows from several sessions, each with its rows in the shared table.

    A sample carries, besides the usual event fields, `behavior` (velocity at
    the window's last bin, z-scored per session; zeros when unrecorded),
    `behavior_mask` (whether that target exists) and `unit_range` (the
    session's [lo, hi) rows, so masked-spike queries stay in the session).
    """

    def __init__(
        self,
        sessions: Sequence[LoadedSession],
        registry: UnitRegistry,
        windows: Sequence[tuple[int, int, int]],  # (session index, start, end)
        stats: Sequence[np.ndarray],  # per session (2, D) from velocity_stats
        rebin_factor: int,
        max_neurons: int,
        spike_value_buckets: int = 8,
    ) -> None:
        self.sessions = list(sessions)
        self.offsets = [registry.offset(s.spec.name) for s in self.sessions]
        self.windows = list(windows)
        self.stats = list(stats)
        self.rebin_factor = rebin_factor
        self.max_neurons = max_neurons
        self.spike_value_buckets = spike_value_buckets

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, idx: int) -> Sample:
        i, start, end = self.windows[idx]
        s = self.sessions[i]
        raw = s.velocity[end - 1]
        ok = bool(np.isfinite(raw).all())
        target = (raw - self.stats[i][0]) / self.stats[i][1] if ok else np.zeros(2, np.float32)
        out = _sample(
            rebin(s.source.bin_counts[start:end], self.rebin_factor),
            target,
            self.spike_value_buckets,
            self.max_neurons,
            self.offsets[i],
        )
        out["behavior_mask"] = torch.tensor(ok)
        out["unit_range"] = torch.tensor([self.offsets[i], self.offsets[i] + s.n_units])
        return out

    def session_weights(self, power: float = 0.5) -> torch.Tensor:
        """Per-window sampling weights: sessions drawn ∝ (n_windows)^power."""
        counts = np.bincount([w[0] for w in self.windows], minlength=len(self.sessions))
        per_window = np.where(counts > 0, counts.astype(float) ** power / counts.clip(min=1), 0)
        return torch.as_tensor(per_window[[w[0] for w in self.windows]], dtype=torch.double)


# ── Manifest and audit ────────────────────────────────────────────────────────


def build_manifest(
    sessions: Sequence[LoadedSession], windows: Sequence[tuple[int, int, int]]
) -> list[dict[str, Any]]:
    """Every time span (seconds) a run may read, merged per session."""
    out = []
    for i, s in enumerate(sessions):
        b = s.bin_size_ms / 1000
        spans: list[list[float]] = []
        for _, start, end in sorted(w for w in windows if w[0] == i):
            t0, t1 = s.source.t0_s + start * b, s.source.t0_s + end * b
            if spans and t0 <= spans[-1][1]:
                spans[-1][1] = max(spans[-1][1], t1)
            else:
                spans.append([t0, t1])
        out.append(
            {
                "session": s.spec.name,
                "asset_id": s.spec.asset_id,
                "path": s.spec.path,
                "spans_s": spans,
            }
        )
    return out


def assert_manifest_clean(manifest: Sequence[dict[str, Any]], mc_maze: TrialAlignedSource) -> None:
    """Raise if the manifest reads a test file or overlaps any MC_Maze val/test trial."""
    if mc_maze.trial_spans_s is None:
        raise ValueError("MC_Maze source has no trial spans")
    blocked = mc_maze.trial_spans_s[np.isin(mc_maze.trial_splits, ("val", "test"))]
    for entry in manifest:
        if "desc-test" in entry["path"]:
            raise AssertionError(f"manifest reads a test file: {entry['path']}")
        if entry["asset_id"] != SESSIONS[MC_MAZE].asset_id:
            continue
        for t0, t1 in entry["spans_s"]:
            hit = (blocked[:, 0] < t1) & (blocked[:, 1] > t0)
            if hit.any():
                raise AssertionError(
                    f"span [{t0:.3f}, {t1:.3f}) s overlaps MC_Maze val/test trial "
                    f"{blocked[hit][0].tolist()}"
                )
