"""Neural Latents Benchmark MC_Maze loader (DANDI 000128).

Macaque motor cortex during a maze reaching task. Spikes are binned at
`bin_size_ms`; every nonzero (time bin, neuron) becomes one event token.
Targets are z-scored hand velocity.

Two views of the same recording:
    NLBDataset           sliding windows; target = velocity in the window's last bin;
                         split by the NWB trials `split` column (see sliding_windows)
    TrialAlignedDataset  one window per reach, aligned to move_onset_time; causal
                         by default (the window ends at the target time)

Alignment: `hand_vel` is recorded only during trials (2,294 gaps), so velocity
is binned by timestamp onto the spike grid and gap bins are NaN. Binning by
array position drifts velocity up to 128 s away from the spikes.

References: Pei et al. 2021; https://github.com/neurallatents/nlb_tools
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from cortex.utils.logging import get_logger

log = get_logger(__name__)

Sample = dict[str, torch.Tensor]
SPLITS = ("train", "val", "test")
# The MC_Maze train+behavior file, relative to the data root (`make data` puts it under ./data).
MC_MAZE_NWB = "000128/sub-Jenkins/sub-Jenkins_ses-full_desc-train_behavior+ecephys.nwb"
# The flat event fields of a batch, in CortexModel.forward's argument order.
EVENT_KEYS = ("neuron_ids", "time_bins", "values", "batch_indices")


# ── Pure array functions ──────────────────────────────────────────────────────


def bin_spike_trains(
    spike_times_s: Sequence[np.ndarray], n_bins: int, bin_size_s: float, t0_s: float = 0.0
) -> np.ndarray:
    """Spike times of N units -> (n_bins, N) int32 counts.

    Bin i holds spikes with edges[i] <= t < edges[i + 1], where edges =
    t0 + arange(n_bins + 1) * bin_size; the last bin also takes a spike at
    exactly edges[-1]. That is np.histogram's rule on the same edge array, so
    the counts equal np.histogram's bit for bit (the committed results were
    binned with it). Searching the edge array instead of dividing by the bin
    size matters: floor((t - t0) / bin_size) can put a spike that sits on an
    edge into the neighbouring bin.
    """
    if bin_size_s <= 0 or n_bins <= 0:
        raise ValueError(f"bin_size_s ({bin_size_s}) and n_bins ({n_bins}) must be positive")
    edges = t0_s + np.arange(n_bins + 1) * bin_size_s
    counts = np.zeros((n_bins, len(spike_times_s)), np.int32)
    for unit, times in enumerate(spike_times_s):
        idx = np.searchsorted(edges, times, side="right") - 1
        idx[times == edges[-1]] = n_bins - 1
        rows, n = np.unique(idx[(idx >= 0) & (idx < n_bins)], return_counts=True)
        counts[rows, unit] = n
    return counts


def bin_spikes(
    spike_times_s: np.ndarray, n_bins: int, bin_size_s: float, t0_s: float = 0.0
) -> np.ndarray:
    """One unit's spike times -> (n_bins,) int32 counts (see bin_spike_trains)."""
    return bin_spike_trains([spike_times_s], n_bins, bin_size_s, t0_s)[:, 0]


def bucket_values(counts: np.ndarray, n_buckets: int) -> np.ndarray:
    """Clip spike counts into value buckets [0, n_buckets) (large counts share the top bucket)."""
    if n_buckets <= 0:
        raise ValueError(f"n_buckets must be positive, got {n_buckets}")
    return cast(np.ndarray, np.clip(counts, 0, n_buckets - 1).astype(np.int64))


def events_from_bin_matrix(
    bin_counts: np.ndarray, n_buckets: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(T, N) counts -> (neuron_ids, time_bins, values), one int64 entry per nonzero bin."""
    if bin_counts.ndim != 2:
        raise ValueError(f"bin_counts must be (T, N), got shape {bin_counts.shape}")
    time_idx, neuron_idx = np.nonzero(bin_counts)
    values = bucket_values(bin_counts[time_idx, neuron_idx], n_buckets)
    return neuron_idx.astype(np.int64), time_idx.astype(np.int64), values


def _window_starts(n_time_bins: int, window_bins: int, stride_bins: int) -> np.ndarray:
    """Start bin of every full sliding window; the trailing partial window is dropped."""
    if window_bins <= 0 or stride_bins <= 0:
        raise ValueError(f"window_bins ({window_bins}) and stride_bins ({stride_bins}) must be > 0")
    return np.arange(0, max(n_time_bins - window_bins + 1, 0), stride_bins, dtype=np.int64)


def build_window_index(
    n_time_bins: int, window_bins: int, stride_bins: int
) -> list[tuple[int, int]]:
    """(start, end) of every full sliding window; the trailing partial window is dropped."""
    starts = _window_starts(n_time_bins, window_bins, stride_bins).tolist()
    return [(s, s + window_bins) for s in starts]


def _covered_prefix(spans: Iterable[tuple[int, int]], n_bins: int) -> np.ndarray:
    """(n_bins + 1,) prefix count of bins inside any [lo, hi) span.

    Window [s, e) touches no span iff prefix[e] == prefix[s].
    """
    delta = np.zeros(n_bins + 1, dtype=np.int64)
    for lo, hi in spans:
        delta[lo] += 1
        delta[hi] -= 1
    covered = np.cumsum(delta)[:-1] > 0
    return np.concatenate([[0], np.cumsum(covered)])


def velocity_on_bin_grid(
    values: np.ndarray, timestamps_s: np.ndarray, t0_s: float, n_bins: int, bin_size_s: float
) -> np.ndarray:
    """Average (M, D) timestamped samples into the spike bins; empty bins are NaN.

    Each sample goes to bin floor((t - t0) / bin_size) by its timestamp, never
    by its array position, so gaps in the recording cannot shift later bins.
    """
    if values.ndim != 2 or values.shape[0] != timestamps_s.shape[0]:
        raise ValueError(
            f"values {values.shape} and timestamps {timestamps_s.shape} must be (M, D), (M,)"
        )
    if bin_size_s <= 0 or n_bins <= 0:
        raise ValueError("bin_size_s and n_bins must be positive")
    idx = np.floor((timestamps_s - t0_s) / bin_size_s).astype(np.int64)
    keep = (idx >= 0) & (idx < n_bins) & np.isfinite(values).all(axis=1)
    idx, kept = idx[keep], values[keep]
    # float64 sums accumulated in sample order (as np.add.at would, but ~4x faster).
    sums = np.stack(
        [np.bincount(idx, weights=kept[:, d], minlength=n_bins) for d in range(values.shape[1])],
        axis=1,
    )
    counts = np.bincount(idx, minlength=n_bins)[:, None]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(counts > 0, sums / counts, np.nan).astype(np.float32)


def make_sample(
    counts: np.ndarray, target: np.ndarray, n_buckets: int, max_neurons: int, offset: int = 0
) -> Sample:
    """One window of spike counts + its normalized target -> model sample.

    `offset` shifts the neuron ids into this session's rows of the shared table.
    """
    neuron_ids, time_bins, values = events_from_bin_matrix(counts, n_buckets)
    neuron_ids = neuron_ids + offset
    if neuron_ids.size and neuron_ids.max() >= max_neurons:
        raise ValueError(f"neuron_id {neuron_ids.max()} exceeds max_neurons={max_neurons}")
    return {
        "neuron_ids": torch.from_numpy(neuron_ids),
        "time_bins": torch.from_numpy(time_bins),
        "values": torch.from_numpy(values),
        "behavior": torch.from_numpy(np.asarray(target, dtype=np.float32)),
    }


def rebin(counts: np.ndarray, factor: int) -> np.ndarray:
    """(T, N) counts -> (T // factor, N) by summing each run of `factor` bins."""
    if factor == 1:
        return counts
    T, N = counts.shape
    if T % factor:
        raise ValueError(f"window of {T} bins does not split into bins of {factor}")
    # Typed local, not cast(): numpy's stubs type this as ndarray in some
    # releases and Any in others, and cast() is "redundant" in the former.
    rebinned: np.ndarray = counts.reshape(T // factor, factor, N).sum(axis=1)
    return rebinned


def zscore_stats(targets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """float32 mean and std (std floored at 1e-6) of (N, D) targets, ignoring rows with NaN.

    With no finite rows, or only all-zero ones (nothing labelled, e.g. a
    session without behaviour), returns mean 0 and std 1: an identity scaling.
    """
    rows = targets[np.isfinite(targets).all(axis=1)]
    if not len(rows) or not rows.any():
        return np.zeros(targets.shape[1], np.float32), np.ones(targets.shape[1], np.float32)
    return rows.mean(0).astype(np.float32), rows.std(0).clip(min=1e-6).astype(np.float32)


# ── Sliding windows ───────────────────────────────────────────────────────────


@dataclass
class SessionData:
    """One recording: (T, N) int32 spike counts and (T, D) velocity (NaN where unrecorded).

    `neuron_id_offset` maps this session's units into the shared
    [0, max_neurons) embedding table, so sessions with different N can mix.
    `trial_spans` ((K, 2) [start, stop) bins) and `trial_splits` ((K,) NWB
    `split` labels) decide which split each window belongs to; without them the
    session is cut into three contiguous blocks by `split_fractions`.
    `trial_onsets` ((K,) int64) is the bin holding each trial's
    `move_onset_time`, -1 where the trial has none; only onset_windows reads it.
    """

    session_id: str
    bin_counts: np.ndarray
    behavior: np.ndarray
    neuron_id_offset: int
    trial_spans: np.ndarray | None = None
    trial_splits: np.ndarray | None = None
    trial_onsets: np.ndarray | None = None


def holdout_trials(trial_ids: Sequence[int], seed: int, frac: float) -> set[int]:
    """The train trials held out for checkpoint selection.

    The draw depends on the exact trial-id set as well as the seed: scripts
    that pass the same set and seed hold out the same trials, but any
    difference in the set (skipped trials, a --train-fraction subset) changes
    the whole draw.
    """
    rng = np.random.default_rng(seed)
    trials = sorted(set(trial_ids))
    return set(rng.choice(trials, size=int(len(trials) * frac), replace=False).tolist())


def _trial_table(
    session: SessionData, fractions: tuple[float, float, float]
) -> tuple[np.ndarray, np.ndarray]:
    """(K, 2) [start, stop) bin spans and (K,) split labels of a session's trials.

    A session without a trials table becomes three contiguous blocks, train /
    val / test in time order, sized by `fractions`.
    """
    if session.trial_spans is not None and session.trial_splits is not None:
        return session.trial_spans, session.trial_splits
    if not np.isclose(sum(fractions), 1.0):
        raise ValueError(f"split fractions must sum to 1.0, got {fractions}")
    T = len(session.bin_counts)
    edges = np.round(np.cumsum([0.0, *fractions]) * T).astype(np.int64)
    return np.stack([edges[:-1], edges[1:]], axis=1), np.array(SPLITS)


def _split_labels(
    session: SessionData,
    fractions: tuple[float, float, float],
    holdout_frac: float,
    holdout_seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """(K, 2) trial spans and (K,) labels, with the holdout draw applied to train trials."""
    spans, labels = _trial_table(session, fractions)
    labels = labels.astype(object)
    train_trials = np.flatnonzero(labels == "train")
    for k in holdout_trials(train_trials.tolist(), holdout_seed, holdout_frac):
        labels[k] = "holdout"
    return spans, labels


def sliding_windows(
    session: SessionData,
    window_bins: int,
    stride_bins: int,
    fractions: tuple[float, float, float] = (0.8, 0.1, 0.1),
    holdout_frac: float = 0.0,
    holdout_seed: int = 0,
) -> dict[str, list[tuple[int, int, int]]]:
    """Sliding windows of one session by split: {split: [(start, end, trial)]}.

    A window belongs to the split of the trial its target bin (end - 1) falls
    in; targets between trials or in a velocity gap are dropped. `holdout_frac`
    of the train trials (drawn by trial with `holdout_seed`) form the "holdout"
    split. Train windows never contain a bin of a holdout, val or test trial. Trial
    edges are rounded to whole bins, so up to half a bin at the edge of such a trial
    can fall in a bin that train windows use (experiments/README.md, "Closing the
    trial edges"). Val and holdout windows may look back into the trial before theirs.
    """
    spans, labels = _split_labels(session, fractions, holdout_frac, holdout_seed)
    T = len(session.bin_counts)
    trial_of_bin = np.full(T, -1, dtype=np.int64)
    blocked = []
    for k, (a, b) in enumerate(spans):
        a, b = max(int(a), 0), min(int(b), T)
        trial_of_bin[a:b] = k
        if labels[k] != "train":
            blocked.append((a, b))
    n_blocked = _covered_prefix(blocked, T)

    starts = _window_starts(T, window_bins, stride_bins)
    ends = starts + window_bins
    trial = trial_of_bin[ends - 1]
    keep = (trial >= 0) & np.isfinite(session.behavior[ends - 1]).all(axis=1)
    starts, ends, trial = starts[keep], ends[keep], trial[keep]
    split_of = labels[trial]
    clean = n_blocked[ends] == n_blocked[starts]
    out: dict[str, list[tuple[int, int, int]]] = {}
    for split in (*SPLITS, "holdout"):
        m = (split_of == split) & (clean if split == "train" else True)
        out[split] = list(zip(starts[m].tolist(), ends[m].tolist(), trial[m].tolist(), strict=True))
    return out


def onset_windows(
    session: SessionData,
    window_bins: int,
    offsets_bins: Sequence[int],
    fractions: tuple[float, float, float] = (0.8, 0.1, 0.1),
    holdout_frac: float = 0.0,
    holdout_seed: int = 0,
) -> dict[str, list[tuple[int, int, int, int]]]:
    """Windows ending at fixed offsets from movement onset: {split: [(start, end, trial, offset)]}.

    For each trial with an onset and each offset (in bins), the target bin is
    end - 1 = onset bin + offset, the same window/target convention as
    sliding_windows. Splits and the holdout draw are sliding_windows' (same
    seed, same trials). A window is kept only if it lies wholly inside its own
    trial and its target is labelled, so it never reads another trial's spikes
    (train windows therefore never touch a holdout or val trial either).

    Onset only chooses which bins are targets: the inputs are plain windows of
    the recording, identical to the sliding window ending at the same bin.
    """
    if session.trial_onsets is None:
        raise ValueError(f"session {session.session_id} has no trial onsets")
    spans, labels = _split_labels(session, fractions, holdout_frac, holdout_seed)
    T = len(session.bin_counts)
    out: dict[str, list[tuple[int, int, int, int]]] = {s: [] for s in (*SPLITS, "holdout")}
    for k, ((a, b), onset) in enumerate(zip(spans, session.trial_onsets, strict=True)):
        if onset < 0:
            continue
        a, b = max(int(a), 0), min(int(b), T)
        for off in offsets_bins:
            end = int(onset) + off + 1
            start = end - window_bins
            if a <= start and end <= b and np.isfinite(session.behavior[end - 1]).all():
                out[labels[k]].append((start, end, k, off))
    return out


def training_segments(
    session: SessionData,
    length_bins: int,
    fractions: tuple[float, float, float] = (0.8, 0.1, 0.1),
    holdout_frac: float = 0.0,
    holdout_seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Training segments for a streaming (per-step) decoder: (starts, train_bin).

    `starts` are the first bins of every `length_bins` span of the recording
    that touches no holdout, val or test trial (the rule of sliding train
    windows, with the same holdout draw); `train_bin` (T,) marks the bins of
    train trials, the only bins whose velocity may be a target. Inter-trial
    bins can be input context but are never targets.
    """
    spans, labels = _split_labels(session, fractions, holdout_frac, holdout_seed)
    T = len(session.bin_counts)
    train_bin = np.zeros(T, dtype=bool)
    blocked = []
    for (a, b), label in zip(spans, labels, strict=True):
        a, b = max(int(a), 0), min(int(b), T)
        if label == "train":
            train_bin[a:b] = True
        else:
            blocked.append((a, b))
    n_blocked = _covered_prefix(blocked, T)
    starts = np.arange(max(T - length_bins + 1, 0), dtype=np.int64)
    return starts[n_blocked[starts + length_bins] == n_blocked[starts]], train_bin


class NLBDataset(Dataset[Sample]):
    """Sliding windows over in-memory sessions (see load_sessions and sliding_windows).

    Target: velocity in the window's last bin, z-scored with the statistics of
    every labelled bin in the sessions' train trials (holdout included), so all
    splits share one normalisation. `token_bin_ms` coarsens the time axis of
    the model's tokens; window_counts() always returns the native bins.

    `target_offsets_ms` switches from sliding windows to onset_windows: one
    window per (trial, offset from movement onset), e.g. every 5 ms bin of
    [onset - 250, onset + 450) ms. The z-score statistics stay those of every
    train-trial bin, never per offset, so all offsets and splits share one scale.

    `step_targets` (training only) adds a target at the end of every token bin of a
    window: "step_behavior" (tokens, D), z-scored velocity in the token's last native
    bin, and "step_mask" (tokens,), False outside train trials or without velocity.

    Attributes:
        windows: (session index, start, end) bins of every window, in order
        trial_ids: (session index, trial index) of every window
        offsets_ms: target offset from onset of every window (empty for sliding windows)
        targets_normalized: (len, D) float32 z-scored targets of every window
        behavior_mean, behavior_std: (D,) the z-score statistics
    """

    def __init__(
        self,
        sessions: list[SessionData],
        split: str,
        bin_size_ms: int,
        window_ms: int,
        stride_ms: int,
        max_neurons: int,
        spike_value_buckets: int = 8,
        split_fractions: tuple[float, float, float] = (0.8, 0.1, 0.1),
        holdout_frac: float = 0.0,
        holdout_seed: int = 0,
        token_bin_ms: int | None = None,
        target_offsets_ms: Sequence[int] | None = None,
        step_targets: bool = False,
    ) -> None:
        if split not in (*SPLITS, "holdout"):
            raise ValueError(f"split must be one of {(*SPLITS, 'holdout')}, got {split!r}")
        for name, ms in (
            ("window_ms", window_ms),
            ("stride_ms", stride_ms),
            *(("target_offsets_ms", o) for o in target_offsets_ms or ()),
        ):
            if ms % bin_size_ms:
                raise ValueError(f"{name} ({ms}) must be a multiple of bin_size_ms ({bin_size_ms})")
        self.token_bin_ms = token_bin_ms or bin_size_ms
        if self.token_bin_ms % bin_size_ms or window_ms % self.token_bin_ms:
            raise ValueError(
                f"token_bin_ms ({self.token_bin_ms}) must be a multiple of bin_size_ms "
                f"({bin_size_ms}) and divide window_ms ({window_ms})"
            )
        self.sessions = sessions
        self.bin_size_ms = bin_size_ms
        self.window_bins = window_ms // bin_size_ms
        self.max_neurons = max_neurons
        self.spike_value_buckets = spike_value_buckets
        self.step_ok: list[np.ndarray] | None = None
        if step_targets:
            if split != "train":
                raise ValueError("step_targets are for the train split")
            self.step_ok = [
                np.isfinite(s.behavior).all(axis=1)
                & training_segments(
                    s, self.window_bins, split_fractions, holdout_frac, holdout_seed
                )[1]
                for s in sessions
            ]

        self.windows: list[tuple[int, int, int]] = []
        self.trial_ids: list[tuple[int, int]] = []
        self.offsets_ms: list[int] = []
        train_targets, raw_targets = [], []
        for i, s in enumerate(sessions):
            if target_offsets_ms is None:
                by_split = sliding_windows(
                    s,
                    self.window_bins,
                    stride_ms // bin_size_ms,
                    split_fractions,
                    holdout_frac,
                    holdout_seed,
                )
            else:
                onset = onset_windows(
                    s,
                    self.window_bins,
                    [o // bin_size_ms for o in target_offsets_ms],
                    split_fractions,
                    holdout_frac,
                    holdout_seed,
                )[split]
                self.offsets_ms += [off * bin_size_ms for *_, off in onset]
                by_split = {split: [(a, b, k) for a, b, k, _ in onset]}
            self.windows += [(i, a, b) for a, b, _ in by_split[split]]
            self.trial_ids += [(i, k) for _, _, k in by_split[split]]
            ends = np.asarray([e for _, e, _ in by_split[split]], dtype=np.int64)
            raw_targets.append(s.behavior[ends - 1])
            spans, labels = _trial_table(s, split_fractions)
            for (a, b), label in zip(spans, labels, strict=True):
                if label == "train":
                    train_targets.append(s.behavior[int(a) : int(b)])
        self.behavior_mean, self.behavior_std = zscore_stats(
            np.concatenate(train_targets) if train_targets else np.zeros((0, 2), np.float32)
        )
        raw = np.concatenate(raw_targets) if raw_targets else np.zeros((0, 2), np.float32)
        self.targets_normalized: np.ndarray = (
            (raw - self.behavior_mean) / self.behavior_std
        ).astype(np.float32)
        log.info(
            "nlb_dataset_built", split=split, n_sessions=len(sessions), n_windows=len(self.windows)
        )

    def __len__(self) -> int:
        return len(self.windows)

    def window_counts(self, idx: int) -> np.ndarray:
        """(window_bins, N) spike counts of window idx at the native bin size."""
        session_idx, start, end = self.windows[idx]
        return self.sessions[session_idx].bin_counts[start:end]

    def __getitem__(self, idx: int) -> Sample:
        session_idx, start, end = self.windows[idx]
        s = self.sessions[session_idx]
        factor = self.token_bin_ms // self.bin_size_ms
        sample = make_sample(
            rebin(s.bin_counts[start:end], factor),
            self.targets_normalized[idx],
            self.spike_value_buckets,
            self.max_neurons,
            s.neuron_id_offset,
        )
        if self.step_ok is not None:
            at = slice(start + factor - 1, end, factor)
            ok = self.step_ok[session_idx][at]
            target = (s.behavior[at] - self.behavior_mean) / self.behavior_std
            sample["step_behavior"] = torch.from_numpy(np.where(ok[:, None], target, 0.0))
            sample["step_mask"] = torch.from_numpy(ok)
        return sample


# ── Trial-aligned windows ─────────────────────────────────────────────────────


@dataclass
class TrialAlignedSource:
    """Everything trial alignment needs from one NWB file (see load_trial_aligned_source)."""

    bin_counts: np.ndarray  # (T, N) int32, absolute time grid starting at t0_s
    t0_s: float
    vel_data: np.ndarray  # (M, 2) raw hand velocity samples
    vel_timestamps: np.ndarray  # (M,)
    trial_onsets_s: np.ndarray  # (K,) move_onset_time
    trial_splits: np.ndarray  # (K,) NWB trials `split` column
    trial_spans_s: np.ndarray | None = None  # (K, 2) start_time, stop_time


def _nearest_sample(
    values: np.ndarray, timestamps_s: np.ndarray, t_s: float, max_gap_s: float
) -> np.ndarray | None:
    """The sample nearest t_s, or None if none lies within max_gap_s (a recording gap)."""
    if not len(timestamps_s):
        return None
    i = int(np.searchsorted(timestamps_s, t_s))
    j = min(
        (c for c in (i - 1, i) if 0 <= c < len(timestamps_s)),
        key=lambda c: abs(timestamps_s[c] - t_s),
    )
    if abs(timestamps_s[j] - t_s) > max_gap_s or not np.isfinite(values[j]).all():
        return None
    return cast(np.ndarray, values[j].astype(np.float32))


class TrialAlignedDataset(Dataset[Sample]):
    """Samples aligned to the reach trials of `split`.

    Target: hand velocity at t = move_onset + offset, for each offset in
    target_offset_ms (one int = one sample per trial, the evaluation setting;
    a sequence = several causal windows per trial, used to multiply training
    supervision). Input: [t - (window_ms - post_target_ms), t + post_target_ms).

    post_target_ms=0 (default) is causal: only bins that end at or before t,
    as a real-time decoder would see. The repo's original protocol (window
    -100..+500 ms, target at onset) is window_ms=600, post_target_ms=500; it
    sees the future and is kept for comparison only.

    Targets are z-scored per offset; behavior_mean / behavior_std report the
    statistics at reference_offset_ms (default: the first offset, and it must
    be one of the offsets). Pass them to the val split so it is normalised like
    the training windows at that offset.
    Trials whose window leaves the recording, or whose target falls in a
    velocity gap (> max_target_gap_ms from any sample), are skipped.
    token_bin_ms coarsens the time axis of the model's tokens (counts summed
    into bins of that width); window_counts() always returns the native bins.
    neuron_id_offset places this session's units in a shared multi-session
    embedding table (0 for a single-session model).

    Attributes:
        windows: (start, end) bins of every sample, in order
        trial_ids, offsets_ms: source trial index and target offset of every sample
        targets_normalized: (len, D) float32 z-scored targets
    """

    def __init__(
        self,
        source: TrialAlignedSource,
        split: str,
        bin_size_ms: int = 5,
        window_ms: int = 600,
        target_offset_ms: int | Sequence[int] = 0,
        post_target_ms: int = 0,
        max_neurons: int = 512,
        spike_value_buckets: int = 8,
        behavior_mean: np.ndarray | None = None,
        behavior_std: np.ndarray | None = None,
        max_target_gap_ms: float = 10.0,
        reference_offset_ms: int | None = None,
        token_bin_ms: int | None = None,
        neuron_id_offset: int = 0,
    ) -> None:
        if split not in ("train", "val"):
            raise ValueError(f"split must be 'train' or 'val', got {split!r}")
        for name, ms in (("window_ms", window_ms), ("post_target_ms", post_target_ms)):
            if ms % bin_size_ms:
                raise ValueError(f"{name} ({ms}) must be a multiple of bin_size_ms ({bin_size_ms})")
        if not 0 <= post_target_ms < window_ms:
            raise ValueError(f"post_target_ms must be in [0, window_ms), got {post_target_ms}")

        self.bin_size_ms = bin_size_ms
        self.window_bins = window_ms // bin_size_ms
        self.token_bin_ms = token_bin_ms or bin_size_ms
        self.post_target_bins = post_target_ms // bin_size_ms
        self.causal = post_target_ms == 0
        self.max_neurons = max_neurons
        self.spike_value_buckets = spike_value_buckets
        self.neuron_id_offset = neuron_id_offset
        self.source = source
        self._bin_counts = source.bin_counts

        offsets = (
            [target_offset_ms] if isinstance(target_offset_ms, int) else list(target_offset_ms)
        )
        ref = offsets[0] if reference_offset_ms is None else reference_offset_ms
        if behavior_mean is None and ref not in offsets:
            raise ValueError(f"reference_offset_ms ({ref}) must be one of {offsets}")
        self.windows: list[tuple[int, int]] = []
        self.trial_ids: list[int] = []
        self.offsets_ms: list[int] = []
        targets: list[np.ndarray] = []
        for trial, (onset_s, trial_split) in enumerate(
            zip(source.trial_onsets_s, source.trial_splits, strict=True)
        ):
            if trial_split != split or not np.isfinite(onset_s):
                continue
            for offset_ms in offsets:
                t_s = onset_s + offset_ms / 1000
                # Bins strictly before the one containing t end at or before t.
                end = (
                    int(np.floor((t_s - source.t0_s) / (bin_size_ms / 1000)))
                    + self.post_target_bins
                )
                start = end - self.window_bins
                target = _nearest_sample(
                    source.vel_data, source.vel_timestamps, t_s, max_target_gap_ms / 1000
                )
                if start >= 0 and end <= len(source.bin_counts) and target is not None:
                    self.windows.append((start, end))
                    self.trial_ids.append(trial)
                    self.offsets_ms.append(offset_ms)
                    targets.append(target)
        if not self.windows:
            raise ValueError(f"No valid trial windows found for split={split!r}")

        raw = np.stack(targets)
        if behavior_mean is not None and behavior_std is not None:
            mean, std = behavior_mean[None, :], behavior_std[None, :]
        else:
            # z-score each offset separately: around movement onset, speed grows
            # ~10x within 50 ms, so one global scale would let the late, fast
            # windows dominate the loss. Per offset, every window counts equally.
            offs = np.asarray(self.offsets_ms)
            mean, std = np.empty_like(raw), np.empty_like(raw)
            for off in np.unique(offs):
                m, sd = zscore_stats(raw[offs == off])
                mean[offs == off], std[offs == off] = m, sd
            behavior_mean, behavior_std = zscore_stats(raw[offs == ref])
        self.behavior_mean = behavior_mean.astype(np.float32)  # stats at the reference offset
        self.behavior_std = behavior_std.astype(np.float32)
        self.targets_normalized = ((raw - mean) / std).astype(np.float32)
        log.info("trial_aligned_dataset_built", split=split, n_trials=len(self), causal=self.causal)

    def __len__(self) -> int:
        return len(self.windows)

    def window_counts(self, idx: int) -> np.ndarray:
        """(window_bins, N) spike counts of trial idx."""
        start, end = self.windows[idx]
        return self._bin_counts[start:end]

    def __getitem__(self, idx: int) -> Sample:
        return make_sample(
            rebin(self.window_counts(idx), self.token_bin_ms // self.bin_size_ms),
            self.targets_normalized[idx],
            self.spike_value_buckets,
            self.max_neurons,
            self.neuron_id_offset,
        )


def unlabeled_windows(
    source: TrialAlignedSource,
    window_bins: int,
    stride_bins: int,
    exclude_splits: Sequence[str] = ("val", "test"),
    bin_size_ms: int = 5,
    exclude_trials: Collection[int] = (),
) -> list[tuple[int, int]]:
    """Sliding (start, end) bin windows for self-supervised pretraining.

    A window is dropped if it overlaps any trial of `exclude_splits` or any
    trial index in `exclude_trials` (e.g. the train trials held out for
    checkpoint selection), or the `window_bins` before such a trial. The
    padding covers the evaluation inputs: a val/test/holdout sample's window
    ends inside its trial and can start up to one window length before the
    trial does. So pretraining never sees an evaluation input spike only when
    `window_bins` is at least the evaluation window length.
    """
    if source.trial_spans_s is None:
        raise ValueError("source has no trial spans; reload it with load_trial_aligned_source")
    T = len(source.bin_counts)
    b = bin_size_ms / 1000
    excluded = set(exclude_trials)
    blocked = [
        (
            max(int((t0 - source.t0_s) / b) - window_bins, 0),
            min(int(np.ceil((t1 - source.t0_s) / b)), T),
        )
        for trial, ((t0, t1), split) in enumerate(
            zip(source.trial_spans_s, source.trial_splits, strict=True)
        )
        if split in exclude_splits or trial in excluded
    ]
    n_blocked = _covered_prefix(blocked, T)
    return [
        (s, e)
        for s, e in build_window_index(T, window_bins, stride_bins)
        if n_blocked[e] == n_blocked[s]
    ]


class SpikeWindowDataset(Dataset[Sample]):
    """Unlabelled spike windows (target is zeros) for self-supervised pretraining."""

    def __init__(
        self,
        source: TrialAlignedSource,
        windows: list[tuple[int, int]],
        max_neurons: int = 512,
        spike_value_buckets: int = 8,
        rebin_factor: int = 1,
    ) -> None:
        self._bin_counts = source.bin_counts
        self.windows = windows
        self.rebin_factor = rebin_factor
        self.max_neurons = max_neurons
        self.spike_value_buckets = spike_value_buckets

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, idx: int) -> Sample:
        start, end = self.windows[idx]
        return make_sample(
            rebin(self._bin_counts[start:end], self.rebin_factor),
            np.zeros(2, np.float32),
            self.spike_value_buckets,
            self.max_neurons,
        )


def build_trial_aligned_datasets(
    nwb_path: Path,
    bin_size_ms: int = 5,
    train_target_offsets_ms: Sequence[int] | None = None,
    **kwargs: Any,
) -> tuple[TrialAlignedDataset, TrialAlignedDataset]:
    """Train and val TrialAlignedDatasets from one NWB file (read once).

    kwargs go to TrialAlignedDataset (window_ms, target_offset_ms, ...); val is
    z-scored with the train statistics. train_target_offsets_ms, if given,
    replaces target_offset_ms for the train split only (several windows per
    training trial); val always keeps the single evaluation offset.
    """
    source = load_trial_aligned_source(nwb_path, bin_size_ms)
    train_kwargs = dict(kwargs)
    if train_target_offsets_ms is not None:
        train_kwargs["target_offset_ms"] = list(train_target_offsets_ms)
        train_kwargs["reference_offset_ms"] = kwargs.get("target_offset_ms", 0)
    train = TrialAlignedDataset(source, "train", bin_size_ms, **train_kwargs)
    val = TrialAlignedDataset(
        source,
        "val",
        bin_size_ms,
        behavior_mean=train.behavior_mean,
        behavior_std=train.behavior_std,
        **kwargs,
    )
    return train, val


# ── Batching ──────────────────────────────────────────────────────────────────


def collate_events(batch: list[Sample]) -> Sample:
    """Concatenate variable-length samples into one flat event batch (CortexModel's input)."""
    out = {k: torch.cat([b[k] for b in batch]) for k in EVENT_KEYS[:3]}
    sizes = torch.tensor([len(b["neuron_ids"]) for b in batch])
    out["batch_indices"] = torch.repeat_interleave(torch.arange(len(batch)), sizes)
    out["behavior"] = torch.stack([b["behavior"] for b in batch])
    # Per-window extras: multi-session samples, and per-step training targets.
    for k in ("behavior_mask", "unit_range", "step_behavior", "step_mask"):
        if k in batch[0]:
            out[k] = torch.stack([b[k] for b in batch])
    return out


def build_dataloaders(
    cfg: Any, world_size: int = 1, rank: int = 0, seed: int = 0
) -> tuple[DataLoader[Sample], DataLoader[Sample] | None, DataLoader[Sample]]:
    """Sliding-window train / holdout / val loaders from a Hydra data config.

    The holdout is `cfg.holdout_frac` of the train trials, drawn with `seed`
    (None when that is no trial); the training loop selects its checkpoint on
    it. Train uses a DistributedSampler under torch.distributed.

    `cfg.train_stride_ms` (null = `stride_ms`) strides the train windows only,
    e.g. 5 ms for ten phase-shifted windows per 50 ms; holdout and val keep
    `stride_ms`, so selection and scoring see the same windows either way.
    The holdout draw and the z-score statistics do not depend on the stride,
    and each train window is still dropped if it touches a holdout or val trial.

    `cfg.train_step_targets` gives train windows a target at every token bin
    (see NLBDataset); holdout and val are scored on the last one as always.
    """
    sessions = load_sessions(Path(cfg.data_root), cfg.dandiset_id, cfg.bin_size_ms, cfg.max_neurons)
    train_stride_ms = cfg.get("train_stride_ms") or cfg.stride_ms
    train_ds, holdout_ds, val_ds = (
        NLBDataset(
            sessions,
            split,
            cfg.bin_size_ms,
            cfg.window_ms,
            train_stride_ms if split == "train" else cfg.stride_ms,
            cfg.max_neurons,
            holdout_frac=cfg.get("holdout_frac", 0.0),
            holdout_seed=seed,
            token_bin_ms=cfg.get("token_bin_ms"),
            step_targets=split == "train" and bool(cfg.get("train_step_targets")),
        )
        for split in ("train", "holdout", "val")
    )
    sampler: torch.utils.data.Sampler[int] | None = None
    if world_size > 1:
        from torch.utils.data.distributed import DistributedSampler

        sampler = DistributedSampler(train_ds, num_replicas=world_size, rank=rank, seed=seed)

    kwargs: dict[str, Any] = {
        "batch_size": cfg.get("batch_size", 32),
        "num_workers": cfg.get("num_workers", 0),
        "pin_memory": cfg.get("pin_memory", False),
        "collate_fn": collate_events,
    }
    if kwargs["num_workers"] > 0 and cfg.get("prefetch_factor") is not None:
        kwargs["prefetch_factor"] = cfg.prefetch_factor
    return (
        DataLoader(train_ds, shuffle=sampler is None, sampler=sampler, **kwargs),
        DataLoader(holdout_ds, shuffle=False, **kwargs) if len(holdout_ds) else None,
        DataLoader(val_ds, shuffle=False, **kwargs),
    )


# ── NWB / DANDI I/O ───────────────────────────────────────────────────────────


def download_mc_maze(data_root: str | Path = "./data") -> Path:
    """Download MC_Maze (DANDI 000128) into data_root unless present; returns its directory."""
    root = Path(data_root)
    ensure_dandiset(root, "000128")
    return root / "000128"


def ensure_dandiset(data_root: Path, dandiset_id: str) -> None:
    """Download a DANDI dandiset into data_root unless its NWB files are already there."""
    target = data_root / dandiset_id
    if target.exists() and any(target.rglob("*.nwb")):
        return
    from dandi.download import download

    data_root.mkdir(parents=True, exist_ok=True)
    log.info("dandi_download_start", dandiset_id=dandiset_id, target=str(target))
    download([f"https://dandiarchive.org/dandiset/{dandiset_id}"], output_dir=str(data_root))


def load_sessions(
    data_root: Path,
    dandiset_id: str,
    bin_size_ms: int,
    max_neurons: int,
    download: bool = True,
    nwb_glob: str = "*behavior*.nwb",
) -> list[SessionData]:
    """Load every NWB file matching nwb_glob (default: files with behavior labels).

    Sessions get consecutive neuron-id ranges in the shared embedding table, and
    their trials table (spans in bins, `split` column) when the file has one.
    """
    from pynwb import NWBHDF5IO

    if download:
        ensure_dandiset(data_root, dandiset_id)
    root = data_root / dandiset_id
    files = sorted(root.rglob(nwb_glob)) or sorted(root.rglob("*.nwb"))
    if not files:
        raise FileNotFoundError(f"No .nwb files under {root}")

    sessions: list[SessionData] = []
    offset = 0
    for path in files:
        with NWBHDF5IO(str(path), mode="r", load_namespaces=True) as io:
            nwb = io.read()
            bin_counts, velocity, t0_s, _, _ = _read_nwb(nwb, bin_size_ms)
            trials = None if nwb.trials is None else nwb.trials.to_dataframe()
        if offset + bin_counts.shape[1] > max_neurons:
            raise ValueError(f"{path.name} would overflow max_neurons ({max_neurons})")
        spans = splits = onsets = None
        if trials is not None and "split" in trials:
            times = trials[["start_time", "stop_time"]].to_numpy(dtype=np.float64)
            spans = np.round((times - t0_s) / (bin_size_ms / 1000)).astype(np.int64)
            splits = trials["split"].to_numpy(dtype=str)
            if "move_onset_time" in trials:
                onsets = _onset_bins(
                    trials["move_onset_time"].to_numpy(dtype=np.float64), t0_s, bin_size_ms
                )
        sessions.append(SessionData(path.stem, bin_counts, velocity, offset, spans, splits, onsets))
        offset += bin_counts.shape[1]
        log.info(
            "nwb_session_loaded",
            session=path.name,
            time_bins=len(bin_counts),
            units=bin_counts.shape[1],
        )
    return sessions


def _onset_bins(onsets_s: np.ndarray, t0_s: float, bin_size_ms: int) -> np.ndarray:
    """(K,) int64 bin holding each onset time (the bin TrialAlignedDataset's window
    ends before), -1 where the onset is NaN."""
    finite = np.isfinite(onsets_s)
    bins = np.full(len(onsets_s), -1, dtype=np.int64)
    bins[finite] = np.floor((onsets_s[finite] - t0_s) / (bin_size_ms / 1000)).astype(np.int64)
    return bins


def load_trial_aligned_source(
    nwb_path: Path, bin_size_ms: int, velocity_key: str = "hand_vel"
) -> TrialAlignedSource:
    """Read spikes, raw velocity and the trials table from one NWB file.

    velocity_key names the behavior series to decode (MC_RTT has `finger_vel`).
    Files without `move_onset_time` (continuous tasks) get NaN onsets.
    """
    from pynwb import NWBHDF5IO

    with NWBHDF5IO(str(nwb_path), mode="r", load_namespaces=True) as io:
        nwb = io.read()
        if nwb.trials is None:
            raise ValueError(f"NWB file {nwb_path} has no trials table")
        trials = nwb.trials.to_dataframe()
        bin_counts, _, t0_s, vel_data, vel_ts = _read_nwb(nwb, bin_size_ms, velocity_key)
    onsets = (
        trials["move_onset_time"].to_numpy(dtype=np.float64)
        if "move_onset_time" in trials
        else np.full(len(trials), np.nan)
    )
    return TrialAlignedSource(
        bin_counts=bin_counts,
        t0_s=t0_s,
        vel_data=vel_data,
        vel_timestamps=vel_ts,
        trial_onsets_s=onsets,
        trial_splits=trials["split"].to_numpy(dtype=str),
        trial_spans_s=trials[["start_time", "stop_time"]].to_numpy(dtype=np.float64),
    )


def _read_nwb(
    nwb: Any, bin_size_ms: int, velocity_key: str = "hand_vel"
) -> tuple[np.ndarray, np.ndarray, float, np.ndarray, np.ndarray]:
    """Held-in spikes and hand velocity from an MC_Maze NWB file.

    Returns (bin_counts (T, N), binned velocity (T, 2) with NaN gaps, t0_s,
    raw velocity (M, 2), raw velocity timestamps (M,)). Files without behavior
    (the test split) get all-NaN velocity and empty raw arrays.
    """
    units = nwb.units
    heldin = np.flatnonzero(~np.asarray(units["heldout"].data[:], dtype=bool))
    spikes = [np.asarray(units["spike_times"][int(i)], dtype=np.float64) for i in heldin]

    behavior = nwb.processing.get("behavior")
    if behavior is not None and velocity_key in behavior.data_interfaces:
        series = behavior[velocity_key]
        vel = np.asarray(series.data, dtype=np.float32)
        if series.timestamps is not None:
            vel_ts = np.asarray(series.timestamps, dtype=np.float64)
        else:  # regularly sampled (MC_RTT): starting_time + i / rate
            vel_ts = float(series.starting_time) + np.arange(len(vel)) / float(series.rate)
        t0_s, t_end = float(vel_ts[0]), float(vel_ts[-1])
    else:
        vel, vel_ts = np.zeros((0, 2), np.float32), np.zeros(0)
        nonempty = [s for s in spikes if len(s)]
        t0_s = min([0.0, *(float(s.min()) for s in nonempty)])
        t_end = max([0.0, *(float(s.max()) for s in nonempty)])

    bin_size_s = bin_size_ms / 1000
    n_bins = max(int((t_end - t0_s) / bin_size_s), 1)
    bin_counts = bin_spike_trains(spikes, n_bins, bin_size_s, t0_s)
    velocity = velocity_on_bin_grid(vel, vel_ts, t0_s, n_bins, bin_size_s)
    return bin_counts, velocity, t0_s, vel, vel_ts
