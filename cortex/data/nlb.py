"""Neural Latents Benchmark dataset loader.

The MC_Maze dataset (DANDI 000128) is a primate motor cortex recording during a
center-out reaching task. Each trial is a reach to one of 27 maze targets.

For our decoding task:
    Input  = spike events in a `window_ms` window, binned at `bin_size_ms`.
    Output = hand velocity (2D) at the end of that window.

Data flow:
    DANDI archive -> NWB files -> per-session (units, kinematics) -> binned
    spike matrix + behavior trace -> sliding windows -> per-window event lists.

Two evaluation modes
--------------------
- Sliding window (NLBDataset): windows over the continuous recording; target
  is velocity in the last bin of the window (causal).  Windows whose target
  falls in an inter-trial gap (no velocity recorded) are dropped.
- Trial-aligned (TrialAlignedDataset): one window per reach trial, aligned to
  move_onset_time via the NWB trials table and split by its `split` column.
  Causal by default: the window ends at the target time.

Alignment note
--------------
MC_Maze hand velocity is recorded only during trials.  Earlier versions of
this loader binned velocity by array position rather than timestamp, which
shifted the velocity trace relative to the spikes after every inter-trial gap.
That is the most likely reason every sliding-window model (including a lagged
Wiener filter) scored R² ≈ 0; the "85% rest periods" explanation does not
hold, because R² is normalised by target variance.  velocity_on_bin_grid now
bins by timestamp.

References:
    Pei et al. 2021, "Neural Latents Benchmark '21"
    https://github.com/neurallatents/nlb_tools
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from cortex.utils.logging import get_logger

log = get_logger(__name__)


# ── Pure functions: independently testable, no I/O ─────────────────────────────


def bin_spikes(
    spike_times_s: np.ndarray,
    n_bins: int,
    bin_size_s: float,
    t0_s: float = 0.0,
) -> np.ndarray:
    """Bin a single neuron's spike times into integer counts per bin.

    Args:
        spike_times_s: 1D float array of spike times in seconds.
        n_bins:        Number of bins to produce.
        bin_size_s:    Bin width in seconds.
        t0_s:          Time of the first bin's left edge.

    Returns:
        (n_bins,) int32 array of spike counts per bin.
    """
    if bin_size_s <= 0:
        raise ValueError(f"bin_size_s must be positive, got {bin_size_s}")
    if n_bins <= 0:
        raise ValueError(f"n_bins must be positive, got {n_bins}")

    edges = t0_s + np.arange(n_bins + 1, dtype=np.float64) * bin_size_s
    counts, _ = np.histogram(spike_times_s, bins=edges)
    return counts.astype(np.int32, copy=False)


def bucket_values(counts: np.ndarray, n_buckets: int) -> np.ndarray:
    """Quantize integer spike counts into bucket indices in [0, n_buckets).

    Buckets are inclusive at both ends: a count of 0 is bucket 0, and any count
    >= n_buckets - 1 is clamped to the top bucket. This matches the POYO scheme
    where most bins have 0-1 spikes and the head can ignore rare large counts.
    """
    if n_buckets <= 0:
        raise ValueError(f"n_buckets must be positive, got {n_buckets}")
    return cast(np.ndarray, np.clip(counts, 0, n_buckets - 1).astype(np.int64, copy=False))


def events_from_bin_matrix(
    bin_counts: np.ndarray,
    n_buckets: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert a (T, N) bin-count matrix into a sparse event list.

    Only nonzero bins become events. This is the natural representation for the
    Perceiver tokenizer — each spike event is one token.

    Args:
        bin_counts: (T, N) int array of spike counts per (time_bin, neuron).
        n_buckets:  Number of value buckets (passed to bucket_values).

    Returns:
        neuron_ids: (E,) int64
        time_bins:  (E,) int64
        values:     (E,) int64 — bucketed counts, all in [1, n_buckets-1]
    """
    if bin_counts.ndim != 2:
        raise ValueError(f"bin_counts must be (T, N), got shape {bin_counts.shape}")

    time_idx, neuron_idx = np.nonzero(bin_counts)
    raw_values = bin_counts[time_idx, neuron_idx]
    values = bucket_values(raw_values, n_buckets)
    return (
        neuron_idx.astype(np.int64, copy=False),
        time_idx.astype(np.int64, copy=False),
        values,
    )


def build_window_index(
    n_time_bins: int,
    window_bins: int,
    stride_bins: int,
) -> list[tuple[int, int]]:
    """Enumerate (start_bin, end_bin) tuples for sliding windows.

    Drops the trailing partial window. Returns [] if no full window fits.
    """
    if window_bins <= 0 or stride_bins <= 0:
        raise ValueError(f"window_bins ({window_bins}) and stride_bins ({stride_bins}) must be > 0")
    if n_time_bins < window_bins:
        return []
    starts = list(range(0, n_time_bins - window_bins + 1, stride_bins))
    return [(s, s + window_bins) for s in starts]


def velocity_on_bin_grid(
    values: np.ndarray,
    timestamps_s: np.ndarray,
    t0_s: float,
    n_bins: int,
    bin_size_s: float,
) -> np.ndarray:
    """Average a timestamped signal into the same absolute time bins as the spikes.

    Each sample is assigned to bin floor((t - t0) / bin_size) by its *timestamp*,
    not by its position in the array.  This matters for MC_Maze: hand velocity
    is only recorded during trials, so the series has gaps between trials.
    Reshaping samples sequentially into bins (the previous approach) silently
    shifts every bin after the first gap, by an amount that accumulates over the
    recording, so spikes and velocity drift out of register.

    Args:
        values:       (M, D) samples.
        timestamps_s: (M,) sample times in seconds, monotonically increasing.
        t0_s:         Left edge of bin 0 (same clock as the spike times).
        n_bins:       Number of output bins.
        bin_size_s:   Bin width in seconds.

    Returns:
        (n_bins, D) float32.  Bins that contain no samples (e.g. inter-trial
        gaps) are NaN, so callers can exclude them rather than train on
        fabricated zeros.
    """
    if values.ndim != 2 or values.shape[0] != timestamps_s.shape[0]:
        raise ValueError(
            f"values {values.shape} and timestamps {timestamps_s.shape} must be (M, D) and (M,)"
        )
    if bin_size_s <= 0 or n_bins <= 0:
        raise ValueError("bin_size_s and n_bins must be positive")

    idx = np.floor((timestamps_s - t0_s) / bin_size_s).astype(np.int64)
    keep = (idx >= 0) & (idx < n_bins) & np.all(np.isfinite(values), axis=1)
    idx, vals = idx[keep], values[keep].astype(np.float64)

    sums = np.zeros((n_bins, values.shape[1]), dtype=np.float64)
    np.add.at(sums, idx, vals)
    counts = np.bincount(idx, minlength=n_bins).astype(np.float64)

    out = np.full((n_bins, values.shape[1]), np.nan, dtype=np.float32)
    has = counts > 0
    out[has] = (sums[has] / counts[has, None]).astype(np.float32)
    return out


# ── Per-session record ─────────────────────────────────────────────────────────


@dataclass
class SessionData:
    """In-memory representation of one NWB session, prepared for windowing.

    bin_counts shape: (T, N) int32. T = total time bins in the recording (or
    concatenation of trials), N = number of units in this session.
    behavior shape:  (T, behavior_dim) float32.

    Note: across sessions, N can differ. The neuron_id_offset lets us map
    per-session unit indices into the global [0, max_neurons) range expected
    by the tokenizer's neuron embedding table.
    """

    session_id: str
    bin_counts: np.ndarray
    behavior: np.ndarray
    neuron_id_offset: int


# ── Dataset ────────────────────────────────────────────────────────────────────


class NLBDataset(Dataset[dict[str, torch.Tensor]]):
    """Sliding-window view over one or more NLB sessions.

    The dataset materializes binned spike counts and behavior into RAM on
    construction (NLB sessions are small, on the order of tens of MB each).
    Sliding-window indexing is then O(1) per __getitem__.
    """

    def __init__(
        self,
        data_root: Path,
        dandiset_id: str,
        split: str,
        bin_size_ms: int,
        window_ms: int,
        stride_ms: int,
        max_neurons: int,
        spike_value_buckets: int = 8,
        behavior_dim: int = 2,
        download: bool = True,
        sessions: list[SessionData] | None = None,
        split_seed: int = 0,
        split_fractions: tuple[float, float, float] = (0.8, 0.1, 0.1),
    ) -> None:
        self.data_root = Path(data_root)
        self.dandiset_id = dandiset_id
        self.split = split
        self.bin_size_ms = bin_size_ms
        self.window_ms = window_ms
        self.stride_ms = stride_ms
        self.max_neurons = max_neurons
        self.spike_value_buckets = spike_value_buckets
        self.behavior_dim = behavior_dim

        if window_ms % bin_size_ms != 0:
            raise ValueError(
                f"window_ms ({window_ms}) must be a multiple of bin_size_ms ({bin_size_ms})"
            )
        if stride_ms % bin_size_ms != 0:
            raise ValueError(
                f"stride_ms ({stride_ms}) must be a multiple of bin_size_ms ({bin_size_ms})"
            )
        self.window_bins = window_ms // bin_size_ms
        self.stride_bins = stride_ms // bin_size_ms

        if sessions is None:
            if download:
                _ensure_dandiset(self.data_root, dandiset_id)
            sessions = _load_sessions_from_directory(
                self.data_root / dandiset_id,
                bin_size_ms=bin_size_ms,
                max_neurons=max_neurons,
            )  # uses default nwb_glob="*behavior*.nwb" to skip test-only files
        self.sessions = sessions

        all_windows: list[tuple[int, int, int]] = []
        n_dropped = 0
        for session_idx, session in enumerate(sessions):
            n_bins = session.bin_counts.shape[0]
            target_ok = np.all(np.isfinite(session.behavior), axis=1)
            for start, end in build_window_index(n_bins, self.window_bins, self.stride_bins):
                # Skip windows whose target bin has no recorded behavior (gaps).
                if target_ok[end - 1]:
                    all_windows.append((session_idx, start, end))
                else:
                    n_dropped += 1

        self._windows = _split_windows(all_windows, split, split_seed, split_fractions)

        # z-score statistics over bins that actually have behavior.  Gap bins are
        # NaN (see velocity_on_bin_grid) and all-zero sessions carry no labels;
        # both are excluded.  Falls back to identity when nothing is labelled
        # (e.g. synthetic unit tests).
        labelled = [
            b[np.all(np.isfinite(b), axis=1)]
            for b in (s.behavior for s in sessions)
            if np.nan_to_num(b).any()
        ]
        if labelled:
            all_behavior = np.concatenate(labelled, axis=0)
            self._behavior_mean = all_behavior.mean(axis=0).astype(np.float32)
            self._behavior_std = all_behavior.std(axis=0).clip(min=1e-6).astype(np.float32)
        else:
            behavior_dim = sessions[0].behavior.shape[1] if sessions else 2
            self._behavior_mean = np.zeros(behavior_dim, dtype=np.float32)
            self._behavior_std = np.ones(behavior_dim, dtype=np.float32)

        log.info(
            "nlb_dataset_built",
            split=split,
            n_sessions=len(sessions),
            n_windows=len(self._windows),
            n_dropped_unlabelled=n_dropped,
            window_bins=self.window_bins,
            stride_bins=self.stride_bins,
            behavior_std=self._behavior_std.tolist(),
        )

    def __len__(self) -> int:
        return len(self._windows)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        session_idx, start, end = self._windows[idx]
        session = self.sessions[session_idx]

        window_counts = session.bin_counts[start:end]
        neuron_ids, time_bins, values = events_from_bin_matrix(
            window_counts, self.spike_value_buckets
        )
        # Map per-session neuron indices into the global embedding space.
        neuron_ids = neuron_ids + session.neuron_id_offset
        if neuron_ids.size > 0 and int(neuron_ids.max()) >= self.max_neurons:
            raise ValueError(
                f"neuron_id {int(neuron_ids.max())} exceeds max_neurons={self.max_neurons}; "
                f"check max_neurons in config"
            )

        # Behavior target: hand velocity at the final bin of the window. Using
        # the end-of-window matches a causal decoder that emits "current
        # velocity" given the recent past. Z-scored so loss magnitude is ~O(1).
        behavior = session.behavior[end - 1].astype(np.float32, copy=False)
        behavior = (behavior - self._behavior_mean) / self._behavior_std

        return {
            "neuron_ids": torch.from_numpy(neuron_ids),
            "time_bins": torch.from_numpy(time_bins),
            "values": torch.from_numpy(values),
            "behavior": torch.from_numpy(behavior),
        }


# ── Trial-aligned dataset ─────────────────────────────────────────────────────


@dataclass
class TrialAlignedSource:
    """Arrays needed to build trial-aligned samples; produced by load_trial_aligned_source."""

    bin_counts: np.ndarray  # (T, N) int32 spike counts on an absolute grid
    t0_s: float  # left edge of bin 0
    vel_data: np.ndarray  # (M, 2) raw hand velocity samples
    vel_timestamps: np.ndarray  # (M,) their timestamps
    trial_onsets_s: np.ndarray  # (K,) move_onset_time per trial
    trial_splits: np.ndarray  # (K,) "train" | "val" | "test" per trial


def load_trial_aligned_source(nwb_path: Path, bin_size_ms: int) -> TrialAlignedSource:
    """Read one MC_Maze NWB file once (heldin units, velocity, trials table)."""
    try:
        from pynwb import NWBHDF5IO
    except ImportError as e:
        raise ImportError("pynwb is required. Install with `pip install pynwb`.") from e

    with NWBHDF5IO(str(nwb_path), mode="r", load_namespaces=True) as io:
        nwb = io.read()
        if nwb.trials is None:
            raise ValueError(f"NWB file {nwb_path} has no trials table")
        trials_df = nwb.trials.to_dataframe()
        bin_counts, _vel_binned, t0_s, vel_timestamps = _extract_session_arrays_with_t0(
            nwb, bin_size_ms
        )
        if len(vel_timestamps) > 0:
            vel_data = np.asarray(nwb.processing["behavior"]["hand_vel"].data, dtype=np.float32)
        else:
            vel_data = np.zeros((0, 2), dtype=np.float32)

    return TrialAlignedSource(
        bin_counts=bin_counts,
        t0_s=t0_s,
        vel_data=vel_data,
        vel_timestamps=vel_timestamps,
        trial_onsets_s=trials_df["move_onset_time"].to_numpy(dtype=np.float64),
        trial_splits=trials_df["split"].to_numpy(dtype=str),
    )


class TrialAlignedDataset(Dataset[dict[str, torch.Tensor]]):
    """One sample per NLB reach trial, aligned to move_onset_time.

    Target: hand velocity at ``t_target = move_onset_time + target_offset_ms``.

    Input window (causal by default):
        [t_target - (window_ms - post_target_ms),  t_target + post_target_ms)

    With the default ``post_target_ms=0`` the window ends exactly at the target
    time and only contains bins that finish at or before it, i.e. the decoder
    uses only past neural activity, as a closed-loop BCI must.

    The original protocol in this repo used a window of -100..+500 ms around
    onset with the target AT onset, so 500 ms of post-target activity was
    visible to the model.  That is reproducible with ``window_ms=600,
    post_target_ms=500`` but it is not a valid real-time decoding setup and
    its numbers should not be compared with causal decoders.

    Z-scoring uses statistics from the train split (pass them to the val split).

    Args:
        source:          Arrays from load_trial_aligned_source.
        split:           "train" or "val" (NWB trials table `split` column).
        bin_size_ms:     Bin width.
        window_ms:       Total input window length.
        target_offset_ms: Target time relative to move onset.
        post_target_ms:  How much of the window lies after the target (0 = causal).
        max_neurons, spike_value_buckets: tokenizer bounds.
        behavior_mean, behavior_std: precomputed z-score stats; estimated when None.
        max_target_gap_ms: skip a trial if the nearest velocity sample is further
                         than this from t_target (velocity is not recorded in gaps).
    """

    def __init__(
        self,
        source: TrialAlignedSource,
        split: str,
        bin_size_ms: int = 5,
        window_ms: int = 600,
        target_offset_ms: int = 0,
        post_target_ms: int = 0,
        max_neurons: int = 512,
        spike_value_buckets: int = 8,
        behavior_mean: np.ndarray | None = None,
        behavior_std: np.ndarray | None = None,
        max_target_gap_ms: float = 10.0,
    ) -> None:
        if split not in ("train", "val"):
            raise ValueError(f"split must be 'train' or 'val', got {split!r}")
        for name, v in (("window_ms", window_ms), ("post_target_ms", post_target_ms)):
            if v % bin_size_ms != 0:
                raise ValueError(f"{name} ({v}) must be a multiple of bin_size_ms ({bin_size_ms})")
        if not 0 <= post_target_ms < window_ms:
            raise ValueError(f"post_target_ms must be in [0, window_ms), got {post_target_ms}")

        self.split = split
        self.bin_size_ms = bin_size_ms
        self.window_bins = window_ms // bin_size_ms
        self.post_target_bins = post_target_ms // bin_size_ms
        self.causal = post_target_ms == 0
        self.max_neurons = max_neurons
        self.spike_value_buckets = spike_value_buckets
        self._neuron_id_offset = 0  # single session: global == local

        bin_size_s = bin_size_ms / 1000.0
        bin_counts = source.bin_counts
        windows: list[tuple[int, int]] = []
        targets: list[np.ndarray] = []
        n_skipped = 0

        for onset_s, trial_split in zip(source.trial_onsets_s, source.trial_splits, strict=True):
            if trial_split != split or not np.isfinite(onset_s):
                continue
            t_target = float(onset_s) + target_offset_ms / 1000.0
            # Bins strictly before the one containing t_target end at or before it.
            target_edge = int(np.floor((t_target - source.t0_s) / bin_size_s))
            end_bin = target_edge + self.post_target_bins
            start_bin = end_bin - self.window_bins
            if start_bin < 0 or end_bin > bin_counts.shape[0]:
                n_skipped += 1
                continue

            target = _nearest_sample(
                source.vel_data, source.vel_timestamps, t_target, max_target_gap_ms / 1000.0
            )
            if target is None:
                n_skipped += 1
                continue
            windows.append((start_bin, end_bin))
            targets.append(target)

        if not windows:
            raise ValueError(f"No valid trial windows found for split={split!r}")

        self._windows = windows
        self._bin_counts = bin_counts
        self._n_units = int(bin_counts.shape[1])
        raw_targets = np.stack(targets)

        if behavior_mean is not None and behavior_std is not None:
            self._behavior_mean = behavior_mean.astype(np.float32)
            self._behavior_std = behavior_std.astype(np.float32)
        else:
            self._behavior_mean = raw_targets.mean(axis=0).astype(np.float32)
            self._behavior_std = raw_targets.std(axis=0).clip(min=1e-6).astype(np.float32)

        self._targets_normalized = (
            (raw_targets - self._behavior_mean) / self._behavior_std
        ).astype(np.float32)

        log.info(
            "trial_aligned_dataset_built",
            split=split,
            n_trials=len(windows),
            n_skipped=n_skipped,
            window_bins=self.window_bins,
            post_target_bins=self.post_target_bins,
            causal=self.causal,
        )

    def __len__(self) -> int:
        return len(self._windows)

    def window_counts(self, idx: int) -> np.ndarray:
        """(window_bins, N) spike counts for trial idx (used by dense baselines)."""
        start_bin, end_bin = self._windows[idx]
        return self._bin_counts[start_bin:end_bin]

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        neuron_ids, time_bins, values = events_from_bin_matrix(
            self.window_counts(idx), self.spike_value_buckets
        )
        if neuron_ids.size > 0 and int(neuron_ids.max()) >= self.max_neurons:
            raise ValueError(
                f"neuron_id {int(neuron_ids.max())} exceeds max_neurons={self.max_neurons}"
            )
        return {
            "neuron_ids": torch.from_numpy(neuron_ids),
            "time_bins": torch.from_numpy(time_bins),
            "values": torch.from_numpy(values),
            "behavior": torch.from_numpy(self._targets_normalized[idx]),
        }


def _nearest_sample(
    values: np.ndarray, timestamps_s: np.ndarray, t_s: float, max_gap_s: float
) -> np.ndarray | None:
    """Value of the sample nearest t_s, or None if none lies within max_gap_s."""
    if len(timestamps_s) == 0:
        return None
    i = int(np.searchsorted(timestamps_s, t_s))
    candidates = [j for j in (i - 1, i) if 0 <= j < len(timestamps_s)]
    j = min(candidates, key=lambda c: abs(timestamps_s[c] - t_s))
    if abs(timestamps_s[j] - t_s) > max_gap_s or not np.all(np.isfinite(values[j])):
        return None
    return cast(np.ndarray, values[j].astype(np.float32))


def build_trial_aligned_datasets(
    nwb_path: Path,
    bin_size_ms: int = 5,
    window_ms: int = 600,
    target_offset_ms: int = 0,
    post_target_ms: int = 0,
    max_neurons: int = 512,
    spike_value_buckets: int = 8,
) -> tuple[TrialAlignedDataset, TrialAlignedDataset]:
    """Build train and val TrialAlignedDatasets from one NWB file (read once).

    z-score statistics come from the train split and are applied to both.
    Defaults are causal (post_target_ms=0); see TrialAlignedDataset.
    """
    source = load_trial_aligned_source(nwb_path, bin_size_ms)
    kw: dict[str, Any] = {
        "bin_size_ms": bin_size_ms,
        "window_ms": window_ms,
        "target_offset_ms": target_offset_ms,
        "post_target_ms": post_target_ms,
        "max_neurons": max_neurons,
        "spike_value_buckets": spike_value_buckets,
    }
    train_ds = TrialAlignedDataset(source, "train", **kw)
    val_ds = TrialAlignedDataset(
        source,
        "val",
        behavior_mean=train_ds._behavior_mean,
        behavior_std=train_ds._behavior_std,
        **kw,
    )
    return train_ds, val_ds


# ── Collation and dataloader factory ───────────────────────────────────────────


def collate_events(batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    """Collate variable-length event sequences into a flat batch.

    All event tensors are concatenated along dim 0; a parallel batch_indices
    tensor records which batch element each event belongs to. This matches the
    interface expected by CortexModel.forward.
    """
    neuron_ids = torch.cat([b["neuron_ids"] for b in batch])
    time_bins = torch.cat([b["time_bins"] for b in batch])
    values = torch.cat([b["values"] for b in batch])
    batch_indices = torch.cat(
        [torch.full((len(b["neuron_ids"]),), i, dtype=torch.int64) for i, b in enumerate(batch)]
    )
    behavior = torch.stack([b["behavior"] for b in batch])
    return {
        "neuron_ids": neuron_ids,
        "time_bins": time_bins,
        "values": values,
        "batch_indices": batch_indices,
        "behavior": behavior,
    }


def build_dataloaders(
    cfg: Any,
    world_size: int = 1,
    rank: int = 0,
) -> tuple[DataLoader[dict[str, torch.Tensor]], DataLoader[dict[str, torch.Tensor]]]:
    """Construct train and val dataloaders. Uses DistributedSampler if world_size > 1."""
    train_ds = NLBDataset(
        data_root=cfg.data_root,
        dandiset_id=cfg.dandiset_id,
        split="train",
        bin_size_ms=cfg.bin_size_ms,
        window_ms=cfg.window_ms,
        stride_ms=cfg.stride_ms,
        max_neurons=cfg.max_neurons,
    )
    val_ds = NLBDataset(
        data_root=cfg.data_root,
        dandiset_id=cfg.dandiset_id,
        split="val",
        bin_size_ms=cfg.bin_size_ms,
        window_ms=cfg.window_ms,
        stride_ms=cfg.stride_ms,
        max_neurons=cfg.max_neurons,
    )

    sampler: torch.utils.data.distributed.DistributedSampler[dict[str, torch.Tensor]] | None = None
    if world_size > 1:
        from torch.utils.data.distributed import DistributedSampler

        sampler = DistributedSampler(train_ds, num_replicas=world_size, rank=rank)

    batch_size = (
        cfg.get("batch_size", 32) if hasattr(cfg, "get") else getattr(cfg, "batch_size", 32)
    )
    num_workers = getattr(cfg, "num_workers", 0)
    pin_memory = getattr(cfg, "pin_memory", False)
    prefetch_factor = getattr(cfg, "prefetch_factor", None)

    loader_kwargs: dict[str, Any] = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": pin_memory,
        "collate_fn": collate_events,
    }
    if num_workers > 0 and prefetch_factor is not None:
        loader_kwargs["prefetch_factor"] = prefetch_factor

    train_loader = DataLoader(
        train_ds,
        shuffle=(sampler is None),
        sampler=sampler,
        **loader_kwargs,
    )
    val_loader = DataLoader(val_ds, shuffle=False, **loader_kwargs)
    return train_loader, val_loader


# ── DANDI download + NWB loading (I/O, hard to unit-test) ──────────────────────


def download_mc_maze(data_root: str | Path = "./data") -> Path:
    """Download MC_Maze (DANDI 000128) into data_root if not already present.

    Returns the dandiset directory, e.g. ./data/000128.
    """
    root = Path(data_root)
    _ensure_dandiset(root, "000128")
    return root / "000128"


def _ensure_dandiset(data_root: Path, dandiset_id: str) -> None:
    """Download a dandiset if its directory is missing or empty.

    Uses the dandi CLI under the hood. This is a no-op once the data is on
    disk, so it's safe to call on every Dataset construction.
    """
    target = data_root / dandiset_id
    if target.exists() and any(target.rglob("*.nwb")):
        return

    data_root.mkdir(parents=True, exist_ok=True)
    log.info("dandi_download_start", dandiset_id=dandiset_id, target=str(target))
    try:
        from dandi.download import download as dandi_download
    except ImportError as e:
        raise ImportError(
            "dandi is required to download NLB data. Install with `pip install dandi`."
        ) from e

    url = f"https://dandiarchive.org/dandiset/{dandiset_id}"
    dandi_download([url], output_dir=str(data_root), get_metadata=True, get_assets=True)
    log.info("dandi_download_complete", dandiset_id=dandiset_id)


def _load_sessions_from_directory(
    nwb_dir: Path,
    bin_size_ms: int,
    max_neurons: int,
    nwb_glob: str = "*behavior*.nwb",
) -> list[SessionData]:
    """Load NWB files matching nwb_glob under nwb_dir into a SessionData list.

    Defaults to files that contain "behavior" in their name, which selects the
    MC_Maze training NWB (with behavior labels) and skips the test NWB (which
    has no kinematics and would inject constant zero-label windows).

    Each session is binned at bin_size_ms and assigned a contiguous neuron-id
    range starting from the running offset.
    """
    nwb_files = sorted(nwb_dir.rglob(nwb_glob))
    if not nwb_files:
        # Fallback: try all NWB files (supports datasets without "behavior" tag)
        nwb_files = sorted(nwb_dir.rglob("*.nwb"))
    if not nwb_files:
        raise FileNotFoundError(f"No .nwb files under {nwb_dir}")

    try:
        from pynwb import NWBHDF5IO
    except ImportError as e:
        raise ImportError(
            "pynwb is required to load NLB data. Install with `pip install pynwb`."
        ) from e

    sessions: list[SessionData] = []
    neuron_offset = 0
    for nwb_path in nwb_files:
        with NWBHDF5IO(str(nwb_path), mode="r", load_namespaces=True) as io:
            nwb = io.read()
            bin_counts, behavior = _extract_session_arrays(nwb, bin_size_ms)

        n_units = bin_counts.shape[1]
        if neuron_offset + n_units > max_neurons:
            raise ValueError(
                f"Session {nwb_path.name} would overflow max_neurons "
                f"({neuron_offset + n_units} > {max_neurons}). "
                f"Increase max_neurons in the model config."
            )
        sessions.append(
            SessionData(
                session_id=nwb_path.stem,
                bin_counts=bin_counts,
                behavior=behavior,
                neuron_id_offset=neuron_offset,
            )
        )
        neuron_offset += n_units
        log.info(
            "nwb_session_loaded",
            session=nwb_path.name,
            time_bins=bin_counts.shape[0],
            n_units=n_units,
            neuron_offset=neuron_offset,
        )

    return sessions


def _extract_session_arrays(nwb: Any, bin_size_ms: int) -> tuple[np.ndarray, np.ndarray]:
    """(binned_spikes, hand_velocity) on a common absolute time grid.

    MC_Maze NWB convention:
        - Spikes are in nwb.units ('spike_times'); only heldin units
          (heldout==False) are used so train and test share a feature space.
        - Hand velocity is nwb.processing['behavior']['hand_vel'], a 1 kHz
          TimeSeries recorded during trials only (gaps between trials).
          It is binned by timestamp; gap bins are NaN.
    """
    bin_counts, velocity, _t0, _ts = _extract_session_arrays_with_t0(nwb, bin_size_ms)
    return bin_counts, velocity


def _extract_session_arrays_with_t0(
    nwb: Any, bin_size_ms: int
) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    """Like _extract_session_arrays but also returns t0_s and raw velocity timestamps.

    The velocity timeseries in MC_Maze NWB has gaps between trials (ITIs are
    not recorded). Returning the raw timestamps lets callers use searchsorted
    for temporally precise behavior lookup rather than relying on bin-index
    arithmetic, which drifts as gaps accumulate across the recording.

    Returns:
        bin_counts:          (T, N) int32 — spikes on an absolute time grid
        velocity:            (T, 2) float32 — velocity binned by timestamp
        t0_s:                float — time of bin 0 left edge, in seconds
        vel_timestamps:      (M,) float64 — raw velocity sample timestamps;
                             empty array when no behavior is available

    Velocity bins without samples (inter-trial gaps) are NaN.
    """
    units = nwb.units
    units_df = units.to_dataframe()
    heldin_mask = ~units_df["heldout"].values
    heldin_indices = np.where(heldin_mask)[0]

    spike_times_per_unit: list[np.ndarray] = [
        np.asarray(units["spike_times"][int(i)], dtype=np.float64) for i in heldin_indices
    ]
    n_units = len(spike_times_per_unit)

    behavior_proc = nwb.processing.get("behavior", None)
    if behavior_proc is not None and "hand_vel" in behavior_proc.data_interfaces:
        vel_ts = behavior_proc["hand_vel"]
        raw_vel = np.asarray(vel_ts.data, dtype=np.float32)
        vel_timestamps = np.asarray(vel_ts.timestamps, dtype=np.float64)
        t0_s = float(vel_timestamps[0])
        t_end = float(vel_timestamps[-1])
    else:
        raw_vel = None
        vel_timestamps = np.empty(0, dtype=np.float64)
        t0_s = 0.0
        t_end = 0.0
        for spikes in spike_times_per_unit:
            if len(spikes):
                t0_s = min(t0_s, float(spikes.min()))
                t_end = max(t_end, float(spikes.max()))

    bin_size_s = bin_size_ms / 1000.0
    n_bins = max(int((t_end - t0_s) / bin_size_s), 1)

    bin_counts = np.zeros((n_bins, n_units), dtype=np.int32)
    for unit_idx, spikes in enumerate(spike_times_per_unit):
        bin_counts[:, unit_idx] = bin_spikes(spikes, n_bins, bin_size_s, t0_s=t0_s)

    if raw_vel is not None:
        velocity = velocity_on_bin_grid(raw_vel, vel_timestamps, t0_s, n_bins, bin_size_s)
    else:
        # No behavior (test split): NaN marks every bin as unlabelled.
        velocity = np.full((n_bins, 2), np.nan, dtype=np.float32)

    return bin_counts, velocity, t0_s, vel_timestamps


# ── Train/val/test split helper ────────────────────────────────────────────────


def _split_windows(
    windows: list[tuple[int, int, int]],
    split: str,
    seed: int,
    fractions: tuple[float, float, float],
) -> list[tuple[int, int, int]]:
    """Deterministically partition a window list into train/val/test."""
    if split not in ("train", "val", "test"):
        raise ValueError(f"split must be 'train'|'val'|'test', got {split!r}")
    if not np.isclose(sum(fractions), 1.0):
        raise ValueError(f"split fractions must sum to 1.0, got {fractions}")

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(windows))
    n = len(windows)
    n_train = int(n * fractions[0])
    n_val = int(n * fractions[1])

    if split == "train":
        idx = perm[:n_train]
    elif split == "val":
        idx = perm[n_train : n_train + n_val]
    else:
        idx = perm[n_train + n_val :]
    return [windows[i] for i in idx]
