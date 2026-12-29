"""Unit tests for the NLB data loader.

The DANDI download path is exercised separately as an integration test (slow,
network-bound). These tests use synthetic SessionData to validate every
non-I/O code path.
"""

from __future__ import annotations

from typing import cast

import numpy as np
import pytest
import torch

from cortex.data.nlb import (
    NLBDataset,
    SessionData,
    bin_spikes,
    bucket_values,
    build_window_index,
    collate_events,
    events_from_bin_matrix,
    onset_windows,
    sliding_windows,
    training_segments,
)


def test_bin_spikes_counts() -> None:
    spikes = np.array([0.001, 0.002, 0.006, 0.013], dtype=np.float64)
    counts = bin_spikes(spikes, n_bins=4, bin_size_s=0.005)
    # bin0 [0,0.005): 2 spikes. bin1 [0.005,0.010): 1. bin2 [0.010,0.015): 1. bin3: 0.
    np.testing.assert_array_equal(counts, [2, 1, 1, 0])


def test_bin_spikes_excludes_out_of_range() -> None:
    spikes = np.array([-0.1, 0.0, 0.05, 1.0], dtype=np.float64)
    counts = bin_spikes(spikes, n_bins=10, bin_size_s=0.01)
    # Only 0.0 and 0.05 fall inside [0, 0.1). 1.0 is past the right edge.
    assert counts.sum() == 2


def test_bin_spikes_match_histogram_on_bin_edges() -> None:
    """Spikes on, just beside and beyond the edges land where np.histogram puts
    them (it binned the committed results), including the closed last edge."""
    rng = np.random.default_rng(0)
    for t0, bs, n in ((0.0, 0.005, 40), (-3.7, 0.001, 25), (12.345, 0.05, 7)):
        edges = t0 + np.arange(n + 1) * bs
        spikes = np.concatenate(
            [
                rng.choice(edges, 30),
                rng.uniform(edges[0] - bs, edges[-1] + bs, 50),
                np.nextafter(edges[[0, -1]], -np.inf),
                np.nextafter(edges[[0, -1]], np.inf),
            ]
        )
        expected = np.histogram(spikes, bins=edges)[0]
        np.testing.assert_array_equal(bin_spikes(spikes, n, bs, t0), expected)


def test_bin_spikes_rejects_invalid_args() -> None:
    with pytest.raises(ValueError):
        bin_spikes(np.array([0.0]), n_bins=0, bin_size_s=0.01)
    with pytest.raises(ValueError):
        bin_spikes(np.array([0.0]), n_bins=10, bin_size_s=0.0)


def test_bucket_values_clamps_high_counts() -> None:
    counts = np.array([0, 1, 5, 7, 100])
    bucketed = bucket_values(counts, n_buckets=8)
    np.testing.assert_array_equal(bucketed, [0, 1, 5, 7, 7])
    assert bucketed.dtype == np.int64


def test_events_from_bin_matrix_extracts_only_nonzero() -> None:
    matrix = np.array(
        [
            [0, 1, 0],
            [2, 0, 3],
            [0, 0, 0],
        ],
        dtype=np.int32,
    )
    neuron_ids, time_bins, values = events_from_bin_matrix(matrix, n_buckets=8)
    # Sort by (time, neuron) for deterministic comparison.
    order = np.lexsort((neuron_ids, time_bins))
    np.testing.assert_array_equal(time_bins[order], [0, 1, 1])
    np.testing.assert_array_equal(neuron_ids[order], [1, 0, 2])
    np.testing.assert_array_equal(values[order], [1, 2, 3])


def test_build_window_index_dense() -> None:
    assert build_window_index(10, window_bins=4, stride_bins=2) == [
        (0, 4),
        (2, 6),
        (4, 8),
        (6, 10),
    ]


def test_build_window_index_drops_partial_tail() -> None:
    # 11 bins, window 4, stride 3: starts at 0, 3, 6 → last full window ends at 10.
    assert build_window_index(11, window_bins=4, stride_bins=3) == [
        (0, 4),
        (3, 7),
        (6, 10),
    ]


def test_build_window_index_empty_when_too_short() -> None:
    assert build_window_index(3, window_bins=4, stride_bins=1) == []


def _trial_session(splits: list[str], trial_bins: int = 200, gap: int = 4) -> SessionData:
    """Trials of `trial_bins` separated by `gap` unlabelled-free bins, in order."""
    starts = np.arange(len(splits)) * (trial_bins + gap)
    T = int(starts[-1] + trial_bins + gap)
    rng = np.random.default_rng(0)
    behavior = rng.normal(size=(T, 2)).astype(np.float32)
    return SessionData(
        "trials",
        rng.poisson(0.3, size=(T, 4)).astype(np.int32),
        behavior,
        neuron_id_offset=0,
        trial_spans=np.stack([starts, starts + trial_bins], axis=1),
        trial_splits=np.array(splits),
    )


def test_sliding_windows_split_by_trial_and_keep_training_blind() -> None:
    splits = ["train", "val"] * 6
    session = _trial_session(splits)
    w = sliding_windows(session, window_bins=40, stride_bins=5, holdout_frac=0.5, holdout_seed=3)
    spans = session.trial_spans
    assert spans is not None
    held = {k for *_, k in w["holdout"]}
    assert len(held) == 3 and all(splits[k] == "train" for k in held)
    assert {splits[k] for *_, k in w["val"]} == {"val"}
    train_trials = {k for *_, k in w["train"]}
    assert train_trials and train_trials.isdisjoint(held)
    for split, windows in w.items():
        for start, end, k in windows:
            assert spans[k, 0] <= end - 1 < spans[k, 1]  # the target is inside its trial
            if split == "train":  # no input bin from a holdout or val trial
                for j, (a, b) in enumerate(spans):
                    if j in held or splits[j] != "train":
                        assert end <= a or start >= b
    # Val and holdout windows may look back into the previous trial.
    assert any(start < spans[k, 0] for start, _, k in w["val"])


def _loader_windows(
    monkeypatch: pytest.MonkeyPatch, session: SessionData, **data: object
) -> dict[str, NLBDataset]:
    """build_dataloaders' datasets on `session` for a data config with `data` overrides."""
    from omegaconf import OmegaConf

    from cortex.data import nlb

    monkeypatch.setattr(nlb, "load_sessions", lambda *a, **k: [session])
    cfg = OmegaConf.create(
        {
            "data_root": "unused",
            "dandiset_id": "unused",
            "bin_size_ms": 5,
            "window_ms": 200,
            "stride_ms": 50,
            "max_neurons": 8,
            "holdout_frac": 0.5,
            "batch_size": 4,
            **data,
        }
    )
    loaders = nlb.build_dataloaders(cfg, seed=3)
    assert loaders[1] is not None
    return {
        split: cast(NLBDataset, loader.dataset)
        for split, loader in zip(("train", "holdout", "val"), loaders, strict=True)
    }


def test_train_stride_changes_train_windows_only(monkeypatch: pytest.MonkeyPatch) -> None:
    splits = ["train", "val"] * 6
    session = _trial_session(splits)
    spans = session.trial_spans
    assert spans is not None
    base = _loader_windows(monkeypatch, session)
    default = _loader_windows(monkeypatch, session, train_stride_ms=None)
    dense = _loader_windows(monkeypatch, session, train_stride_ms=5)
    for split in ("train", "holdout", "val"):  # null is the default
        assert default[split].windows == base[split].windows
    for split in ("holdout", "val"):  # selection and scoring sets are unchanged
        assert dense[split].windows == base[split].windows
        np.testing.assert_array_equal(
            dense[split].targets_normalized, base[split].targets_normalized
        )
    np.testing.assert_array_equal(dense["train"].behavior_std, base["train"].behavior_std)
    train = set(dense["train"].windows)
    assert set(base["train"].windows) < train
    assert len(train) > 8 * len(base["train"].windows)  # ~10 phases per 50 ms
    held = {k for _, k in base["holdout"].trial_ids}
    blocked = [(a, b) for k, (a, b) in enumerate(spans) if k in held or splits[k] != "train"]
    for _, start, end in dense["train"].windows:  # no input bin of a holdout or val trial
        assert all(end <= a or start >= b for a, b in blocked)


def test_step_targets_are_the_velocity_at_every_token_end() -> None:
    session = _trial_session(["train", "train", "val"] * 4)
    session.behavior = session.behavior.copy()
    session.behavior[30] = np.nan  # one unlabelled bin inside the first (train) trial
    kwargs = {"holdout_frac": 0.25, "holdout_seed": 1, "token_bin_ms": 50}
    plain = NLBDataset([session], "train", 5, 200, 5, 64, **kwargs)
    ds = NLBDataset([session], "train", 5, 200, 5, 64, **kwargs, step_targets=True)
    assert ds.windows == plain.windows
    spans = session.trial_spans
    assert spans is not None
    in_trial = np.zeros(len(session.behavior), dtype=bool)
    for lo, hi in spans:
        in_trial[lo:hi] = True
    partly_masked = 0
    for i, (_, start, end) in enumerate(ds.windows):
        s = ds[i]
        ends = np.arange(start + 9, end, 10)
        ok = in_trial[ends] & np.isfinite(session.behavior[ends]).all(axis=1)
        np.testing.assert_array_equal(s["step_mask"].numpy(), ok)
        want = (session.behavior[ends] - ds.behavior_mean) / ds.behavior_std
        np.testing.assert_allclose(s["step_behavior"].numpy()[ok], want[ok], rtol=1e-6)
        assert s["step_behavior"].dtype == torch.float32
        torch.testing.assert_close(s["step_behavior"][-1], s["behavior"])
        assert "step_behavior" not in plain[i]
        partly_masked += not ok.all()
    assert partly_masked


def test_training_segments_avoid_holdout_and_val_trials() -> None:
    splits = ["train", "train", "val", "train"] * 3
    session = _trial_session(splits)
    spans = session.trial_spans
    assert spans is not None
    length, kw = 150, {"holdout_frac": 0.25, "holdout_seed": 1}
    starts, train_bin = training_segments(session, length, **kw)
    held = {k for *_, k in sliding_windows(session, 40, 5, **kw)["holdout"]}
    assert held
    T = len(session.bin_counts)
    blocked = np.zeros(T, dtype=bool)
    expected_train = np.zeros(T, dtype=bool)
    for k, (a, b) in enumerate(spans):
        if k in held or splits[k] != "train":
            blocked[a:b] = True
        else:
            expected_train[a:b] = True
    clean = [s for s in range(T - length + 1) if not blocked[s : s + length].any()]
    assert starts.tolist() == clean  # every clean start, and only those
    np.testing.assert_array_equal(train_bin, expected_train)  # gaps and held trials: no targets


def _onset_session(splits: list[str], onset_in_trial: int = 120) -> SessionData:
    """_trial_session with a movement onset `onset_in_trial` bins into every trial."""
    session = _trial_session(splits)
    assert session.trial_spans is not None
    session.trial_onsets = session.trial_spans[:, 0] + onset_in_trial
    return session


def test_onset_windows_stay_inside_their_trial() -> None:
    splits = ["train", "val", "train", "train"]
    session = _onset_session(splits, onset_in_trial=60)
    spans = session.trial_spans
    assert spans is not None
    w = onset_windows(session, window_bins=40, offsets_bins=range(-30, 150, 10))
    for windows in w.values():
        for start, end, k, off in windows:
            assert end - 1 == spans[k, 0] + 60 + off  # target = onset + offset
            assert spans[k, 0] <= start and end <= spans[k, 1]  # no bin of another trial
    # -30 would start 10 bins before the trial, +140 ends past its stop: both dropped.
    offs = {off for *_, off in w["val"]}
    assert offs == set(range(-20, 140, 10))
    assert {splits[k] for *_, k, _ in w["val"]} == {"val"}


def test_onset_windows_share_the_sliding_holdout_draw() -> None:
    session = _onset_session(["train", "val"] * 6)
    kw = {"holdout_frac": 0.5, "holdout_seed": 3}
    sliding = sliding_windows(session, window_bins=40, stride_bins=5, **kw)
    onset = onset_windows(session, window_bins=40, offsets_bins=[0, 20], **kw)
    for split in ("train", "holdout", "val"):
        assert {k for *_, k, _ in onset[split]} == {k for *_, k in sliding[split]}


def test_per_bin_targets_use_train_trial_statistics_only() -> None:
    session = _onset_session(["train", "val"] * 4)
    sliding = NLBDataset([session], "val", 5, 200, 25, 8, holdout_frac=0.25)
    per_bin = NLBDataset(
        [session], "val", 5, 200, 25, 8, holdout_frac=0.25, target_offsets_ms=[-100, 0, 100]
    )
    np.testing.assert_array_equal(per_bin.behavior_mean, sliding.behavior_mean)
    np.testing.assert_array_equal(per_bin.behavior_std, sliding.behavior_std)
    session.behavior[204:408] += 100.0  # the first val trial: must not move the z-scoring
    moved = NLBDataset([session], "val", 5, 200, 25, 8, target_offsets_ms=[-100, 0, 100])
    np.testing.assert_array_equal(moved.behavior_mean, per_bin.behavior_mean)
    assert per_bin.offsets_ms == [-100, 0, 100] * 4


def test_per_bin_inputs_do_not_depend_on_onset() -> None:
    """Moving the onset changes which bins are scored, never what a window ending
    at a given bin contains: it is the same slice of the recording either way."""
    session = _onset_session(["train", "val"] * 3, onset_in_trial=120)
    offsets = list(range(-100, 200, 5))
    a = NLBDataset([session], "val", 5, 200, 25, 8, target_offsets_ms=offsets)
    session.trial_onsets = session.trial_onsets + 7  # type: ignore[operator]
    b = NLBDataset([session], "val", 5, 200, 25, 8, target_offsets_ms=offsets)
    ends_a = {w[2]: i for i, w in enumerate(a.windows)}
    ends_b = {w[2]: i for i, w in enumerate(b.windows)}
    assert set(ends_a) != set(ends_b)  # different bins are scored
    shared = set(ends_a) & set(ends_b)
    assert len(shared) > 10
    for end in shared:
        i, j = ends_a[end], ends_b[end]
        np.testing.assert_array_equal(a.window_counts(i), session.bin_counts[end - 40 : end])
        np.testing.assert_array_equal(a.window_counts(i), b.window_counts(j))
        for key in ("neuron_ids", "time_bins", "values", "behavior"):
            assert torch.equal(a[i][key], b[j][key])


def test_onset_windows_need_onsets() -> None:
    with pytest.raises(ValueError, match="onsets"):
        onset_windows(_trial_session(["train"]), window_bins=40, offsets_bins=[0])
    with pytest.raises(ValueError, match="target_offsets_ms"):
        NLBDataset([_onset_session(["train"])], "train", 5, 200, 25, 8, target_offsets_ms=[3])


def test_sliding_windows_without_trials_use_contiguous_blocks() -> None:
    session = _synthetic_session(n_bins=1000, n_units=4)
    w = sliding_windows(session, window_bins=20, stride_bins=10)
    assert max(e for _, e, _ in w["train"]) <= 800  # train never reaches into val
    assert all(800 <= e - 1 < 900 for _, e, _ in w["val"])
    assert all(e - 1 >= 900 for _, e, _ in w["test"])


def test_sliding_window_splits_share_train_statistics() -> None:
    session = _trial_session(["train", "val"] * 4)
    session.behavior[204:408] += 100.0  # the first val trial: must not move the z-scoring
    a, b = (
        NLBDataset([session], split, 5, 200, 25, 8, holdout_frac=0.25) for split in ("train", "val")
    )
    np.testing.assert_array_equal(a.behavior_mean, b.behavior_mean)
    rows = np.concatenate([session.behavior[s : s + 200] for s in (0, 408, 816, 1224)])
    np.testing.assert_allclose(a.behavior_mean, rows.mean(0), rtol=1e-5)


def test_sliding_window_token_bins_coarsen_time_not_counts() -> None:
    session = _trial_session(["train"] * 2)
    fine = NLBDataset([session], "train", 5, 200, 25, 8)
    coarse = NLBDataset([session], "train", 5, 200, 25, 8, token_bin_ms=50)
    assert int(coarse[0]["time_bins"].max()) < 4
    assert int(fine[0]["time_bins"].max()) >= 4
    with pytest.raises(ValueError, match="token_bin_ms"):
        NLBDataset([session], "train", 5, 200, 25, 8, token_bin_ms=15)


# ── Dataset-level tests via synthetic SessionData ──────────────────────────────


def _synthetic_session(
    n_bins: int,
    n_units: int,
    neuron_id_offset: int = 0,
    seed: int = 0,
) -> SessionData:
    rng = np.random.default_rng(seed)
    bin_counts = rng.poisson(lam=0.3, size=(n_bins, n_units)).astype(np.int32)
    # Fake hand velocity: smoothly varying 2D signal.
    t = np.arange(n_bins, dtype=np.float32) / max(n_bins - 1, 1)
    behavior = np.stack([np.sin(2 * np.pi * t), np.cos(2 * np.pi * t)], axis=1).astype(np.float32)
    return SessionData(
        session_id=f"synthetic-{seed}",
        bin_counts=bin_counts,
        behavior=behavior,
        neuron_id_offset=neuron_id_offset,
    )


def _make_dataset(split: str, sessions: list[SessionData], **overrides: object) -> NLBDataset:
    kwargs: dict[str, object] = {
        "split": split,
        "bin_size_ms": 5,
        "window_ms": 100,
        "stride_ms": 50,
        "max_neurons": 256,
        "spike_value_buckets": 8,
        "sessions": sessions,
    }
    kwargs.update(overrides)
    return NLBDataset(**kwargs)  # type: ignore[arg-type]


def test_dataset_yields_correct_shapes_and_dtypes() -> None:
    session = _synthetic_session(n_bins=400, n_units=32)
    ds = _make_dataset("train", [session])

    assert len(ds) > 0
    item = ds[0]
    assert set(item) == {"neuron_ids", "time_bins", "values", "behavior"}
    assert item["neuron_ids"].dtype == torch.int64
    assert item["time_bins"].dtype == torch.int64
    assert item["values"].dtype == torch.int64
    assert item["behavior"].shape == (2,)
    assert item["behavior"].dtype == torch.float32

    # All event tensors share length E.
    e = item["neuron_ids"].numel()
    assert item["time_bins"].numel() == e
    assert item["values"].numel() == e


def test_dataset_time_bins_are_within_window() -> None:
    session = _synthetic_session(n_bins=400, n_units=32, seed=1)
    ds = _make_dataset("train", [session])
    for item in (ds[i] for i in range(min(5, len(ds)))):
        if item["time_bins"].numel() == 0:
            continue
        assert int(item["time_bins"].max()) < ds.window_bins
        assert int(item["time_bins"].min()) >= 0


def test_dataset_neuron_offset_applied_across_sessions() -> None:
    s1 = _synthetic_session(n_bins=400, n_units=10, neuron_id_offset=0, seed=1)
    s2 = _synthetic_session(n_bins=400, n_units=10, neuron_id_offset=10, seed=2)
    ds = _make_dataset("train", [s1, s2])

    seen_max_per_session = {0: 0, 1: 0}
    for win_idx in range(len(ds)):
        session_idx, _, _ = ds.windows[win_idx]
        item = ds[win_idx]
        if item["neuron_ids"].numel() > 0:
            seen_max_per_session[session_idx] = max(
                seen_max_per_session[session_idx], int(item["neuron_ids"].max())
            )
    # Session 0 ids stay below the offset of session 1; session 1 ids start at 10.
    assert seen_max_per_session[0] < 10
    assert seen_max_per_session[1] >= 10


def test_dataset_rejects_window_not_multiple_of_bin() -> None:
    session = _synthetic_session(n_bins=100, n_units=4)
    with pytest.raises(ValueError, match="multiple of bin_size_ms"):
        _make_dataset("train", [session], window_ms=101)


def test_dataset_rejects_neuron_id_overflow() -> None:
    # max_neurons=8 but offset=0 + n_units=10 → tokenizer would index out of range.
    session = _synthetic_session(n_bins=400, n_units=10, neuron_id_offset=0)
    with pytest.raises(ValueError, match="exceeds max_neurons"):
        ds = _make_dataset("train", [session], max_neurons=8)
        # The check fires lazily on first nonempty window.
        for i in range(len(ds)):
            ds[i]


def test_collate_events_concatenates_with_batch_indices() -> None:
    items = [
        {
            "neuron_ids": torch.tensor([1, 2], dtype=torch.int64),
            "time_bins": torch.tensor([0, 1], dtype=torch.int64),
            "values": torch.tensor([1, 1], dtype=torch.int64),
            "behavior": torch.tensor([0.0, 1.0], dtype=torch.float32),
        },
        {
            "neuron_ids": torch.tensor([3], dtype=torch.int64),
            "time_bins": torch.tensor([2], dtype=torch.int64),
            "values": torch.tensor([1], dtype=torch.int64),
            "behavior": torch.tensor([2.0, 3.0], dtype=torch.float32),
        },
    ]
    batch = collate_events(items)
    np.testing.assert_array_equal(batch["batch_indices"].numpy(), [0, 0, 1])
    np.testing.assert_array_equal(batch["neuron_ids"].numpy(), [1, 2, 3])
    assert batch["behavior"].shape == (2, 2)


def test_dataset_end_to_end_with_collation_and_model() -> None:
    """Sanity: dataset output flows through CortexModel without shape errors."""
    from cortex.models import CortexModel
    from cortex.models.config import CORTEX_XS

    session = _synthetic_session(n_bins=400, n_units=64, seed=3)
    ds = _make_dataset(
        "train",
        [session],
        max_neurons=CORTEX_XS.max_neurons,
        spike_value_buckets=CORTEX_XS.spike_value_buckets,
    )
    items = [ds[i] for i in range(min(4, len(ds)))]
    batch = collate_events(items)

    model = CortexModel(CORTEX_XS).eval()
    with torch.no_grad():
        out = model(
            neuron_ids=batch["neuron_ids"],
            time_bins=batch["time_bins"],
            values=batch["values"],
            batch_indices=batch["batch_indices"],
        )
    assert out["behavior"].shape == (len(items), CORTEX_XS.behavior_dim)
    assert torch.isfinite(out["behavior"]).all()


# ── Velocity / spike alignment and causal trial windows ───────────────────────


def test_velocity_on_bin_grid_respects_gaps() -> None:
    from cortex.data.nlb import velocity_on_bin_grid

    # 1 kHz samples recorded for [0, 0.1) s and [0.5, 0.6) s only (a 400 ms gap).
    ts = np.concatenate([np.arange(0, 0.1, 0.001), np.arange(0.5, 0.6, 0.001)])
    vel = np.stack([ts, -ts], axis=1).astype(np.float32)  # value == its own time
    grid = velocity_on_bin_grid(vel, ts, t0_s=0.0, n_bins=120, bin_size_s=0.005)

    # Bin k covers [5k, 5k+5) ms, so its mean time is 5k + 2 ms.
    for k in (0, 10, 100, 110):
        np.testing.assert_allclose(grid[k, 0], k * 0.005 + 0.002, atol=1e-6)
    # Gap bins are NaN rather than shifted samples from after the gap.
    assert np.isnan(grid[20:100]).all()
    assert np.isfinite(grid[100:120]).all()


def test_velocity_on_bin_grid_differs_from_sequential_reshape() -> None:
    """Regression test: sequential reshaping put post-gap samples in gap bins."""
    from cortex.data.nlb import velocity_on_bin_grid

    ts = np.concatenate([np.arange(0, 0.05, 0.001), np.arange(1.0, 1.05, 0.001)])
    vel = ts[:, None].astype(np.float32)
    grid = velocity_on_bin_grid(vel, ts, t0_s=0.0, n_bins=220, bin_size_s=0.005)
    sequential_bin_10 = vel[50:55].mean()  # what the old reshape put in bin 10
    assert np.isnan(grid[10, 0])
    assert sequential_bin_10 > 0.99  # i.e. the old code was off by ~1 s here


def _trial_source(onsets: list[float], splits: list[str], n_bins: int = 2000):
    from cortex.data.nlb import TrialAlignedSource

    rng = np.random.default_rng(0)
    ts = np.arange(0, n_bins * 0.005, 0.001)
    return TrialAlignedSource(
        bin_counts=rng.poisson(0.2, size=(n_bins, 4)).astype(np.int32),
        t0_s=0.0,
        vel_data=np.stack([ts, ts], axis=1).astype(np.float32),
        vel_timestamps=ts,
        trial_onsets_s=np.array(onsets),
        trial_splits=np.array(splits),
    )


def test_trial_aligned_default_window_is_causal() -> None:
    from cortex.data.nlb import TrialAlignedDataset

    onsets = [2.0, 4.003, 6.0]
    src = _trial_source(onsets, ["train", "train", "train"])
    ds = TrialAlignedDataset(src, "train", window_ms=600)
    assert ds.causal
    for (start, end), onset in zip(ds.windows, onsets, strict=True):
        assert end * 0.005 <= onset + 1e-9  # last input bin ends at/before the target
        assert end - start == 120


def test_trial_aligned_window_positions() -> None:
    from cortex.data.nlb import TrialAlignedDataset

    src = _trial_source([2.0], ["train"])
    causal = TrialAlignedDataset(src, "train", window_ms=600)
    assert causal.windows == [(400 - 120, 400)]  # ends at onset bin 400
    legacy = TrialAlignedDataset(src, "train", window_ms=600, post_target_ms=500)
    assert not legacy.causal
    assert legacy.windows == [(400 - 20, 400 + 100)]  # -100 .. +500 ms
    shifted = TrialAlignedDataset(src, "train", window_ms=600, target_offset_ms=250)
    assert shifted.windows == [(450 - 120, 450)]


def test_trial_aligned_target_uses_timestamp_and_split() -> None:
    from cortex.data.nlb import TrialAlignedDataset

    src = _trial_source([2.0, 3.0, 5.0], ["train", "val", "train"])
    ds = TrialAlignedDataset(src, "train", window_ms=600)
    assert len(ds) == 2
    raw = ds.targets_normalized * ds.behavior_std + ds.behavior_mean
    np.testing.assert_allclose(raw[:, 0], [2.0, 5.0], atol=1e-3)  # vel == time


def test_trial_aligned_skips_targets_inside_velocity_gaps() -> None:
    from dataclasses import replace

    from cortex.data.nlb import TrialAlignedDataset

    src = _trial_source([2.0, 6.0], ["train", "train"])
    keep = (src.vel_timestamps < 5.0) | (src.vel_timestamps > 7.0)  # gap around 6.0
    src = replace(src, vel_data=src.vel_data[keep], vel_timestamps=src.vel_timestamps[keep])
    ds = TrialAlignedDataset(src, "train", window_ms=600)
    assert len(ds) == 1


def test_sliding_windows_drop_unlabelled_targets() -> None:
    from cortex.data.nlb import NLBDataset, SessionData

    beh = np.ones((400, 2), dtype=np.float32)
    beh[200:300] = np.nan  # gap
    sess = SessionData("s", np.ones((400, 4), dtype=np.int32), beh, neuron_id_offset=0)
    ds = NLBDataset(
        split="train",
        bin_size_ms=5,
        window_ms=50,
        stride_ms=5,
        max_neurons=8,
        sessions=[sess],
        split_fractions=(1.0, 0.0, 0.0),
    )
    for i in range(len(ds)):
        assert np.isfinite(ds[i]["behavior"].numpy()).all()
    assert len(ds) == 391 - 100  # 391 windows, 100 have a target in the gap


def test_trial_aligned_multiple_offsets_per_trial() -> None:
    from cortex.data.nlb import TrialAlignedDataset

    src = _trial_source([2.0, 4.0], ["train", "train"])
    ds = TrialAlignedDataset(src, "train", window_ms=600, target_offset_ms=[-100, 0, 250])
    assert len(ds) == 6
    assert ds.trial_ids == [0, 0, 0, 1, 1, 1]
    assert ds.offsets_ms == [-100, 0, 250, -100, 0, 250]
    # every window stays causal: it ends at its own target time
    for (start, end), trial, off in zip(ds.windows, ds.trial_ids, ds.offsets_ms, strict=True):
        assert end == int((src.trial_onsets_s[trial] + off / 1000) / 0.005)
        assert end - start == 120
    # each offset is z-scored on its own: two trials per offset -> targets are +-1
    np.testing.assert_allclose(np.abs(ds.targets_normalized), 1.0, atol=1e-4)
    # reported stats are those of the reference (first) offset: vel == time
    np.testing.assert_allclose(ds.behavior_mean[0], (1.9 + 3.9) / 2, atol=1e-3)


def test_unlabeled_windows_never_touch_excluded_trials() -> None:
    from dataclasses import replace

    from cortex.data.nlb import SpikeWindowDataset, unlabeled_windows

    src = _trial_source([2.0, 6.0], ["train", "val"])
    src = replace(src, trial_spans_s=np.array([[1.0, 3.0], [5.0, 7.5]]))
    wins = unlabeled_windows(src, window_bins=120, stride_bins=10)
    val_lo, val_hi = int(5.0 / 0.005), int(7.5 / 0.005)
    assert wins and all(e <= val_lo or s >= val_hi for s, e in wins)
    assert any(s < int(3.0 / 0.005) for s, _ in wins)  # train trial time is usable
    sample = SpikeWindowDataset(src, wins)[0]
    assert sample["behavior"].shape == (2,) and len(sample["neuron_ids"]) > 0


def test_trial_aligned_rejects_a_reference_offset_it_does_not_sample() -> None:
    from cortex.data.nlb import TrialAlignedDataset

    src = _trial_source([2.0, 4.0], ["train", "train"])
    with pytest.raises(ValueError, match="reference_offset_ms"):
        TrialAlignedDataset(
            src, "train", window_ms=600, target_offset_ms=[-50, 50], reference_offset_ms=0
        )


def test_val_normalisation_unchanged_by_train_offsets() -> None:
    """Training windows at extra offsets must not change how val is scaled."""
    from cortex.data.nlb import TrialAlignedDataset

    src = _trial_source([2.0, 3.0, 4.0, 5.0], ["train", "train", "val", "val"])
    plain = TrialAlignedDataset(src, "train", window_ms=600)
    jittered = TrialAlignedDataset(
        src, "train", window_ms=600, target_offset_ms=[-50, 0, 50], reference_offset_ms=0
    )
    np.testing.assert_allclose(jittered.behavior_mean, plain.behavior_mean)
    np.testing.assert_allclose(jittered.behavior_std, plain.behavior_std)


def test_token_bins_coarsen_time_but_keep_counts() -> None:
    from cortex.data.nlb import TrialAlignedDataset, rebin

    counts = np.arange(24).reshape(6, 4)
    np.testing.assert_array_equal(rebin(counts, 3), counts.reshape(2, 3, 4).sum(1))
    src = _trial_source([2.0, 4.0], ["train", "train"])
    fine = TrialAlignedDataset(src, "train", window_ms=600)
    coarse = TrialAlignedDataset(src, "train", window_ms=600, token_bin_ms=50)
    s = coarse[0]
    assert int(s["time_bins"].max()) < 12  # 600 ms / 50 ms
    np.testing.assert_array_equal(coarse.window_counts(0), fine.window_counts(0))
    assert int(s["values"].sum()) <= int(fine[0]["values"].sum())  # counts merge (and clip)
