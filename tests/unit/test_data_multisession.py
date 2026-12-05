"""Multi-session data: allow-list, registry, leakage audit, samples (synthetic sources)."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
import torch

from cortex.data.multisession import (
    MC_MAZE,
    SESSIONS,
    LoadedSession,
    MultiSessionDataset,
    UnitRegistry,
    assert_manifest_clean,
    build_manifest,
    check_allowed,
    holdout_trials,
    pretrain_windows,
    velocity_stats,
)
from cortex.data.nlb import TrialAlignedSource, collate_events


def _source(n_bins: int = 4000, n_units: int = 6, seed: int = 0) -> TrialAlignedSource:
    """20 s of spikes at 5 ms, 10 trials of 1 s every 2 s; trials 3 and 7 are val."""
    rng = np.random.default_rng(seed)
    spans = np.array([[2.0 * k, 2.0 * k + 1.0] for k in range(10)])
    splits = np.array(["val" if k in (3, 7) else "train" for k in range(10)])
    return TrialAlignedSource(
        bin_counts=rng.poisson(0.2, (n_bins, n_units)).astype(np.int32),
        t0_s=0.0,
        vel_data=np.zeros((0, 2), np.float32),
        vel_timestamps=np.zeros(0),
        trial_onsets_s=spans[:, 0] + 0.5,
        trial_splits=splits,
        trial_spans_s=spans,
    )


def _session(name: str, n_units: int = 6, seed: int = 0) -> LoadedSession:
    src = _source(n_units=n_units, seed=seed)
    t = np.arange(len(src.bin_counts), dtype=np.float32)
    vel = np.stack([np.sin(t / 50), np.cos(t / 50)], 1).astype(np.float32)
    vel[:100] = np.nan  # an unlabelled stretch
    return LoadedSession(SESSIONS[name], src, vel, 5)


def test_allow_list_refuses_test_files_and_unknown_sessions() -> None:
    check_allowed(SESSIONS[MC_MAZE])
    test_file = dataclasses.replace(
        SESSIONS[MC_MAZE], path="000128/sub-Jenkins/sub-Jenkins_ses-full_desc-test_ecephys.nwb"
    )
    with pytest.raises(ValueError, match="test files"):
        check_allowed(test_file)
    with pytest.raises(ValueError, match="allow-list"):
        check_allowed(dataclasses.replace(SESSIONS["mc_rtt"], name="mystery"))


def test_allow_list_refuses_another_copy_of_mc_maze_day() -> None:
    spec = SESSIONS["mc_maze_small"]
    dup = dataclasses.replace(spec, date=SESSIONS[MC_MAZE].date)
    SESSIONS["dup"] = dataclasses.replace(dup, name="dup")
    try:
        with pytest.raises(ValueError, match="MC_Maze's session"):
            check_allowed(SESSIONS["dup"])
    finally:
        del SESSIONS["dup"]


def test_registry_is_append_only_and_contiguous() -> None:
    reg = UnitRegistry()
    reg.append("a", 3)
    reg.append("b", 5)
    assert (reg.offset("a"), reg.offset("b"), reg.n_units) == (0, 3, 8)
    before = reg.offset("b")
    reg.append("c", 2)
    assert reg.offset("b") == before and reg.offset("c") == 8
    with pytest.raises(ValueError):
        reg.append("a", 1)
    assert reg.unit_session(12).tolist() == [0] * 3 + [1] * 5 + [2] * 2 + [0] * 2
    assert UnitRegistry.from_json(reg.to_json()) == reg


def test_holdout_trials_matches_train_benchmark_draw() -> None:
    ids = [0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
    rng = np.random.default_rng(3)
    trials = sorted(set(ids))
    expected = set(rng.choice(trials, size=int(len(trials) * 0.2), replace=False).tolist())
    assert holdout_trials(ids, seed=3, frac=0.2) == expected


def test_mc_maze_windows_avoid_val_and_holdout_trials() -> None:
    s = _session(MC_MAZE)
    w = pretrain_windows(s, window_bins=40, stride_bins=10, exclude_trials={5})
    blocked = s.source.trial_spans_s[[3, 5, 7]]  # val trials 3, 7 and holdout trial 5
    for start, end in w:
        t0, t1 = start * 0.005, end * 0.005
        assert not ((blocked[:, 0] < t1) & (blocked[:, 1] > t0)).any()
    assert w  # but other windows remain


def test_other_sessions_keep_their_own_val_trials() -> None:
    # Another session's NLB val split is not ours, so it stays in the mix.
    s = _session("mc_maze_small")
    assert len(pretrain_windows(s, 40, 10)) > len(pretrain_windows(_session(MC_MAZE), 40, 10))


def test_manifest_audit_catches_val_overlap() -> None:
    s = _session(MC_MAZE)
    clean = [(0, a, e) for a, e in pretrain_windows(s, 40, 10)]
    assert_manifest_clean(build_manifest([s], clean), s.source)
    leaky = [*clean, (0, 1220, 1260)]  # 6.1-6.3 s, inside val trial 3 (6.0-7.0 s)
    with pytest.raises(AssertionError, match="overlaps"):
        assert_manifest_clean(build_manifest([s], leaky), s.source)


def test_manifest_audit_catches_test_file() -> None:
    s = _session(MC_MAZE)
    manifest = build_manifest([s], [])
    manifest[0]["path"] = "000128/x_desc-test_ecephys.nwb"
    with pytest.raises(AssertionError, match="test file"):
        assert_manifest_clean(manifest, s.source)


def test_multisession_samples_offsets_masks_and_ranges() -> None:
    a, b = _session(MC_MAZE, n_units=6), _session("mc_rtt", n_units=4, seed=1)
    reg = UnitRegistry()
    reg.append(MC_MAZE, 6)
    reg.append("mc_rtt", 4)
    windows = [(0, 0, 40), (1, 200, 240), (1, 0, 40)]
    stats = [velocity_stats(a, [(0, 40)]), velocity_stats(b, [(200, 240)])]
    ds = MultiSessionDataset([a, b], reg, windows, stats, rebin_factor=10, max_neurons=16)
    s0, s1, s2 = ds[0], ds[1], ds[2]
    assert s0["neuron_ids"].max() < 6 and s1["neuron_ids"].min() >= 6
    assert s1["unit_range"].tolist() == [6, 10]
    assert s0["time_bins"].max() < 4  # 40 bins rebinned by 10
    assert not s2["behavior_mask"] and bool(s1["behavior_mask"])  # bins < 100 are NaN
    assert torch.equal(s2["behavior"], torch.zeros(2))
    batch = collate_events([s0, s1, s2])
    assert batch["unit_range"].shape == (3, 2) and batch["behavior_mask"].shape == (3,)


def test_session_weights_follow_sqrt_of_size() -> None:
    a, b = _session(MC_MAZE), _session("mc_rtt", seed=1)
    reg = UnitRegistry()
    reg.append(MC_MAZE, 6)
    reg.append("mc_rtt", 6)
    windows = [(0, 0, 40)] * 16 + [(1, 0, 40)] * 4
    stats = [np.stack([np.zeros(2), np.ones(2)])] * 2
    w = MultiSessionDataset([a, b], reg, windows, stats, 1, 16).session_weights()
    mass = [float(w[:16].sum()), float(w[16:].sum())]
    assert mass[0] / mass[1] == pytest.approx(2.0)  # sqrt(16) / sqrt(4)
