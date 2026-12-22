"""History probe (ROADMAP item 2, design D2): does a causal GRU gain from more than 600 ms?

Two unidirectional GRUs (2 layers, 128 units, 50 ms input bins, the sliding
GRU baseline's size and optimiser) differ only in how much history they get:
- windowed: trained on the sliding train windows (600 ms ending at the target
  bin), scored the same way;
- streaming: trained on 3.2 s segments starting at random clean bins (a loss
  at every 50 ms step), scored by streaming from the trial's start_time (a
  task event, not behaviour), so every scored bin has at least 600 ms of
  history and usually much more.
Training segments never contain a bin of a holdout or val trial, and targets
come only from train-trial bins. Inputs never depend on movement onset: it
only picks the scored bins. A clock leak (a state that counts time since the
stream began) is checked by also streaming from a random 0-1 s earlier
start, and history is isolated by also scoring the streaming model on the
600 ms windows alone.

Scored on the per-bin bins (every 5 ms of [onset - 250, onset + 450) ms) of the
seed-0 HOLDOUT trials only; no val target is ever read (a holdout stream that
starts before its trial can include spikes of the preceding trial, val or not,
as input context, like a sliding window does). Budgets are fixed in advance
and the last step is reported (no selection). Writes
benchmarks/training/experiments/history_probe.json.

    python scripts/probe_history.py --seeds 3
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from eval_sliding_window import trial_bootstrap
from torch import Tensor, nn

from cortex.data.nlb import NLBDataset, holdout_trials, load_sessions, rebin
from cortex.models.config import CORTEX_S
from cortex.training.baselines import dense_loader, dense_windows
from cortex.training.eval import r2_score
from cortex.utils.device import hardware_name
from cortex.utils.logging import configure_logging, get_logger

configure_logging(level="INFO", json=False)
log = get_logger(__name__)

BIN_MS, TOKEN = 5, 10  # native bin; 50 ms input bins = 10 native bins
WINDOW = 120  # 600 ms in native bins
OFFSETS_MS = list(range(-250, 450, BIN_MS))
OUT = Path("benchmarks/training/experiments/history_probe.json")


class CausalGRU(nn.Module):
    """Unidirectional GRU with a readout at every step: output g sees inputs <= g."""

    def __init__(self, n_neurons: int, hidden: int = 128, layers: int = 2) -> None:
        super().__init__()
        self.gru = nn.GRU(n_neurons, hidden, layers, batch_first=True, dropout=0.1)
        self.head = nn.Linear(hidden, 2)

    def forward(self, x: Tensor) -> Tensor:
        """(B, T, N) -> (B, T, 2)"""
        out: Tensor = self.head(self.gru(x)[0])
        return out


@torch.no_grad()
def last_step(model: CausalGRU, X: Tensor) -> Tensor:
    model.eval()
    return torch.cat([model(X[i : i + 512])[:, -1] for i in range(0, len(X), 512)])


class Streams:
    """Holdout streams: for each trial and each 5 ms phase, one stream that
    starts at or before the trial's start and puts a 50 ms step boundary on
    every scored bin of that phase."""

    def __init__(
        self,
        counts: np.ndarray,
        trial_start: dict[int, int],
        windows: list[tuple[int, int, int]],
        extra_history: np.ndarray | None = None,
    ) -> None:
        by_phase: dict[tuple[int, int], list[int]] = {}
        for i, (_, (_, end, k)) in enumerate(zip(range(len(windows)), windows, strict=True)):
            by_phase.setdefault((k, end % TOKEN), []).append(i)
        self.items: list[tuple[int, int, list[int], list[int]]] = []  # start, stop, rows, steps
        for j, ((k, _), rows) in enumerate(sorted(by_phase.items())):
            ends = [windows[r][1] for r in rows]
            a = trial_start[k]
            start = a - ((a - ends[0]) % TOKEN)  # start ≡ end (mod 10), start <= a
            if extra_history is not None:
                start -= TOKEN * int(extra_history[j])
            if start < 0 or min(ends) - start < WINDOW:
                raise ValueError("a scored bin has less than 600 ms of history")
            self.items.append((start, max(ends), rows, [(e - start) // TOKEN - 1 for e in ends]))
        self.counts = counts

    @torch.no_grad()
    def predict(self, model: CausalGRU, n_rows: int) -> Tensor:
        model.eval()
        out = torch.empty(n_rows, 2)
        L = max(stop - start for start, stop, *_ in self.items) // TOKEN
        for i in range(0, len(self.items), 256):
            chunk = self.items[i : i + 256]
            x = np.zeros((len(chunk), L, self.counts.shape[1]), np.float32)
            for b, (start, stop, *_) in enumerate(chunk):
                seg = rebin(self.counts[start:stop], TOKEN)
                x[b, : len(seg)] = seg  # zero padding after the end cannot reach earlier steps
            y = model(torch.from_numpy(x))
            for b, (_, _, rows, steps) in enumerate(chunk):
                out[rows] = y[b, steps]
        return out


def train_windowed(
    X: Tensor, Y: Tensor, epochs: int, seed: int, evaluate: Any
) -> tuple[CausalGRU, list[float]]:
    torch.manual_seed(seed)
    model = CausalGRU(X.shape[2])
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    curve = []
    for epoch in range(epochs):
        model.train()
        for b in dense_loader(X, Y, batch_size=32, shuffle=True):
            loss = nn.functional.mse_loss(model(b.features)[:, -1], b.behavior)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        curve.append(evaluate(model))
        log.info("windowed_epoch", seed=seed, epoch=epoch + 1, holdout_per_bin_r2=curve[-1])
    return model, curve


def train_streaming(
    counts: np.ndarray,
    target: np.ndarray,
    target_ok: np.ndarray,
    starts: np.ndarray,
    steps: int,
    seg_steps: int,
    seed: int,
    evaluate: Any,
    eval_every: int,
) -> tuple[CausalGRU, list[float]]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = CausalGRU(counts.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    length = seg_steps * TOKEN
    last = np.arange(seg_steps) * TOKEN + TOKEN - 1  # target bin of each step, segment-relative
    curve = []
    for step in range(steps):
        model.train()
        s = rng.choice(starts, size=32)
        x = np.stack([rebin(counts[a : a + length], TOKEN) for a in s]).astype(np.float32)
        idx = s[:, None] + last[None, :]
        y, ok = torch.from_numpy(target[idx]), torch.from_numpy(target_ok[idx])
        err = (model(torch.from_numpy(x)) - y) ** 2
        loss = err[ok].mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if (step + 1) % eval_every == 0:
            curve.append(evaluate(model))
            log.info("streaming_step", seed=seed, step=step + 1, holdout_per_bin_r2=curve[-1])
    return model, curve


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", default="./data")
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--windowed-epochs", type=int, default=10)
    p.add_argument("--streaming-steps", type=int, default=8000)
    p.add_argument("--segment-steps", type=int, default=64, help="50 ms steps per segment")
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--threads", type=int, default=10)
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args()
    torch.set_num_threads(args.threads)

    (session,) = load_sessions(
        Path(args.data_root), "000128", BIN_MS, CORTEX_S.max_neurons, download=False
    )
    common: dict[str, Any] = {"holdout_frac": 0.1, "holdout_seed": 0}
    train = NLBDataset([session], "train", BIN_MS, 600, 50, CORTEX_S.max_neurons, **common)
    hold = NLBDataset(
        [session],
        "holdout",
        BIN_MS,
        600,
        50,
        CORTEX_S.max_neurons,
        target_offsets_ms=OFFSETS_MS,
        **common,
    )
    X_tr, Y_tr = dense_windows(train, TOKEN)
    X_ho, Y_ho = dense_windows(hold, TOKEN)
    y_ho = Y_ho.numpy()
    trials_ho = np.array([k for _, k in hold.trial_ids])

    # Streaming training data: z-scored velocity (train-trial statistics, as
    # every NLBDataset), targets only in train trials, starts only where the
    # whole segment avoids holdout / val / test trials.
    spans, splits = session.trial_spans, session.trial_splits
    assert spans is not None and splits is not None
    T = len(session.bin_counts)
    held = holdout_trials(np.flatnonzero(splits == "train").tolist(), 0, 0.1)
    blocked_bin = np.zeros(T, bool)
    train_bin = np.zeros(T, bool)
    for k, (a, b) in enumerate(spans):
        if splits[k] == "train" and k not in held:
            train_bin[a:b] = True
        else:
            blocked_bin[a:b] = True
    assert not (train_bin & blocked_bin).any()
    target = ((session.behavior - train.behavior_mean) / train.behavior_std).astype(np.float32)
    target_ok = train_bin[:, None] & np.isfinite(target)
    target = np.nan_to_num(target)
    length = args.segment_steps * TOKEN
    n_blocked = np.concatenate([[0], np.cumsum(blocked_bin)])
    starts = np.arange(T - length + 1)
    starts = starts[n_blocked[starts + length] == n_blocked[starts]]

    trial_start = {int(k): int(spans[k, 0]) for k in np.unique(trials_ho)}
    wins = [(a, b, k) for (_, a, b), (_, k) in zip(hold.windows, hold.trial_ids, strict=True)]
    from_start = Streams(session.bin_counts, trial_start, wins)
    n_streams = len(from_start.items)
    earlier = Streams(
        session.bin_counts,
        trial_start,
        wins,
        np.random.default_rng(1234).integers(0, 21, size=n_streams),  # 0-1 s more history
    )
    context_ms = [
        (windows_end - start) * BIN_MS
        for start, _, rows, _ in from_start.items
        for windows_end in (wins[r][1] for r in rows)
    ]

    def r2(pred: Tensor) -> float:
        return r2_score(Y_ho, pred)

    results: dict[str, list[Tensor]] = {
        "windowed": [],
        "streaming_from_trial_start": [],
        "streaming_random_earlier_start": [],
        "streaming_600ms_windows_only": [],
    }
    curves: dict[str, list[list[float]]] = {"windowed": [], "streaming": []}
    for seed in range(args.seeds):
        t0 = time.time()
        model, curve = train_windowed(
            X_tr, Y_tr, args.windowed_epochs, seed, lambda m: r2(last_step(m, X_ho))
        )
        results["windowed"].append(last_step(model, X_ho))
        curves["windowed"].append(curve)
        t1 = time.time()
        model, curve = train_streaming(
            session.bin_counts,
            target,
            target_ok,
            starts,
            args.streaming_steps,
            args.segment_steps,
            seed,
            lambda m: r2(from_start.predict(m, len(hold))),
            max(1, args.streaming_steps // 8),
        )
        results["streaming_from_trial_start"].append(from_start.predict(model, len(hold)))
        results["streaming_random_earlier_start"].append(earlier.predict(model, len(hold)))
        results["streaming_600ms_windows_only"].append(last_step(model, X_ho))
        curves["streaming"].append(curve)
        log.info(
            "seed_done", seed=seed, windowed_s=round(t1 - t0), streaming_s=round(time.time() - t1)
        )

    point, boot = trial_bootstrap(y_ho, results, trials_ho, args.n_boot)
    per_seed = {n: [r2(q) for q in qs] for n, qs in results.items()}
    # Against the windowed GRU (the probe's question), and the streaming model
    # with and without its history: the same weights, so only history differs.
    pairs = [(name, "windowed") for name in results if name != "windowed"]
    pairs.append(("streaming_from_trial_start", "streaming_600ms_windows_only"))
    diffs = {}
    for a, b in pairs:
        d = boot[a] - boot[b]
        diffs[f"{a} - {b}"] = {
            "point": point[a] - point[b],
            "lo": float(np.percentile(d, 2.5)),
            "hi": float(np.percentile(d, 97.5)),
            "seeds": [x - y for x, y in zip(per_seed[a], per_seed[b], strict=True)],
        }
    s, w = per_seed["streaming_from_trial_start"], per_seed["windowed"]
    hist = diffs["streaming_from_trial_start - streaming_600ms_windows_only"]
    res = {
        "date": time.strftime("%Y-%m-%d"),
        "hardware": hardware_name(torch.device("cpu")),
        "torch": torch.__version__,
        "protocol": {
            "scored": "seed-0 holdout trials, every 5 ms bin of [onset-250, onset+450) ms",
            "n_holdout_trials": len(trial_start),
            "n_scored_bins": len(hold),
            "history_ms_from_trial_start": {
                "min": min(context_ms),
                "median": float(np.median(context_ms)),
                "max": max(context_ms),
            },
            "model": "unidirectional GRU, 2 x 128, dropout 0.1, 50 ms input bins, AdamW lr 1e-3",
            "windowed_training": f"sliding train windows, batch 32, {args.windowed_epochs} epochs",
            "streaming_training": (
                f"{args.streaming_steps} steps of 32 segments x {args.segment_steps} steps "
                f"({length * BIN_MS} ms), random clean starts, loss at every step"
            ),
            "n_streaming_starts": len(starts),
            "reported": "last epoch / step, no selection; no val target read",
            "decision_rule": (
                "gain beyond seed noise iff every streaming seed beats every windowed seed "
                "and the paired trial-bootstrap interval of the mean excludes 0"
            ),
            "history_rule": (
                "added after the first run showed that scoring the streaming model on 600 ms "
                "windows keeps most of its gain: history helps iff streaming from trial start "
                "beats the same weights on 600 ms windows on every seed and the paired "
                "interval excludes 0"
            ),
        },
        "seeds": args.seeds,
        "n_boot": args.n_boot,
        "holdout_per_bin_r2": {
            n: {
                "mean": point[n],
                "seeds": per_seed[n],
                "seed_std": float(np.std(per_seed[n])),
            }
            for n in results
        },
        "differences": diffs,
        "gain_beyond_seed_noise": bool(
            min(s) > max(w) and diffs["streaming_from_trial_start - windowed"]["lo"] > 0
        ),
        "history_helps": bool(min(hist["seeds"]) > 0 and hist["lo"] > 0),
        "curves": curves,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2))
    print(json.dumps({k: res[k] for k in ("holdout_per_bin_r2", "differences")}, indent=1))
    print(
        "gain_beyond_seed_noise:",
        res["gain_beyond_seed_noise"],
        "history_helps:",
        res["history_helps"],
    )


if __name__ == "__main__":
    main()
