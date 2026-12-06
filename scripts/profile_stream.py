"""Profile the /stream path: where a streaming window's forward time goes, and
whether caching per-event cross-attention K/V across sliding windows can pay.

Replays MC_Maze as a live stream: 600 ms causal windows ending every 50 ms
(the stream cadence), tokenized exactly as the selected recipe trains them
(5 ms bins summed into 50 ms token bins, one event per nonzero (neuron, bin)).

Three measurements:
  1. Section timings of the batch-1 forward on the real checkpoint.
  2. K/V reuse across consecutive windows, under the two possible cache keys:
     absolute spike time (what StreamingEmbeddingCache keys on) and the full
     (neuron_id, time_bin, value) token. Tokens use window-relative time bins,
     so only the second key is exact.
  3. An exact K/V memo (a gather from a precomputed per-token K/V table) in
     place of tokenizer + norm_kv + kv_proj: the upper bound on what any
     per-event K/V cache can save, since every lookup is a hit.

Usage:
    python scripts/profile_stream.py --checkpoint benchmarks/training/cortex_xs_tok50_seed0_final.pt
Output: benchmarks/profiling/stream_cache.md and .json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import platform
import time
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

from cortex.data.nlb import events_from_bin_matrix, load_trial_aligned_source, rebin
from cortex.models.config import config_from_checkpoint
from cortex.models.cortex import CortexModel, load_weights, pack_events, unwrap_state_dict
from cortex.models.perceiver import attend
from cortex.utils.logging import configure_logging

NWB = "data/000128/sub-Jenkins/sub-Jenkins_ses-full_desc-train_behavior+ecephys.nwb"
OUT = Path("benchmarks/profiling")


def stream_windows(
    counts: np.ndarray,
    n: int,
    start: int,
    window_bins: int,
    stride_bins: int,
    factor: int,
    buckets: int,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """n consecutive causal windows as (neuron_ids, rel_time_bins, values)."""
    out = []
    for i in range(n):
        end = start + window_bins + i * stride_bins
        out.append(events_from_bin_matrix(rebin(counts[end - window_bins : end], factor), buckets))
    return out


def reuse_stats(
    windows: list[tuple[np.ndarray, np.ndarray, np.ndarray]], factor_ms: int
) -> dict[str, float]:
    """Share of each window's events whose K/V an earlier window already computed."""
    abs_prev: set[tuple[int, int]] = set()
    tok_prev: set[tuple[int, int, int]] = set()
    tok_seen: set[tuple[int, int, int]] = set()
    abs_hits = tok_prev_hits = tok_seen_hits = total = 0
    for w, (nid, tb, val) in enumerate(windows):
        # Window w's bin k covers absolute token bin w + k (stride = one token bin).
        abs_keys = {(int(n), w + int(t)) for n, t in zip(nid, tb, strict=True)}
        tok_keys = {(int(n), int(t), int(v)) for n, t, v in zip(nid, tb, val, strict=True)}
        if w:  # skip the cold first window
            total += len(tok_keys)
            abs_hits += len(abs_keys & abs_prev)
            tok_prev_hits += len(tok_keys & tok_prev)
            tok_seen_hits += len(tok_keys & tok_seen)
        abs_prev, tok_prev = abs_keys, tok_keys
        tok_seen |= tok_keys
    return {
        "same_spike_in_previous_window": abs_hits / total,
        "same_token_in_previous_window": tok_prev_hits / total,
        "same_token_in_any_earlier_window": tok_seen_hits / total,
        "distinct_tokens_seen": float(len(tok_seen)),
    }


def timed(fn: Callable[[], Any], iters: int, warmup: int = 20) -> dict[str, float]:
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) * 1000)
    a = np.asarray(ts)
    return {
        "mean_ms": float(a.mean()),
        "p50_ms": float(np.median(a)),
        "p99_ms": float(np.percentile(a, 99)),
    }


def ab_compare(
    model: CortexModel,
    memo: Callable[..., Tensor],
    tensors: list[tuple[Tensor, ...]],
    rounds: int,
) -> dict[str, dict[str, float]]:
    """Interleaved A/B over the same windows: each round runs every window
    through both paths, alternating which goes first, so drift and cache
    warmth hit both equally. Reports per-call stats and the paired delta."""
    base: list[float] = []
    fast: list[float] = []
    for r in range(rounds):
        for i, (nid, tb, val) in enumerate(tensors):
            w = (nid, tb, val, torch.zeros_like(nid))
            order = [(base, partial(model, *w)), (fast, partial(memo, *w))]
            for sink, fn in order if (r + i) % 2 else order[::-1]:
                t0 = time.perf_counter()
                fn()
                if r:  # round 0 is warmup
                    sink.append((time.perf_counter() - t0) * 1000)

    def stats(a: np.ndarray) -> dict[str, float]:
        return {
            "mean_ms": float(a.mean()),
            "p50_ms": float(np.median(a)),
            "p99_ms": float(np.percentile(a, 99)),
        }

    b, f = np.asarray(base), np.asarray(fast)
    return {
        "full_forward": stats(b),
        "full_forward_kv_memo": stats(f),
        "paired_delta (uncached - memo)": stats(b - f),
    }


async def stream_over_ws(
    url: str, windows: list[tuple[np.ndarray, np.ndarray, np.ndarray]], period_ms: float
) -> dict[str, dict[str, float]]:
    """Send every window as a StreamFrame at the stream cadence, one session.

    Returns client round-trip and server-reported latency (frame received to
    response built: validation, scheduler queue and batch wait, forward).
    """
    import websockets

    rtt: list[float] = []
    server: list[float] = []
    async with websockets.connect(url, max_size=None) as ws:
        for seq, (nid, tb, val) in enumerate(windows):
            frame = {
                "sequence_number": seq,
                "events": [
                    {"neuron_id": int(n), "time_bin": int(t), "value": int(v)}
                    for n, t, v in zip(nid, tb, val, strict=True)
                ],
            }
            t0 = time.perf_counter()
            await ws.send(json.dumps(frame))
            reply = json.loads(await ws.recv())
            elapsed = (time.perf_counter() - t0) * 1000
            if "latency_ms" not in reply:
                raise RuntimeError(f"stream error: {reply}")
            if seq >= 20:  # warmup
                rtt.append(elapsed)
                server.append(reply["latency_ms"])
            await asyncio.sleep(max(0.0, period_ms - elapsed) / 1000)

    def stats(a: list[float]) -> dict[str, float]:
        x = np.asarray(a)
        return {
            "mean_ms": float(x.mean()),
            "p50_ms": float(np.median(x)),
            "p99_ms": float(np.percentile(x, 99)),
        }

    return {"ws_round_trip": stats(rtt), "ws_server_latency": stats(server)}


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--checkpoint", default="benchmarks/training/cortex_xs_tok50_seed0_final.pt")
    p.add_argument("--nwb", default=NWB)
    p.add_argument("--windows", type=int, default=400)
    p.add_argument("--iters", type=int, default=400)
    p.add_argument(
        "--ws-url",
        default=None,
        help="also stream the windows through a running server, e.g. ws://127.0.0.1:8000/stream",
    )
    p.add_argument("--ab-rounds", type=int, default=4)
    p.add_argument("--threads", type=int, default=torch.get_num_threads())
    args = p.parse_args()
    configure_logging(level="WARNING", json=False)
    torch.set_num_threads(args.threads)

    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    proto = payload["protocol"]
    cfg = config_from_checkpoint(payload["config"])
    model = CortexModel(cfg).eval()
    load_weights(model, unwrap_state_dict(payload))

    src = load_trial_aligned_source(Path(args.nwb), bin_size_ms=5)
    factor = proto["token_bin_ms"] // 5
    window_bins = proto["window_ms"] // 5
    first_onset = int((np.nanmin(src.trial_onsets_s) - src.t0_s) / 0.005)
    windows = stream_windows(
        src.bin_counts,
        args.windows,
        first_onset,
        window_bins,
        factor,
        factor,
        cfg.spike_value_buckets,
    )
    n_events = np.asarray([len(w[0]) for w in windows])
    reuse = reuse_stats(windows, proto["token_bin_ms"])

    tensors = [tuple(torch.from_numpy(a) for a in w) for w in windows]
    it = iter(range(10**9))

    def nxt() -> tuple[Tensor, Tensor, Tensor, Tensor]:
        nid, tb, val = tensors[next(it) % len(tensors)]
        return nid, tb, val, torch.zeros_like(nid)

    enc, xa = model.encoder, model.encoder.cross_attn
    n_neurons, n_bins = int(src.bin_counts.shape[1]), window_bins // factor

    # Exact per-token K/V table over every reachable (neuron, rel_bin, value).
    with torch.inference_mode():
        nn_, tt, vv = torch.meshgrid(
            torch.arange(n_neurons),
            torch.arange(n_bins),
            torch.arange(cfg.spike_value_buckets),
            indexing="ij",
        )
        table = xa.kv_proj(xa.norm_kv(model.tokenizer(nn_.flatten(), tt.flatten(), vv.flatten())))
    stride_n, stride_t = n_bins * cfg.spike_value_buckets, cfg.spike_value_buckets

    def forward_memo(nid: Tensor, tb: Tensor, val: Tensor, bi: Tensor) -> Tensor:
        kv, mask = pack_events(table[nid * stride_n + tb * stride_t + val], bi)
        k, v = kv.chunk(2, dim=-1)
        lat = enc.latents.expand(kv.shape[0], -1, -1)
        x = lat + xa.out_proj(attend(xa.q_proj(xa.norm_q(lat)), k, v, xa.heads, mask))
        for blk in enc.self_attn_blocks:
            x = blk(x)
        out: Tensor = model.behavior_head(enc.final_norm(x))
        return out

    # Correctness of the memo against the uncached forward pass.
    with torch.inference_mode():
        max_err = max(
            float((model(*w)["behavior"] - forward_memo(*w)).abs().max())
            for w in (nxt() for _ in range(50))
        )

    # Per-section timings, each on its own precomputed inputs (batch 1).
    with torch.inference_mode():
        w = nxt()
        toks = model.tokenizer(*w[:3])
        packed, mask = pack_events(toks, w[3])
        lat0 = enc.latents.expand(1, -1, -1)
        x_ca = xa(lat0, packed, mask)
        q = xa.q_proj(xa.norm_q(lat0))
        k, v = xa.kv_proj(xa.norm_kv(packed)).chunk(2, dim=-1)
        sec = {
            "tokenizer": timed(lambda: model.tokenizer(*w[:3]), args.iters),
            "pack_events": timed(lambda: pack_events(toks, w[3]), args.iters),
            "cross_attn_kv (norm_kv + kv_proj)": timed(
                lambda: xa.kv_proj(xa.norm_kv(packed)), args.iters
            ),
            "cross_attn_rest (q, sdpa, out)": timed(
                lambda: xa.out_proj(attend(xa.q_proj(xa.norm_q(lat0)), k, v, xa.heads, mask)),
                args.iters,
            ),
            "kv_memo_gather + pack": timed(
                lambda: pack_events(table[w[0] * stride_n + w[1] * stride_t + w[2]], w[3]),
                args.iters,
            ),
            "self_attn_all": timed(lambda: [blk(x_ca) for blk in enc.self_attn_blocks], args.iters),
            "behavior_head": timed(lambda: model.behavior_head(enc.final_norm(x_ca)), args.iters),
        }
        del q
        sec.update(ab_compare(model, forward_memo, tensors, args.ab_rounds))

    if args.ws_url:
        sec.update(asyncio.run(stream_over_ws(args.ws_url, windows, proto["token_bin_ms"])))

    full = sec["full_forward"]["mean_ms"]
    result: dict[str, Any] = {
        "checkpoint": args.checkpoint,
        "protocol": proto,
        "hardware": f"cpu ({platform.machine()}, {args.threads} threads), torch {torch.__version__}",
        "windows": args.windows,
        "events_per_window": {
            "mean": float(n_events.mean()),
            "p50": float(np.median(n_events)),
            "max": int(n_events.max()),
        },
        "reuse": reuse,
        "kv_table_mb": table.numel() * table.element_size() / 2**20,
        "kv_memo_max_abs_err": max_err,
        "sections": sec,
        "share_of_forward": {k: v["mean_ms"] / full for k, v in sec.items()},
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "stream_cache.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
