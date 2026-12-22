# Streaming cache: profile of the /stream path

Measured: 2026-11-30  
Hardware: 4-thread x86_64 CPU, PyTorch 2.15.0, `CORTEX_DEVICE=cpu`  
Model: Cortex-XS, `benchmarks/training/cortex_xs_tok50_seed0_final.pt` (causal, 600 ms window, 50 ms tokens)  
Input: 400 consecutive MC_Maze windows from the first trial onset onwards, one every 50 ms
(the stream cadence), tokenized exactly as in training  
Raw numbers: [`stream_cache.json`](stream_cache.json)

**Decision: the streaming cache was removed.** Caching tokenizer embeddings could save at most
0.7% of the forward pass. Caching cross-attention K/V per event could save at most 2.5–3.6%
(0.25–0.35 ms), and only with a 100% hit rate from a precomputed table. That is about 1% of the
30 ms `/stream` round trip measured here, and about 2% of the 14 ms round trip after the batch
timeout default became 0 (see the follow-up below).

## Where a streaming window's time goes (batch 1)

Each section is timed on precomputed inputs, so the rows do not sum exactly to the full forward.

| Section | mean ms | p50 ms | p99 ms | share of forward |
|---|---|---|---|---|
| **full forward** | **9.98** | 9.75 | 16.57 | 100% |
| tokenizer (3 embedding lookups) | 0.07 | 0.05 | 0.37 | 0.7% |
| pack_events | 0.15 | 0.11 | 0.65 | 1.5% |
| cross-attn K/V (`norm_kv` + `kv_proj`) | 0.26 | 0.22 | 0.82 | 2.6% |
| cross-attn rest (q, SDPA, out) | 0.74 | 0.66 | 2.43 | 7.4% |
| self-attention, 5 blocks | 8.37 | 7.77 | 17.16 | 84% |
| behavior head | 0.35 | 0.31 | 0.97 | 3.5% |

Events per window: mean 201, p50 187, max 304.

## Can per-event K/V be reused across sliding windows?

Tokens carry **window-relative** time bins. When the window slides 50 ms, every surviving spike's
`time_bin` drops by one. That changes its embedding and so its K/V, because LayerNorm and
`kv_proj` act on the summed embedding. A spike's K/V therefore cannot be carried to the next
window. K/V is an exact function of the full `(neuron_id, time_bin, value)` token and nothing else,
so the only exact cache key is that triple.

| Reuse of a window's events (windows 2–400) | share |
|---|---|
| Same spike (neuron, absolute bin) present in the previous window | 91.7% |
| Same token (neuron, relative bin, value) in the previous window | 21.5% |
| Same token in *any* earlier window (unbounded cache) | 96.0% |

The deleted `StreamingEmbeddingCache` keyed pages by `(session_id, bin_start)`, i.e. absolute
time. Wired in, it would have reused the 91.7% of entries that were wrong, not right. The
`/stream` protocol also carries no session id, so there was nothing to key on per stream.

## Upper bound: an exact K/V memo

Since K/V is a function of the token alone, the best possible cache is a precomputed table over
every reachable token: 137 neurons × 12 bins × 8 value buckets × (2 × 256), **25.7 MB** for XS
(about 4× that for Cortex-S at `max_neurons=512`). The tokenizer, `norm_kv` and `kv_proj` become
one gather. Its output matches the uncached forward exactly (max abs error 0.0 over 50 windows).

Interleaved A/B over the same 400 windows, 3 timed rounds, alternating which path runs first:

| Path | mean ms | p50 ms | p99 ms |
|---|---|---|---|
| uncached forward | 9.98 | 9.75 | 16.57 |
| K/V memo forward | 9.74 | 9.32 | 15.90 |
| paired saving | 0.25 | 0.35 | — |

A cache that only reuses earlier windows would hit at most 96%, or 21.5% if it keeps only the
previous window, and pays lookup cost on misses. So 0.25–0.35 ms is the ceiling for any K/V cache
on this model.

## End to end through the WebSocket endpoint

Same 400 windows sent as `StreamFrame`s, one session, paced at 50 ms, to
`uvicorn cortex.serve.app:app` (Cortex-XS checkpoint, CPU, default scheduler settings). The first
20 frames are discarded as warmup.

| | mean ms | p50 ms | p99 ms |
|---|---|---|---|
| client round trip | 31.6 | 30.4 | 55.5 |
| server-reported latency | 30.1 | 28.9 | 54.1 |

The forward is a third of that. The memo's 0.3 ms ceiling is about 1% of the round trip, less
than the run-to-run spread. Two things cost more and are untouched by any cache:

- **Batch timeout on a lone stream.** Mean batch size was 1.01 (409 requests in 403 batches), so
  almost every frame waited the full `batch_timeout_ms` = 5 ms for company that never came.
- **Worker time inside the server.** The worker's `cortex_inference_latency_seconds` averaged
  23 ms per batch, against 10 ms for the same forward in a standalone process.

Follow-up (2026-12-05, [serving results](../serving/results.md#batch-timeout-5-ms-vs-0)): the
default batch timeout is now 0, which cut the paired `/stream` round trip from about 19 ms to 14 ms.
The worker gap is CPU threads waking up after idling between paced frames, not server overhead.

## Reproduce

```bash
make data checkpoints
CORTEX_MODEL=xs CORTEX_CHECKPOINT=benchmarks/training/cortex_xs_tok50_seed0_final.pt \
    CORTEX_DEVICE=cpu uvicorn cortex.serve.app:app --port 8000 &
python scripts/profile_stream.py --ws-url ws://127.0.0.1:8000/stream
```

Without `--ws-url` the script runs the in-process measurements only.
