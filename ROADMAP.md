# Roadmap

This file is the one tracker for cortex-engine: what is open, what is in flight,
and what waits on a GPU. Numbers live in [`BENCHMARKS.md`](BENCHMARKS.md); this
file says what to do next. Every session that opens, merges or closes a PR updates
the "In flight" list below in the same PR.

## Status at a glance

**Next:** per-time-bin targets (step 2, CPU). Steps 1 and 1b are done. On
sliding windows ([report](benchmarks/training/sliding_window.md)) a recipe
chosen on the holdout (batch 128, lr 1e-4) lifts Cortex from 0.861 to 0.886. It
now beats the Transformer (+0.008, 95% CI +0.004 to +0.012) but still trails the
GRU (−0.013, 95% CI −0.017 to −0.009), which a matched holdout sweep did not
improve.

**Order of the remaining work.** CPU work comes first. Anything that needs an
NVIDIA GPU goes on the item 1 list and waits for the single A10 session at the end.

1. ~~Training on the FSDP loop~~: done. Trial-aligned training moved (#31);
   sliding windows re-run with a leak-free trial split (#34).
1b. ~~Close the sliding-window gap with the GRU~~: done, partly closed. The gap
   went from −0.038 to −0.013 and is still resolvable; Cortex trails the GRU
   (#35).
2. Per-time-bin targets (item 2): holdout selection, 3 seeds, the GRU trained on
   the same targets, judged by paired bootstrap intervals. If the result is
   unresolved, say so.
3. Optional: multi-session Tiers B and C (item 2). Several GB of downloads; ask
   Peter first.
4. Docker on the Mac: `make docker-up-cpu` end to end and image sizes. The Grafana
   screenshots are done (#32, from the compose images on Linux).
5. W&B run links, on the Mac: `make train-xs WANDB=1`.
6. README in Peter's voice as a computational neuroscience researcher (he gives
   his website URL). README tone stays as it is until this step.
7. The A10 session: the item 1 list, top to bottom, once.

**In flight (open PRs)**

| PR | What | Blocks |
|---|---|---|
| #36 | Repo cleanup: bug fixes, dead code, comments, packaging, CI, Docker/Helm, docs, A10 list; committed results reproduce bit for bit (#35, the sliding-window recipe, merged) | nothing |

**Definition-of-done items still open** (from [`CLAUDE.md`](CLAUDE.md); every
other phase deliverable is done)

| Phase | Item | Where it is handled |
|---|---|---|
| 1 | Cortex-M trains to convergence | A10 session, item 1 |
| 1 | Best Cortex beats all three baselines. One target per trial: trails GRU 0.725 and Transformer 0.711, and the GRU gap (−0.022, 95% CI −0.051 to +0.007) is not resolvable. Sliding windows: resolvable; Cortex 0.886 beats the Transformer 0.878 and Wiener 0.572 but trails the GRU 0.899 (−0.013, 95% CI −0.017 to −0.009) | item 2 |
| 1 | W&B run links in the training results doc (logging is ready: `make train-xs WANDB=1`, #30; no run logged) | step 5 above, on the Mac |
| 2 | Kernel speedup at production shapes, compared with SDPA / cuBLAS | A10 session, item 1 |
| 3 | p99 under 30 ms for Cortex-S through the scheduler | A10 session, item 1 |
| 3 | 5× throughput over naive PyTorch (CPU: 1.16×) | A10 session, item 1; item 4 |
| 3 | GPU utilisation above 80% at peak | A10 session, item 1 |

The numbered items below are ordered by how much they change what the project
can claim. The 2026-11 re-measurement turned several headline claims into open
questions.

## 1. A10 re-run of the numbers that need a GPU

**Pending: one rented A10 session (~2 hours), done once at the end**, after every
CPU step in the order above, so it measures the final code and model. Not started:
there is no GPU yet. Nothing else in this file depends on it.

This is the only GPU to-do list. Work that needs an NVIDIA GPU (serving latency,
Triton kernels and their tests, Cortex-M training, anything CUDA-only) is never run
mid-task: it is added here, with its exact command, in the same PR as the work that
creates it, and CPU work carries on. Before the session, check that the list is
complete, ordered and runnable top to bottom.

Why an A10: the latency target is "p99 under 30 ms for Cortex-S on a single A10",
and the Triton kernels only run on NVIDIA GPUs. The earlier A10 serving and kernel
numbers are superseded (serving skipped the scheduler; kernels were compared with an
eager reference instead of SDPA), and the serving code has changed since (batch
timeout default 0, streaming cache removed).

The session, top to bottom (the box needs git-lfs and push access to the repo):

```bash
# Setup
git clone https://github.com/peterajhgraham/cortex-engine.git && cd cortex-engine
make checkpoints                       # trained weights from git-lfs
make dev-install
make data                              # MC_Maze, ~690 MB; Cortex-M training needs it
git config user.name "Peter Alexander 捷虎 Graham" && git config user.email peterajhgraham@gmail.com
git switch -c a10-session
mkdir -p benchmarks/serving/a10
nvidia-smi -L | tee benchmarks/serving/a10/gpu.txt     # the GPU name for every result

# 1. Scheduler p99 against the 30 ms SLO, and GPU utilisation at peak
python scripts/load_test.py --compare --model s --concurrency 8 --requests 500 \
    --output benchmarks/serving/a10/cortex_s_c8.md
nvidia-smi dmon -s u > benchmarks/serving/a10/gpu_util_c32.txt & DMON=$!
python scripts/load_test.py --compare --model s --concurrency 32 --requests 2000 \
    --output benchmarks/serving/a10/cortex_s_c32.md
kill $DMON

# 2. Batch timeout 0 (default, chosen on CPU) vs 5 ms
python scripts/load_test.py --model s --concurrency 32 --requests 2000 --batch-timeout-ms 0 \
    --output benchmarks/serving/a10/cortex_s_c32_bt0.md
python scripts/load_test.py --model s --concurrency 32 --requests 2000 --batch-timeout-ms 5 \
    --output benchmarks/serving/a10/cortex_s_c32_bt5.md

# 3. Batch-1 latency (replaces the superseded ~3.9 ms forward)
python scripts/load_test.py --compare --model s --concurrency 1 --requests 500 \
    --output benchmarks/serving/a10/cortex_s_c1.md

# 4. Kernel sweeps against SDPA / cuBLAS (fills the sdpa_masked_ms column)
make bench-kernels

# 5. Triton correctness tests (no CI runner covers them; item 7)
make test-gpu 2>&1 | tee benchmarks/kernels/test_gpu_a10.log

# 6. Cortex-M, never trained (Phase 1: all three sizes train to convergence)
make train-m

# Ship the results
git add benchmarks/ && git commit -m "[a10] GPU session results" && git push -u origin a10-session
```

Back on the Mac, after merging the session branch: `make eval` scores Cortex-M with
the other checkpoints on CPU. Running `make eval` on the A10 would overwrite the CPU
reference report, and every accuracy number so far comes from CPU.

Not yet runnable; each one's command lands with the PR that writes its code:

- Batch-1 latency with CUDA graphs / `torch.compile(mode="reduce-overhead")` (item 4).
- Real INT8 GEMM speed and memory (item 6).
- Multi-session tokens/s, to size Tiers B and C: only if step 3 of the order is
  approved.

Optional, only if every accuracy number should come from one machine: rerun the
decoding baselines and Cortex on the A10 with
`python scripts/eval_trial_aligned.py --neural-baselines --checkpoint <ckpt> ... --out benchmarks/training/a10/trial_aligned_causal.md`
(under `a10/` so the CPU reports stay the reference).

Rules: never estimate a GPU number; record the GPU name in every result; move each
BENCHMARKS.md row from "pending" to "measured" with a link to its report.

## 2. Close the gap to the baselines

**Partly done (2026-11-30, [experiment log](benchmarks/training/experiments/README.md)).**
Holdout selection plus 50 ms token bins lifted Cortex-XS from 0.617 to
0.705 ± 0.019 val R² (3 seeds), above the Wiener filter (0.671) on every seed.
The baselines gain from the same bins (GRU 0.725 ± 0.007, Transformer 0.711), so
the GRU still leads by about one seed std. Tested and rejected: target-offset
jitter, dropout / event dropout / weight decay, masked-spike pretraining and an
auxiliary masked-spike loss. Cortex-S at 50 ms scores 0.631. A second sweep
(2026-12-06: weight EMA, fewer latents/layers, learning rate, schedule length,
refit on all train trials) found no gain in val R² but a cheaper equal model:
32 latents, 2 layers, 1,000 steps scores 0.704 ± 0.006 with half the
parameters and ~11× less training time. It also found the main source of seed
variance: a loss plateau whose escape time depends on the seed. What is left:

- **Early-phase optimisation: done (2026-12-07).** The plateau came from the
  behaviour head: one shared readout for vx and vy, so the two predictions
  were tied until attention broke the symmetry. `per_dim_readout` halves the
  plateau on every seed and stops the all-train refit losing a seed, but val
  R² is unchanged (0.702 ± 0.007). The gap is generalisation, not
  optimisation. Since 2026-12-14 this model (e20) is the selected recipe,
  `make train-xs`: best holdout R², level on val, half the parameters.

- **Seed ensembles: done (2026-12-14, [results](benchmarks/training/ensemble_causal.md)).**
  Averaging 3 seeds lifts every model and Cortex most (4.83 M XS 0.705 → 0.749;
  GRU 0.725 → 0.741). A paired bootstrap over the 574 val trials shows that no
  difference between the neural models, ensembled or not, is resolvable: the
  single-model Cortex − GRU gap (−0.022) has a 95% interval of −0.051 to +0.007.
  Differences under ~0.03 R² are val-set noise on MC_Maze.
- **A test set that can resolve the gap: done for sliding windows (2026-12-19,
  [report](benchmarks/training/sliding_window.md)).** One target per trial
  cannot decide the phase-1 goal ("beat all three baselines"). Scoring every
  50 ms of the same 574 val trials (33,650 targets) can: the paired 95%
  intervals over val trials are about ±0.005 wide. On that protocol, with its
  recipe chosen on the holdout (2026-12-21), Cortex (0.886) beats the Wiener
  filter by 0.31 and the Transformer by 0.008 [0.004, 0.012], and trails the
  GRU by 0.013 [0.009, 0.017], with every interval excluding 0. The per-bin
  protocol below is the trial-aligned version of the same idea.
- **Generalisation from ~1.7k trials.** Untested: time-ordered latents, the
  inductive bias the GRU has and a set of latents lacks; narrower token
  embeddings (256 wide for 137 neurons and 12 time bins). Any gain must be
  judged against the noise level above.

- **Per-bin targets (the NLB protocol).** Decode velocity at every bin of the
  trial rather than one point at onset. The one cheap version of this tested
  (±50 ms target jitter) hurt, because the extra targets are at other movement phases;
  a per-time-step readout (one behavior query per output bin) is the real version.
- **Hyperparameters for 50 ms tokens.** Swept on CPU (2026-12-14, 3 seeds each,
  [log](benchmarks/training/experiments/README.md)): learning rate 1e-4 / 1e-3,
  4,000 steps, 32 / 64 latents, 3 layers. None beat the default by more than seed
  noise on the holdout (best: lr 1e-4, 0.699 ± 0.049 vs 0.692) and every one has a
  lower val score (0.662–0.682 vs 0.695 on the same machine). This tuned the 4.83 M
  preset; e20 above came from the separate 2026-12-06 sweep.
- **Multi-session data.** Tier A (five NLB sessions, CPU) is done and gave no
  gain: pretrained arms tie or trail training from scratch, also at 10% and 25%
  of the labels ([log](benchmarks/training/experiments/README.md)). Tiers B and C
  of [the design](docs/multi_session_pretraining.md) need a GPU and a larger
  download; not worth a GPU yet: an unseen session fine-tuned from the Tier A trunk
  is worse than training from scratch (0.654 vs 0.695; 0.320 vs 0.471 at 10%
  of labels), with masked-spike, supervised and early-stopped neuron fitting alike.

## 3. Masked-spike self-supervision

Implemented: real `MaskedSpikeHead` (queries = neuron + time embeddings, query
residual), `mask_spikes`, and `--pretrain-steps` / `--spike-loss-weight` in
`scripts/train_benchmark.py`, on unlabelled windows that exclude every val/test
trial. It trains (loss 1.00 → ~0.85) but gives no decoding gain on one session
(item 2), and across five NLB sessions it does not either (item 2).

## 4. Serving latency at batch 1–8

At serving shapes, launch overhead rather than FLOPs is the cost, which is why every
Triton kernel loses to vendor libraries there. Try `torch.compile(mode="reduce-overhead")` /
CUDA graphs with bucketed event counts before writing more kernels. A pipelined
scheduler (form batch N+1 while batch N runs) would give the CUDA streams something to overlap.

## 5. Streaming latency outside the model

**Streaming cache: removed (2026-11-30, [profile](benchmarks/profiling/stream_cache.md)).**
On real MC_Maze streams through the Cortex-XS checkpoint, the tokenizer is 0.7% of the batch-1
forward and cross-attention K/V projection is 2.6%. Tokens use window-relative time bins, so a
spike's K/V changes when the window slides. Only 21.5% of tokens repeat from the previous window.
An exact precomputed K/V table (25.7 MB, every lookup a hit) saves 0.25–0.35 ms of 10 ms, about 1%
of the 30 ms `/stream` round trip. The cache, its tests, its two gauges and their dashboard panels
are gone.

The same run showed where `/stream` time actually goes. Both follow-ups are closed
(2026-12-05, [serving results](benchmarks/serving/results.md#batch-timeout-5-ms-vs-0)):

- **Batch timeout: default now 0.** `batch_timeout_ms=0` used to disable batching entirely
  (a bug: queued requests were left behind). With that fixed, 0 beats the old 5 ms everywhere
  it was measured on CPU: the `/stream` round trip falls from about 19 ms to 14 ms, and Cortex-XS
  throughput at c=8 rises from 147–157 to 173–185 req/s.
- **In-server worker time** is CPU intra-op threads waking up between paced frames (12 ms paced
  against 7 ms back-to-back, in or out of the server). It is not a scheduler or event-loop problem,
  and no thread setting fixed it.

## 6. True INT8 matmul

W8A8 accuracy is now measurable through fake-quantization
([results](benchmarks/quantization/results.md)). An INT8 GEMM (Triton or
`torch._int_mm`) would turn that into actual speed and memory wins.

## 7. GPU CI

GitHub Actions runs lint, mypy --strict, and the CPU suite, including the serving
integration tests and a two-process sharded-checkpoint test. The Triton correctness
tests still have no continuous coverage; they need a self-hosted CUDA runner.
