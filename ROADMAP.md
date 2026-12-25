# Roadmap

This file is the one tracker for cortex-engine: what is open, what is in flight,
and what waits on a GPU. Numbers live in [`BENCHMARKS.md`](BENCHMARKS.md); this
file says what to do next. Every session that opens, merges or closes a PR updates
the "In flight" list below in the same PR.

## Status at a glance

**Next:** the A10 session (step 7).
Steps 1, 1b and 2 are done, including the dense-training follow-up
([report](benchmarks/training/dense_training.md)). A 5 ms train stride at the
same compute is now the sliding recipe. Cortex reaches 0.897 per-bin (0.892
sliding) and still trails the GRU 0.903 (−0.006, 95% CI −0.010 to −0.002). It is
level with the tuned Transformer 0.900 (−0.003, 95% CI −0.006 to +0.001).

**Order of the remaining work.** CPU work comes first. Anything that needs an
NVIDIA GPU goes on the item 1 list and waits for the single A10 session at the end.

1. ~~Training on the FSDP loop~~: done. Trial-aligned training moved (#31);
   sliding windows re-run with a leak-free trial split (#34).
1b. ~~Close the sliding-window gap with the GRU~~: done, partly closed. The gap
   went from −0.038 to −0.013 and is still resolvable; Cortex trails the GRU
   (#35).
2. ~~Per-time-bin targets (item 2)~~: done, resolved
   ([report](benchmarks/training/per_bin.md)). At every 5 ms bin around onset,
   Cortex trails the GRU (−0.012 [−0.016, −0.008]) and beats the untuned
   Transformer; it trails the tuned one (step 6c, −0.008 [−0.012, −0.005]) until
   the follow-up below.
   A streaming GRU beat a 600 ms one on the seed-0 holdout (+0.009). The same
   weights on 600 ms windows kept the gain: longer history added only +0.0006
   (unresolved). The gain comes from the streaming training (a loss at every
   step, ~19× more targets).
   Follow-up, dense training matched for compute: done
   ([report](benchmarks/training/dense_training.md)). For the GRU no arm beat
   the committed BiGRU on the holdout; streaming at equal GRU cell evaluations
   gave +0.004 [−0.004, +0.014]. For Cortex, a 5 ms train stride at the same
   samples won on all three holdouts and is now `make train-sliding`. On val
   it scores +0.006 [+0.004, +0.008] over the old recipe and halves the GRU
   gap (per-bin −0.006 [−0.010, −0.002]). Doubling Cortex's history to 1,200 ms
   did not pass on the holdout (+0.002 [−0.002, +0.005],
   [log](benchmarks/training/experiments/README.md#longer-spike-history-for-cortex-2026-12-23-cpu)).
   The per-step Cortex readout (D1, no cheaper per target) was not started.
3. ~~Optional: multi-session Tiers B and C~~: not run (2026-12-22). Tier A gave no
   gain, Tiers B and C need a GPU for the pretraining and 7.5–20 GB of downloads.
   Revisit only if a GPU result makes multi-session the next lever.
4. ~~Docker on the Mac: `make docker-up-cpu` end to end and image sizes~~: done.
   Stack, k6 loadgen and dashboards verified on an Apple M4 Pro; CPU image 1.5 GB
   (316 MB compressed), CUDA 9.5 GB (3.29 GB) ([runbook](docs/runbook.md#image-sizes)).
5. ~~W&B run links, on the Mac~~: done. Three e20 seeds logged
   ([links](benchmarks/training/results.md#wb-runs)).
6. ~~README in Peter's voice as a computational neuroscience researcher~~: done
   (#42). Science first, then the engineering; the hero figure is the
   per-bin result with paired intervals. No website link.
6b. ~~Speed test at a live pace, one 10 ms target for any load~~: done (#46). The old test
   waited for each answer before asking again and hid 24 ms garbage-collection freezes.
   With those fixed, the shipped Cortex-XS serves 18 people at once inside 10 ms on a
   laptop CPU ([report](benchmarks/serving/results.md#latency-at-a-live-pace)).
6c. ~~Tune the Transformer baseline the way Cortex was tuned~~: done (#47). 18 settings
   chosen on the holdout took it from 0.884 to 0.900 per-bin, level with Cortex, so
   "beats the Transformer" is withdrawn
   ([log](benchmarks/training/experiments/README.md#tuning-the-transformer-2026-12-24-cpu)).
   Not run: the same schedule and sample budget for the GRU, whose lead may be understated.
7. The A10 session: the item 1 list, top to bottom, once.

**In flight (open PRs)**

- #46: the paced speed test, the two serving fixes it led to, the 10 ms target, and the
  serving steps of the item 1 list rebuilt around it.
- #47 (on top of #46): the tuned Transformer, and every claim it changes.

**Definition-of-done items still open** (from [`docs/PROJECT_PLAN.md`](docs/PROJECT_PLAN.md); every
other phase deliverable is done)

| Phase | Item | Where it is handled |
|---|---|---|
| 1 | Cortex-M trains to convergence | A10 session, item 1 |
| 1 | Best Cortex beats all three baselines. One target per trial: trails GRU 0.725 and Transformer 0.711, and the GRU gap (−0.022, 95% CI −0.051 to +0.007) is not resolvable. Sliding windows: resolvable; Cortex 0.886 beats the untuned Transformer 0.878 and Wiener 0.572 but trails the GRU 0.899 (−0.013, 95% CI −0.017 to −0.009). Per-bin: same ranking, Cortex 0.892 vs GRU 0.903 (−0.012, 95% CI −0.016 to −0.008). With a 5 ms train stride (the current recipe), still trails: sliding 0.892 vs 0.899 (−0.007, −0.012 to −0.003), per-bin 0.897 vs 0.903 (−0.006, −0.010 to −0.002). The tuned Transformer scores 0.895 sliding and 0.900 per-bin, level with Cortex (per-bin −0.003, −0.006 to +0.001) | item 2 |
| 2 | Kernel speedup at production shapes, compared with SDPA / cuBLAS | A10 session, item 1 |
| 3 | p99 under 10 ms at a live pace, and how many people fit on one GPU | A10 session, item 1 |
| 3 | 5× throughput over naive PyTorch (CPU: 1.16×) | A10 session, item 1; item 4 |
| 3 | GPU utilisation above 80% at peak | A10 session, item 1 |

The numbered items below are ordered by how much they change what the project
can claim. The 2026-11 re-measurement turned several headline claims into open
questions.

## 1. A10 re-run of the numbers that need a GPU

**Pending: one rented A10 session (~3 hours), done once at the end**, after every
CPU step in the order above, so it measures the final code and model. Not started:
there is no GPU yet. Nothing else in this file depends on it.

This is the only GPU to-do list. Work that needs an NVIDIA GPU (serving latency,
Triton kernels and their tests, Cortex-M training, anything CUDA-only) is never run
mid-task: it is added here, with its exact command, in the same PR as the work that
creates it, and CPU work carries on. Before the session, check that the list is
complete, ordered and runnable top to bottom.

Why a GPU: it shows how many people one machine can serve with every answer inside
the 10 ms target ([why 10 ms](docs/slo.md#why-10-ms)), whether the larger Cortex-S
meets it at all, and the Triton kernels only run on NVIDIA GPUs. One person on the
shipped Cortex-XS does not need one
([CPU result](benchmarks/serving/results.md#latency-at-a-live-pace)). The earlier A10
serving numbers are superseded (the harness skipped the scheduler), and the serving code
has changed since (batch timeout default 0, streaming cache removed). The kernel rows were
measured against SDPA / cuBLAS on an A10 in 2026-05, on older code, and only their
"27×" headline (against an eager reference) is superseded; the rerun refreshes them
and fills `sdpa_masked_ms`.

The session, top to bottom, on one box: a full VM (step 7 needs docker) with one A10
(not the A10G, a different card), git-lfs, Python 3.12, docker with
nvidia-container-toolkit, NVIDIA driver 580 or newer (CUDA 13), and push access to the repo.
The box bills by the hour, so the untimed work overlaps: the downloads and the
image build start together, and the correctness tests run while the image builds.
Steps 2–6 and 8 are timed and run alone, with nothing else on the GPU or the CPU.

```bash
# Check the box before downloading anything: an NVIDIA A10, driver 580 or newer, docker without sudo
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
docker info > /dev/null && echo "docker ok"     # if denied: sudo usermod -aG docker $USER, then log in again
sudo apt-get update && sudo apt-get install -y git-lfs python3.12-venv

# Setup
git lfs install                        # before the clone, so the new Cortex-M weights are stored in LFS
git clone https://github.com/peterajhgraham/cortex-engine.git && cd cortex-engine
make checkpoints > /tmp/checkpoints.log 2>&1 & LFS=$!   # trained weights from git-lfs; the load tests serve Cortex-S
docker build -f ops/docker/Dockerfile -t cortex-engine:cuda . > /tmp/docker_build.log 2>&1 & IMAGE=$!   # for step 7
python3.12 -m venv .venv && . .venv/bin/activate     # constraints.txt pins wheels for Python 3.12
pip install -c constraints.txt -e ".[dev,train]"     # the committed runs' versions; torch is the CUDA build here
make data                              # MC_Maze, ~690 MB; Cortex-M training needs it
wait $LFS && echo "checkpoints ok" || tail /tmp/checkpoints.log     # before any other git command: both write the index
git config user.name "Peter Alexander 捷虎 Graham" && git config user.email peterajhgraham@gmail.com
git switch -c a10-session
mkdir -p benchmarks/serving/a10
nvidia-smi -L | tee benchmarks/serving/a10/gpu.txt     # the GPU name for every result
nvidia-smi --query-gpu=driver_version --format=csv,noheader | tee -a benchmarks/serving/a10/gpu.txt
# Fails if the driver is too old for torch's CUDA build (torch 2.16.0 from PyPI: CUDA 13).
python -c "import torch, triton; assert torch.cuda.is_available(); print('torch', torch.__version__, 'cuda', torch.version.cuda, 'triton', triton.__version__)" \
    | tee -a benchmarks/serving/a10/gpu.txt
# The model behind the README's accuracy numbers, and the larger Cortex-S. Both use
# 50 ms tokens, so requests take the production re-binning path.
XS=benchmarks/training/sliding/cortex_xs_l32l2_tok50_stride5_sliding_seed0_final.pt
CKPT=benchmarks/training/cortex_s_tok50_seed0_final.pt

# 1. Correctness on CUDA, before any sweep. Triton tests, including the model-level
#    use_kernels path and the bucketed autotune key (no CI runner covers them; item 7):
make test-gpu 2>&1 | tee benchmarks/kernels/test_gpu_a10.log
# Masked-spike pretraining, aux loss and event dropout on CUDA (fixed and checked on MPS only):
python scripts/train_benchmark.py --model xs --num-latents 32 --num-layers 2 --per-dim-readout \
    --max-steps 20 --warmup-steps 5 --eval-every 10 --pretrain-steps 20 --spike-loss-weight 0.1 \
    --event-dropout 0.1 --device cuda --token-bin-ms 50 --tag a10_masked --out-dir /tmp/a10_masked
# use_kernels: training takes the differentiable PyTorch path (embeddings get gradients),
# inference takes the fused kernel with the same output:
python -c "import torch; from cortex.models import CortexModel; from cortex.models.config import CORTEX_XS; m = CortexModel(CORTEX_XS.model_copy(update={'use_kernels': True})).cuda().train(); n, t, v = (torch.randint(1, 8, (256,), device='cuda') for _ in range(3)); b = torch.arange(256, device='cuda') // 64; m(n, t, v, b)['behavior'].sum().backward(); assert m.tokenizer.neuron_emb.weight.grad.abs().sum() > 0; m.eval(); x = torch.no_grad()(lambda: m(n, t, v, b)['behavior'])(); m.tokenizer.use_kernels = False; y = torch.no_grad()(lambda: m(n, t, v, b)['behavior'])(); torch.testing.assert_close(x, y, rtol=1e-5, atol=1e-5); print('ok')"

# Everything timed starts here: the image build must be over first.
wait $IMAGE && echo "image ok" || tail /tmp/docker_build.log

# 2. Kernel sweeps against SDPA / cuBLAS (fills the sdpa_masked_ms column)
make bench-kernels
# Autotune runs once per power-of-two event-count bucket: new counts must not re-tune
# (max per-call time well under 1 ms, not tens of ms).
python -c "import time,torch; from cortex.kernels.tokenizer import fused_tokenizer as f; d='cuda'; t=[torch.randn(n,512,device=d) for n in (512,1024,16)]; [f(*t,*(torch.randint(0,16,(e,),device=d) for _ in range(3))) for e in (600,1200,2400,4800,9600,19200)]; torch.cuda.synchronize(); ts=[]; [ (torch.cuda.synchronize(), s:=time.perf_counter(), f(*t,*(torch.randint(0,16,(e,),device=d) for _ in range(3))), torch.cuda.synchronize(), ts.append((time.perf_counter()-s)*1e3)) for e in range(513,19000,97)]; print(f'max {max(ts):.3f} ms over {len(ts)} new E values')" \
    | tee benchmarks/kernels/autotune_buckets_a10.txt

# 3. The 10 ms goal at a live pace: one person, then the most people that fit. 100,000
#    answers per load point over three fresh servers. The report names every load at or
#    below the capacity that missed the target on some server.
export CORTEX_DEVICE=cuda
python scripts/latency_test.py --checkpoint $XS --streams 1 --find-capacity \
    --output benchmarks/serving/a10/latency_xs.md
python scripts/latency_test.py --model s --checkpoint $CKPT --streams 1 --find-capacity \
    --output benchmarks/serving/a10/latency_s.md

# 4. The same for Cortex-S under each serving option, shorter: batch timeout 5 ms (the
#    default 0 was chosen on CPU), the fused Triton tokenizer, and torch.compile with CUDA
#    graphs (item 4). Compare the capacities with latency_s.
CORTEX_BATCH_TIMEOUT_MS=5 python scripts/latency_test.py --model s --checkpoint $CKPT --streams 1 \
    --find-capacity --answers 30000 --output benchmarks/serving/a10/latency_s_bt5.md
CORTEX_USE_KERNELS=1 python scripts/latency_test.py --model s --checkpoint $CKPT --streams 1 \
    --find-capacity --answers 30000 --output benchmarks/serving/a10/latency_s_kernels.md
CORTEX_COMPILE=1 python scripts/latency_test.py --model s --checkpoint $CKPT --streams 1 \
    --find-capacity --answers 30000 --output benchmarks/serving/a10/latency_s_compiled.md

# 5. Maximum throughput against the naive batch-1 baseline (the 5x target), with GPU
#    utilisation traced, with timestamps, over a scheduler-only run: --compare spends half
#    its time in the naive baseline. The naive run also replaces the old ~3.9 ms figure.
python scripts/load_test.py --compare --model s --checkpoint $CKPT --concurrency 32 --requests 2000 \
    --output benchmarks/serving/a10/cortex_s_c32.md
nvidia-smi dmon -s u -o DT > benchmarks/serving/a10/gpu_util_c32.txt & DMON=$!
python scripts/load_test.py --model s --checkpoint $CKPT --concurrency 32 --requests 4000 \
    --output benchmarks/serving/a10/cortex_s_c32_util.md
kill $DMON
# The first request after /ready is warm (warmup runs real forward passes), and the GPU
# gauges are exported (utilisation sampled off the request path; total memory for the
# HighGPUMemory alert).
CORTEX_DEVICE=cuda CORTEX_MODEL=s CORTEX_CHECKPOINT=$CKPT uvicorn cortex.serve.app:app --port 8080 & SERVER=$!
until curl -sf localhost:8080/ready >/dev/null; do sleep 1; done
{ python scripts/load_test.py --url http://localhost:8080 --requests 1 --warmup-requests 0 --concurrency 1
  curl -s localhost:8080/metrics/ | grep -E '^cortex_gpu_(utilization_percent|memory_total_bytes|memory_used_bytes)'
} 2>&1 | tee benchmarks/serving/a10/cold_start.txt
kill $SERVER; wait $SERVER     # frees the port before the next server starts

# 5b. Server with CORTEX_COMPILE: startup time (compile warmup of every bucket) and no eager
#     fallback (cortex_forward_passes_total must show no path="eager" beyond warmup)
CORTEX_DEVICE=cuda CORTEX_MODEL=s CORTEX_CHECKPOINT=$CKPT CORTEX_COMPILE=1 \
    uvicorn cortex.serve.app:app --port 8080 > benchmarks/serving/a10/compile_server.log 2>&1 & SERVER=$!
until curl -sf localhost:8080/ready >/dev/null; do sleep 1; done
{ nvidia-smi -L
  grep worker_compile_warmup_complete benchmarks/serving/a10/compile_server.log
  python scripts/load_test.py --url http://localhost:8080 --requests 200 --concurrency 1
  curl -s localhost:8080/metrics/ | grep -E '^cortex_forward_passes_total'
} 2>&1 | tee benchmarks/serving/a10/compile_server.txt
kill $SERVER; wait $SERVER

# 6. First CUDA section profile, written beside (not over) the MPS baseline_report.md
python scripts/profile_inference.py --device cuda --out-dir benchmarks/profiling/cuda

# 7. CUDA serving image, built during setup: sees the GPU, passes /ready, and its size
#    goes into gpu.txt
docker run -d --name ce --gpus all -p 8080:8080 cortex-engine:cuda \
    && until curl -sf localhost:8080/ready; do sleep 2; done \
    && docker exec ce python -c "import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name())" \
    && docker images cortex-engine:cuda --format '{{.Size}}' | tee -a benchmarks/serving/a10/gpu.txt
docker rm -f ce

# 8. Real INT8 GEMM (item 6): torch._int_mm vs fp32 / bf16 / dequant / fake-quant at serving
#    shapes (Cortex-S and the shipped Cortex-XS, batch 1-32, 256 events); records the GPU name.
mkdir -p benchmarks/quantization/a10
python scripts/bench_int8_gemm.py --device cuda \
    --models $CKPT benchmarks/training/cortex_xs_l32l2_tok50_seed0_final.pt --whole-model $CKPT \
    --out benchmarks/quantization/a10/int8_gemm.md

# 9. Cortex-M, never trained (Phase 1: all three sizes train to convergence).
#    DEVICE=cuda trains in bf16 autocast (fp32 weights and optimizer; BF16= for fp32).
#    First a 20-step bf16 smoke run, and a check that its JSON says so:
python scripts/train_benchmark.py --model xs --num-latents 32 --num-layers 2 --per-dim-readout \
    --max-steps 20 --warmup-steps 5 --eval-every 10 --device cuda --bf16 --token-bin-ms 50 \
    --tag a10_bf16 --out-dir /tmp/a10_bf16
python -c "import json; p = json.load(open('/tmp/a10_bf16/cortex_xs_a10_bf16_train.json'))['precision']; assert p == 'bf16-autocast', p; print(p)"
make train-m DEVICE=cuda

# Ship the results (benchmark JSON and the new checkpoint are not git-ignored)
git add benchmarks/ && git status --short
git lfs status | grep cortex_m_        # must say (LFS: ...), not (Git: ...)
git commit -m "[a10] GPU session results" && git push -u origin a10-session
```

Back on the Mac, after merging the session branch: `make eval` scores Cortex-M with
the other checkpoints on CPU. Running `make eval` on the A10 would overwrite the CPU
reference report, and every accuracy number so far comes from CPU.

Optional, only if every accuracy number should come from one machine: rerun the
decoding baselines and Cortex on the A10 with
`python scripts/eval_trial_aligned.py --neural-baselines --checkpoint <ckpt> ... --out benchmarks/training/a10/trial_aligned_causal.md`
(under `a10/` so the CPU reports stay the reference).

Rules: never estimate a GPU number; record the GPU name in every result; move each
BENCHMARKS.md row from "pending" to "measured" with a link to its report.

## 2. Close the gap to the baselines

**Partly done.** Numbers and their history are in the
[experiment log](benchmarks/training/experiments/README.md); the summary is in
[`BENCHMARKS.md`](BENCHMARKS.md). In short: holdout selection plus 50 ms token
bins lifted Cortex-XS above the Wiener filter on every seed, but the baselines
gain from the same bins and the GRU still leads. The selected recipe since
2026-12-14 is e20 (`make train-xs`: 32 latents, 2 layers, per-dimension readout,
1,000 steps), chosen for the best holdout R²; it is level with the full XS
preset on val with half the parameters. Tested and rejected: target-offset
jitter, dropout / event dropout / weight decay, masked-spike pretraining and an
auxiliary masked-spike loss, weight EMA, learning-rate and schedule changes, a
50 ms hyperparameter sweep of the XS preset, refitting on all train trials, a
larger Cortex-S, and 1,200 ms of spike history instead of 600. Done or decided
within this item:

- **Early-phase optimisation: done (2026-12-07).** The loss plateau that drove
  most of the seed variance came from the behaviour head's shared readout for vx
  and vy. `per_dim_readout` halves the plateau on every seed but leaves val R²
  unchanged, so the gap is generalisation, not optimisation.
- **Seed ensembles: done (2026-12-14, [results](benchmarks/training/ensemble_causal.md)).**
  Averaging 3 seeds lifts every model and Cortex most. A paired bootstrap over
  the 574 val trials shows that no difference between the neural models,
  ensembled or not, is resolvable with one target per trial.
- **A test set that can resolve the gap: done for sliding windows (2026-12-19,
  [report](benchmarks/training/sliding_window.md)).** Scoring every 50 ms of the
  same val trials gives intervals narrow enough to rank models. With its recipe
  chosen on the holdout (2026-12-21), Cortex beats the Wiener filter and the
  untuned Transformer and trails the GRU, every interval excluding 0. The per-bin
  protocol below is the trial-aligned version of the same idea.
- **Hyperparameters for 50 ms tokens: done (2026-12-14, [log](benchmarks/training/experiments/README.md#50-ms-hyperparameter-sweep-2026-12-14-cpu)).**
  No setting beat the default by more than seed noise on the holdout, and every
  one scored lower on val. This tuned the 4.83 M preset; e20 came from the
  separate 2026-12-06 sweep.
- **Multi-session data, Tier A: done, no gain ([log](benchmarks/training/experiments/README.md#multi-session-pretraining-tier-a-2026-12)).**
  Pretrained arms tie or trail training from scratch, also with 10% and 25% of
  the labels, and an unseen session fine-tuned from the Tier A trunk is worse
  than training from scratch. Tiers B and C of
  [the design](docs/multi_session_pretraining.md) need a GPU and a larger
  download; not worth a GPU yet.

Open:

- **Per-bin targets (the NLB protocol): evaluated (2026-12-22,
  [report](benchmarks/training/per_bin.md)).** The sliding-trained models were
  scored at every 5 ms bin of [onset − 250, onset + 450) ms with causal inputs
  and lag 0, so the numbers are not NLB leaderboard numbers. Cortex trails the
  GRU (−0.012 [−0.016, −0.008]) and beats the untuned Transformer. At onset alone, the
  trial-aligned models stay far ahead of the sliding-trained ones. A history
  probe found no resolvable gain from more than 600 ms of history. It did find
  a gain from streaming training with a loss at every step
  ([log](benchmarks/training/experiments/README.md#per-bin-targets-2026-12-22-cpu)).
  Matched for compute, that gain is not resolvable for the GRU, and a 5 ms
  train stride at the same samples helps Cortex
  ([dense training](benchmarks/training/dense_training.md)).
- **Generalisation from ~1.7k trials.** Untested: time-ordered latents, the
  inductive bias the GRU has and a set of latents lacks; narrower token
  embeddings (256 wide for 137 neurons and 12 time bins). Any gain must be
  judged with paired intervals, not single seeds.

## 4. Serving latency at batch 1–8

At serving shapes, launch overhead rather than FLOPs is the cost, which is why every
Triton kernel loses to vendor libraries there. Try `torch.compile(mode="reduce-overhead")` /
CUDA graphs with bucketed event counts before writing more kernels. Code: opt-in
`CORTEX_COMPILE` / `load_test.py --compile` (#43); measured in the A10 session,
steps 4 and 5b. A pipelined scheduler (form batch N+1 while batch N runs) would give the
CUDA streams something to overlap.

## 6. True INT8 matmul

W8A8 accuracy is now measurable through fake-quantization
([results](benchmarks/quantization/results.md)). An INT8 GEMM (Triton or
`torch._int_mm`) would turn that into actual speed and memory wins. Code: opt-in
`convert_model(..., int8_gemm=True)`, `eval_quantization.py --int8-gemm` and
`scripts/bench_int8_gemm.py` (#43). Val R² on CPU matches fake-quant (Cortex-XS
0.7072, Cortex-S 0.6317); speed and memory are measured in the A10 session, step 8.

## 7. GPU CI

GitHub Actions runs lint, mypy --strict, and the CPU suite, including the serving
integration tests and a two-process sharded-checkpoint test. The Triton correctness
tests still have no continuous coverage; they need a self-hosted CUDA runner.

## Closed

Kept here, under their original numbers, so references to them still resolve.

### 3. Masked-spike self-supervision

Implemented (`MaskedSpikeHead` with a query residual, `mask_spikes`,
`--pretrain-steps` / `--spike-loss-weight` in `scripts/train_benchmark.py`, on
unlabelled windows that exclude every val/test trial). It trains but gives no
decoding gain on one session or across five NLB sessions (item 2).

### 5. Streaming latency outside the model

Closed 2026-12-05. The streaming embedding cache was removed: tokens use
window-relative time bins, so a spike's K/V changes when the window slides, and
even an exact K/V table saves too little to matter
([profile](benchmarks/profiling/stream_cache.md)). The default batch timeout is now
0 after a batching bug was fixed, and the remaining in-server worker time is a CPU
thread wake-up artefact ([serving results](benchmarks/serving/results.md#batch-timeout-5-ms-vs-0)).
