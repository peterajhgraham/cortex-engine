# Building Cortex-Engine: a Real-Time Inference Stack for Neural Decoders

> An engineering postmortem: a spike decoder that began as a Perceiver, Triton kernels, INT8,
> a continuous-batching server and its observability stack, and what changed when
> I re-measured every headline number against real data and fair baselines.

---

## TL;DR

I built a training and serving stack for neural decoders on real
macaque motor cortex recordings from the Neural Latents Benchmark (MC_Maze). It has:

- a 2.9 M-parameter decoder that sums spikes per time bin and reads the bins with GRU blocks,
  and the Perceiver-style models it replaced (2.4 M to 83.5 M parameters),
- an FSDP2 training loop with sharded checkpoints,
- three Triton kernels with correctness tests,
- per-channel INT8 quantization,
- a deadline-ordered continuous-batching server with REST and WebSocket endpoints,
- Prometheus, Grafana and OpenTelemetry instrumentation.

The first version of this post reported Cortex-S beating a Wiener filter (0.60 vs
0.48 R²), a 27× attention kernel, and a 28 ms p99 on an A10. A line-by-line
review and re-measurement found that each of those numbers measured the wrong thing:

- **The baseline was under-fit.** With an intercept and a cross-validated ridge
  penalty, the Wiener filter scores 0.58 on the same features, and **0.70** with
  spike-timing features. A tuned linear decoder beats Cortex-S on the protocol it was trained on.
- **That protocol looked into the future.** The input window ran 500 ms past the
  predicted moment. Under a causal window, a 0.5 M-parameter GRU reaches **0.70**.
  Retrained causally, Cortex-S scored **0.623** and Cortex-XS 0.617: below every
  baseline, the linear one included. Coarser 50 ms time tokens later lifted
  Cortex-XS to **0.705 ± 0.019**, above the linear decoder, but the GRU given the same
  bins still leads (0.725).
- **Every sliding-window model scored R² ≈ 0 because of a data bug.** Hand velocity has
  2,294 gaps, and the loader drifted it up to 128 s out of step with the spikes.
- **The 27× kernel was measured against an eager reference.** Against SDPA, which is what
  the first version of the model runs, it is slower at every serving shape.
- **The serving benchmark never exercised the scheduler.** It ran batch-1 requests one
  after another. What survives is a rough figure: about 3.9 ms per serial batch-1 request
  on the A10, warm-up and host overhead included.

INT8 held up: within 0.1% R² of bf16 on every checkpoint tested (five reports). The review also found and fixed
real bugs: a WebSocket endpoint that had never worked, an input that could
device-assert the GPU, a checkpoint typo that silently served random weights, and a
distributed checkpoint save that would have deadlocked. A refactor in 2026-11 cut the
package from 6,262 to 4,590 lines and reproduced every result bit for bit.

Cortex trailed a 0.5 M-parameter GRU until I gave it what the GRU has. [Section 4](#how-cortex-caught-up-with-the-gru)
has that result: 0.918 against 0.903 at every 5 ms bin, with no attention left in the model. A plain
GRU of the same size then scored 0.918 too, so the lead did not depend on my design. Better training has
since taken both of them to 0.929.

The lesson I'd put first: **give the baseline the same tuning effort as the model,
and make every benchmark prove it measures the path it claims to.**

---

## 1. Why this project

A closed-loop brain-computer interface has a hard latency budget. Research systems
target tens of milliseconds from neural signal to decoded output; miss the
deadline and the cursor lags behind the user's intent. This is one of the few ML
applications where the latency SLO is set by physiology, not product convenience.

Most neural decoding code is research code: notebooks and NumPy pipelines that
are fine offline but can't serve concurrent streaming sessions. The systems
problems are real. Spike data is a variable-length event stream; the number of
events in a window depends on what the animal is doing. That rules out
fixed-shape batching and makes the latency of one request depend on its
neighbours in a batch.

The other motivation was to adapt the LLM-serving toolkit (continuous batching,
paged caches, custom attention kernels, calibrated quantization) to a domain where
I understand both the neuroscience and the systems constraints, and to find out
which of those ideas actually pay off here.

---

## 2. Architecture

**Model.** This is the first version of Cortex, the one most of this post is about. Its replacement
is in [section 4](#how-cortex-caught-up-with-the-gru), and the serving stack runs both.
Each spike event is a triplet (neuron_id, time_bin, value). The
tokenizer sums three learned embeddings, one per field, the factorisation POYO
uses. A cross-attention layer compresses the variable-length token sequence into
a fixed latent array (256 latents for Cortex-S), and a stack of self-attention
blocks processes the latents. A behavior head uses one learned query per output
dimension to read hand velocity (x, y) out of the latents.

The fixed latent bottleneck is what makes the design session-agnostic: recordings
with different neuron counts map into the same latent space. There are three sizes:
Cortex-XS (4.8 M), Cortex-S (24.8 M) and Cortex-M (83.5 M).

**Serving.** One request is one decode window:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/flow_request_dark.svg">
  <img alt="Flowchart of a request. The client calls REST /decode or WebSocket /stream. Validation checks the schema and embedding bounds. The scheduler takes the earliest deadline first, in batches of up to 32. The inference worker runs one thread and one GPU stream, and splits the result per request. The hand velocity goes back to the client. Errors also go back: 422 invalid, 429 queue full, 503 not running, 504 timed out, 500 batch failed. A failed batch does not stop the next one." src="figures/flow_request_light.svg" width="100%">
</picture>

The scheduler is torch-free and owns batching, deadlines and failure isolation. The
worker owns the model and runs every forward pass on a single thread, so the event
loop stays responsive and at most one batch is on the GPU at a time.

Batches form from whatever queued while the previous batch ran; the scheduler does
not wait for more by default. It used to wait 5 ms, which a single live stream paid on
every frame for company that never came. Dropping the wait cut that stream's round trip
from about 19 ms to 14 ms on CPU and did not cost throughput at concurrency 8
([measurements](../benchmarks/serving/results.md#batch-timeout-5-ms-vs-0)).

---

## 3. Data and evaluation: where most of the real problems were

The MC_Maze recording is about 115 minutes of a monkey reaching through a maze:
182 sorted units, 137 of them "held-in" for decoding, and 2,295 reach trials
(1,721 train and 574 val in the NWB `split` column). Spikes are binned at 5 ms.

### The R² ≈ 0 mystery was a data bug

The first training runs used sliding windows over the whole recording, with
velocity at the end of each window as the target. Every model scored R² ≈ 0:
Cortex-S, a Wiener filter, a GRU and a Transformer. I explained it as rest periods
dominating the windows. That explanation was wrong, because R² is normalised by the
target's variance: periods of easy-to-predict zero velocity can't push a decoder
that works to zero.

The cause was in the loader. `hand_vel` is recorded only during trials, so its
timestamps have 2,294 gaps (145 s in total). Spikes were binned by absolute time,
but velocity was binned by reshaping samples in array order. After every gap, the
velocity trace slid further out of step with the spikes, by more than two minutes
near the end of the recording
([training results](../benchmarks/training/results.md), §3).
Every model was regressing onto velocity from a different minute of the session.

Velocity is now binned by timestamp onto the spike grid, gap bins are NaN, and
windows whose target falls in a gap are dropped. A regression test builds a signal
with a gap and checks that the old reshape would have been off by about 1 s.

The re-run found a second problem. The split shuffled overlapping windows into
train and val at random, so nearly every val window shared 550 ms of spikes with a
training window. Windows are now split by the NWB trial their target falls in, and
training windows never contain a 5 ms bin of a val or holdout trial. (Trial edges are
rounded to those bins, which let 0.009% of the training spikes through; closing that
[changes nothing](../benchmarks/training/experiments/README.md#closing-the-trial-edges).) On that
protocol ([report](../benchmarks/training/sliding_window.md)) every model decodes:
GRU **0.899**, Cortex-XS 0.886, Transformer 0.878, Wiener 0.572. The 574 val
trials now give 33,650 targets, so the paired intervals are narrow and the
ranking is resolvable. Cortex first scored 0.861; a lower learning rate and a
larger batch, chosen on the holdout, brought it to 0.886, and a denser training
stride to 0.892. It trailed the GRU by 0.007 (95% CI 0.003 to 0.012), and a search of 17
settings for the GRU found no gain that could be told from noise
([log](../benchmarks/training/experiments/README.md#tuning-the-gru-2026-12-25-cpu)).

For a while it also beat the Transformer, by 0.014. That lead came from tuning:
Cortex had been given about 17 settings and the Transformer one. With 18 settings of
its own, chosen on the same holdout, the Transformer reached 0.895 and the two could no
longer be ranked (Cortex − Transformer −0.003, 95% CI −0.007 to +0.000,
[log](../benchmarks/training/experiments/README.md#tuning-the-transformer-2026-12-24-cpu)).

### Trial alignment, and a window that saw the future

The next version extracted one window per trial around movement onset, which is
closer to how NLB evaluates. The window ran from −100 to +500 ms around onset,
and the target was velocity at onset. That means the decoder saw 500 ms of
neural activity *after* the moment it was predicting, which a closed-loop decoder never can.

The default is now causal: a 600 ms window that ends at the target time. The
acausal protocol is still available (`--legacy-acausal`), so the original Cortex-S
checkpoint can be compared fairly on the setup it was trained on.

---

## 4. Baselines: tune them like you mean it

The original comparison was "Cortex-S 0.60 vs Wiener 0.48". Re-running the Wiener
filter on the same protocol and features isolated two handicaps: no intercept, and a
ridge penalty (alpha = 1) that is heavy for firing rates per 5 ms bin, which are
small numbers. Choosing alpha by cross-validation on the training split recovers
most of the gap (0.48 → 0.58), and history bins, which give the linear model the
same timing information Cortex-S sees, take it to 0.70
([ablation](../benchmarks/training/results.md#1-the-wiener-baseline-was-under-fit-048--058--070)).

I also trained the GRU and vanilla Transformer baselines under both protocols:
3 seeds each, fixed hyperparameters, no early stopping, and the validation set touched once per seed.

| Model | Causal | Legacy (acausal) |
|---|---|---|
| Wiener, mean rates | 0.649 | 0.576 |
| Wiener, 12 × 50 ms history | 0.671 | **0.697** |
| GRU, 2-layer bidirectional (0.5 M) | **0.704 ± 0.006** | 0.542 ± 0.017 |
| Transformer, 4 × 256 (3.2 M) | 0.700 ± 0.022 | 0.646 ± 0.030 |
| Cortex-XS (4.8 M), 5 ms tokens | 0.617 | — |
| Cortex-S (24.8 M), 5 ms tokens | 0.623 | 0.597 |

Three things stand out:

- **Causal is easier for every model than the acausal window.** For a target at
  movement onset, preparatory activity before onset is more informative than the
  movement that follows.
- **On the causal protocol, small neural models beat the linear decoder by about
  0.03, and both Cortex sizes trail all of them** (0.623 and 0.617).
- **Seed variance is large.** The Transformer spans 0.67–0.72 on the causal
  protocol, so gaps under about 0.03 are not rankings.

The training curves show why. Cortex-S's single-batch training loss falls from 0.60
to 0.016 over 2,000 steps, while its validation MSE stops improving at step 1,000
(0.37) and ends at 0.38. With 1,721 trials and one target each, 24.8 M parameters
memorise the training set. Cortex-XS, 5× smaller, overfits less but ends at
the same place (0.617). Each Cortex run is a single seed, and the baselines' seed
spread is ±0.02, but the gap to the GRU (0.08) is well outside that.

So capacity isn't the fix. I then spent a CPU-only day on the levers that
should help, with one rule: a run is chosen by R² on a 10% holdout of the
training trials, and the validation set is scored once, after the choice. Every
run, with its holdout and val scores and raw JSON, is in the
[experiment log](../benchmarks/training/experiments/README.md). In short: target
jitter and regularisation hurt, 50 ms token bins lifted Cortex-XS from 0.593 to
0.705 ± 0.019 over 3 seeds, and nothing after that (masked-spike pretraining, an
auxiliary loss, weight EMA, other learning rates, a larger model) beat it on val.

The levers I expected to work did not. Jitter adds targets, but at other phases
of the movement, where velocity is ~90× larger; even with per-offset z-scoring it
only dilutes the task. Regularisation hurt at both resolutions: with
holdout selection the model is not so much overfitting as under-informed.

What worked was the input. A 5 ms token says "one spike, here", and the model
has to learn rate estimation from 1,549 trials. Summing counts into 50 ms bins
barely shortens the sequence (288 → 229 events per window, because most neurons
fire sparsely), but it gives each of the 12 time embeddings 10× more examples
and makes the value a local rate. That is a smoothing prior, and it is the
same one the baselines exploit: given 50 ms bins, the GRU goes from 0.704 to 0.725
and the Transformer from 0.700 to 0.711. So the honest summary is that Cortex-XS
now beats the linear decoder on every seed and ties the 5 ms GRU, but most of
the gain is binning, and the GRU still leads by about one seed std.

A second round went after Cortex's seed variance, three times the GRU's. Weight
averaging and other learning rates were worse. A quarter of the latents and two
of five layers cost nothing. The training curves then showed every seed sitting
on a loss plateau (~0.5) for 700 steps, and per-module gradient norms found the
cause in the behaviour head: one shared readout for vx and vy, with query
gradients near zero, so the two predictions were tied until attention broke
the symmetry. A readout per dimension halves the plateau on every seed. It did
not move val R² (0.702 ± 0.007), which says the remaining gap is generalisation
from 1.7k trials rather than optimisation. That smaller model is now the
selected recipe: it has the best holdout R², half the parameters, a third of
the seed spread and trains in two minutes on a 4-core CPU.

Masked-spike pretraining first sat exactly at the label marginal's entropy. A
single-batch memorisation test (same batch, same mask, 100 steps) showed that
was a bug rather than a hard objective: the head's output was a convex mix of
latent values with no path from the query, so it could not depend on which
neuron was asked about. With the Perceiver IO query residual the loss falls, but
neither pretraining nor an auxiliary loss improves decoding on one 137-neuron
session. An XS run takes 12–19 minutes on a 4-core CPU (Cortex-S: 2 h 13 min);
none of it needed a GPU.

### How Cortex caught up with the GRU

I expected the cross-attention to be the problem. Softmax weights sum to 1 however many
spikes there are, so I thought the latents lost the spike counts. A linear probe said that was
mostly wrong: the latents still held the counts with R² 0.92, and an untrained
cross-attention held them just as well. I tested time-ordered inputs anyway, with 24 settings
registered in rounds and chosen on the holdout
([log](../benchmarks/training/experiments/README.md#a-rate-path-for-cortex-2026-12-26-cpu)).

Replacing the learned latents with one sum per 50 ms bin matched the old model, and did better at a
higher learning rate. What closed the gap was a GRU in place of attention in the blocks above it.
One, two and three such blocks scored 0.899, 0.904 and 0.907 on the seed-0 holdout. The best model
without recurrence stayed level with the tuned Transformer.

| Model, 3 seeds, val | Sliding | Every 5 ms bin | Cortex − model, every bin |
|---|---|---|---|
| **Cortex** (2.9 M), before the training below | **0.914** | **0.918** | — |
| GRU, plain, same size (2.9 M) | 0.913 | **0.918** | +0.001 [−0.002, +0.004] |
| GRU, small (0.5 M) | 0.899 | 0.903 | +0.015 [+0.011, +0.019] |
| Transformer, tuned (3.2 M) | 0.895 | 0.900 | +0.018 [+0.015, +0.022] |
| Cortex, first version (2.4 M) | 0.892 | 0.897 | +0.021 [+0.017, +0.025] |

The lead over the small GRU held on a second recording that no setting was chosen on (0.909 against
0.900 for that GRU with the same number of training samples, +0.009 [+0.002, +0.018]). It also held after a review
found that rounding trial edges had let 0.009% of the training spikes come from val trials, and I
retrained both without them (0.919 against 0.907, or 0.903 with the GRU's own recipe).

The winning model is a deeper GRU with residual blocks, so this is not a win for the Perceiver. It is
not a win for the new design either. I gave a plain three-layer GRU the same 2.9 M parameters and the
same number of training samples, tried 16 settings on the holdout, and it scored the same on both
recordings ([log](../benchmarks/training/experiments/README.md#a-gru-of-cortexs-size-2026-12-28)).
The 0.5 M GRU was the wrong opponent, and I only found that out by building the right one. What
Cortex keeps over a plain GRU is its input: any set of up to 512 neurons, as events.

Two more tests put the lead over the small GRU in proportion. With electrodes silenced at random and
nothing retrained, it holds to 20% silent, is gone at 30%, and at 50% Cortex is behind, 0.475 against 0.527
([report](../benchmarks/training/lost_electrodes.md)). And behind the same server the small GRU holds
36 people inside 10 ms where Cortex holds 20.

**A second round against the plain GRU.** I then looked for anything that only Cortex could use, with 18 more
settings and every useful one given to the plain GRU as well
([log](../benchmarks/training/experiments/README.md#beating-a-gru-of-cortexs-size-2026-12-29)). The ideas came
from POYO, POSSM, BACT and the winners of the Brain-to-Text competition. Hiding 30% of the neurons from every training
window helped the most, followed by twice as many steps. On top of that, reading neurons by attention, spike times to 10 ms, several
small stacks and learning from a mix of teachers did not help clearly. Four earlier days of the same monkey added almost nothing to Cortex.

| 3 seeds, val | Sliding | Every 5 ms bin | 30% of electrodes silent |
|---|---|---|---|
| Cortex, new training | 0.925 | 0.929 | 0.881 |
| Plain GRU of its size, new training | 0.927 | 0.929 | 0.890 |
| Cortex, before | 0.914 | 0.918 | 0.764 |

Cortex did look better than the plain GRU when both had very few reaches to learn from, and the comparison I had
registered passed, but I had left out a GRU that starts from scratch with a loss at every time step, as Cortex does. Once I
added it, the registered lead was gone. A narrower one with only 50 reaches held over 20 new draws on MC_Maze
(+0.012 [+0.006, +0.019]) and not on another recording (+0.007 [−0.009, +0.024]), so I don't claim it.

**POYO's opposite order.** POYO reports a transformer at 0.947 and a GRU at 0.889 on this recording.
Its GRU reads 5 ms bins. On 5 ms bins my GRU drops from 0.901 to 0.876 on the holdout, 0.021 behind my
tuned Transformer on 50 ms bins, which is enough to turn the order around. Its transformer also sees spikes
from after each target. I gave 400 ms of those to both of mine, and the GRU stayed ahead as long as it was read at
the target's step ([log](../benchmarks/training/experiments/README.md#why-poyo-finds-the-opposite-order-2026-12-28-cpu)).

---

## 5. Training infrastructure

The training loop uses FSDP2 (`fully_shard`) for each self-attention block and then
the root, so the root's forward pass all-gathers block by block. Mixed precision
across ranks is bf16 parameters with fp32 reductions through FSDP's policy; a
single-GPU run uses bf16 autocast over forward and loss instead, with fp32 weights
and optimizer, and CPU runs stay in fp32. Each train JSON records which precision
ran. Sharded checkpoints use `torch.distributed.checkpoint`, which writes
per-rank shards and can reshard on load.

Running FSDP on one device exercises none of the distributed code paths, and the
review showed how much that hid. The loop called the sharded save only on rank 0.
But `dcp.save` is a *collective*: every rank has to call it, so the first
checkpoint of any multi-GPU run would have deadlocked. Saves now run on every rank,
and rank 0 broadcasts the "is this the best model" decision so all ranks take the
same branch. A two-process gloo test on CPU exercises save and load; the old pattern fails it.

A second bug hid behind the default `grad_accum_steps: 1`. The loop's step counter
counted micro-batches while the LR scheduler counted optimizer steps, so with
accumulation enabled, training stopped before the cosine schedule finished. `step`
now means optimizer steps, and a regression test fails on the old loop.

There is one training loop. `make train-xs / train-s / train-m` train each size
on the causal trial-aligned protocol through it, in one process or sharded
under `torchrun`, and `make train-fsdp MODEL=s NPROC=2` runs the Hydra
sliding-window path through the same loop. Moving the trial-aligned training
onto it changed no result: the selected recipe's seed-0 run is bitwise
identical before and after, loss log, eval log and checkpoint. W&B is opt-in.

---

## 6. Profiling first

The project rule was no Triton kernel without a profile that justifies it. The
first profile was a Cortex-S forward pass on an Apple M4 Pro (MPS), batch 32,
about 512 events per sample:

| Section | Time (ms) | % of forward |
|---|---|---|
| Self-attention stack (×7) | 100.6 | 78.0% |
| Cross-attention | 13.6 | 10.5% |
| `pack_events` (before fix) | 13.6 | 10.5% |
| Behavior head | 3.0 | 2.3% |
| Tokenizer | 1.4 | 1.1% |

`pack_events`, which just scatters a flat event list into a padded batch, cost as
much as cross-attention. The profiler trace explained why:

```
aten::_local_scalar_dense   83.68%   471.9 ms   270 calls
```

That's 54 `.item()` calls per forward pass, from a Python loop computing each batch
element's offset. Every `.item()` drains the device queue and syncs with the CPU.
A cumulative sum replaces the loop. `pack_events` dropped from 13.6 ms to 7.8 ms
and the full forward from 133.2 ms to 129.0 ms, with no kernel needed. This is the
part of the project I'd still point to first: the profile found a real bottleneck,
and the fix was one line.

---

## 7. Triton kernels: what the A10 said

Three kernels were written, each with a CUDA correctness test against its PyTorch
reference (fp32 within 1e-4; bf16 tolerances per kernel, up to atol 0.1 for RMSNorm):

- **Fused spike tokenizer:** the three embedding lookups and their sum in one kernel.
- **Block-sparse cross-attention:** a FlashAttention-2-style online softmax that
  skips masked (latent tile, event tile) blocks.
- **Fused RMSNorm + linear:** normalisation applied inside the matmul so the
  normalised activations never round-trip through memory.

Benchmarked on an A10 against the baseline the model actually runs:

| Kernel | Result | Used by the model |
|---|---|---|
| Fused tokenizer | 0.64× at batch 1, 0.79× at batch 4, up to 7.9× at batch 128 | opt-in |
| Sparse cross-attention vs SDPA | slower in 14 of 15 shapes (0.27–0.9×); 1.57× only at E = 2048, 25% tile density | no |
| Fused RMSNorm + linear vs cuBLAS | 0.78–1.87×; slower at the B×L = 8192 projections | no |

The "27×" I first reported compared the sparse kernel with the eager reference,
which materialises the full score matrix. That's a correctness oracle, not a
baseline. At Cortex-S serving shapes the work per call is tiny, so launch overhead
and occupancy dominate, and FlashAttention and cuBLAS are very hard to beat.
Tile skipping only pays off with many event tiles that are mostly masked.

Two more lessons. The RMSNorm kernel targets an operation the model doesn't
have: it uses LayerNorm. And the tokenizer kernel optimises 1% of the forward pass,
below the project's own 5% rule. Profiling picked the right *place*
(self-attention, 78%), but the next step there is CUDA graphs or
`torch.compile` to remove launch overhead at batch 1–8, not more hand-written kernels.

---

## 8. INT8 quantization

Weights get symmetric per-output-channel INT8 scales. Activations get a per-tensor
scale from the 99th percentile of per-batch abs-max values over calibration
batches. Embeddings and LayerNorms stay in float.

The first evaluation used random weights and synthetic inputs, so it could
measure memory but nothing about model quality. The activation scales were also
computed and then never used. The real measurement uses the trained Cortex-S
checkpoint, calibrates on 256 train trials, and evaluates on the 574 val trials.
On every checkpoint measured (the legacy and the causal Cortex-S, and both causal
Cortex-XS models) INT8 is within 0.1% R² of bf16, weight-only and W8A8 alike. On the
selected Cortex-XS that is 0.7071 (weight-only) and 0.7072 (W8A8) against bf16 0.7067,
in 3.7 MB of weights instead of 9.8 MB fp32; Cortex-S goes from 49.6 MB in bf16 to
27.8 MB. Per-checkpoint tables: [legacy Cortex-S](../benchmarks/quantization/results.md),
[causal Cortex-S](../benchmarks/quantization/results_causal.md),
[selected Cortex-XS](../benchmarks/quantization/results_causal_xs_l32l2_tok50.md),
[4.83 M Cortex-XS](../benchmarks/quantization/results_causal_xs_tok50.md).

The Cortex that replaced these models keeps its score too: 0.9246 to 0.9249 on sliding windows in INT8
against 0.9249 in bf16 ([table](../benchmarks/quantization/results_cortex.md)). Only its linear layers
convert, which hold 54% of the parameters. The GRU layers stay in fp32, so it shrinks from 11.6 MB
to 6.9 MB and no further.

W8A8 mode simulates the numerics of a true INT8 GEMM, which finally makes the
calibration do something. Both modes are far inside the "< 1% R² loss" goal. By default the
weights are dequantized in every forward pass, which saves storage and neither time nor peak memory. A
real INT8 GEMM is there as an opt-in and keeps the score. Whether it is faster is for the L4 session.

---

## 9. Serving

**Scheduler.** Requests wait in a priority queue ordered by deadline. The loop takes
everything already queued, up to 32 requests (no wait by default; `batch_timeout_ms`
adds one), runs the batch, and resolves each caller's future. Spike decoding is a one-shot forward pass, not
autoregressive, so there are no per-request decode cursors: batching is purely
for throughput. The failure model was hardened during review:

- a worker error fails only its batch, never the loop;
- every request has a hard timeout, so a stall becomes a 504, not a hung client;
- requests whose caller already gave up are skipped;
- a full queue returns 429 immediately;
- if the loop ever dies, readiness flips to 503 so traffic stops arriving.

**Input safety.** An out-of-range embedding index on CUDA is a device-side assert
that poisons the context for every later request. Events are now bounds-checked
against the loaded model before anything reaches the GPU. A configured checkpoint
that doesn't exist now fails startup; before, it logged a warning and served random weights
behind a green readiness probe. The `/stream` WebSocket endpoint had never worked
(FastAPI can't inject a `Request` into a WebSocket route). It's fixed, and a malformed
frame now gets a per-frame error instead of dropping the session.

**What the load test actually measured.** The A10 report said 255 req/s, p50 27 ms,
"steady-state p99 ≈ 28 ms". The harness called the worker directly with one
request at a time, so the scheduler was never exercised. Its report text
("batches typically contain 8 requests") was a hardcoded template, and the
measured p99 was 261 ms, a first-batch warm-up spike. What the run does show: 500
serial batch-1 requests in 1.96 s, about 3.9 ms per request with warm-up and host
overhead included (the report recorded only `cuda`, not the GPU model). The 27 ms p50
was requests queueing behind each other.

The rewritten harness goes through the real scheduler, discards warm-up requests,
records the batch sizes that actually formed, and runs a naive batch-1 baseline on
the same device. On a 4-core CPU the scheduler forms batches of 8 at concurrency 8
and gains only about 1.15× in throughput over naive batch-1, while p99 grows several
times ([numbers](../benchmarks/serving/results.md#cpu-measured-4-thread-x86-container-random-weights)).
On CPU, batching barely helps throughput and hurts latency: one request already
saturates the cores, so batch 8 takes about 8× as long. Continuous batching pays off when
one request leaves the hardware idle, which is the GPU case.

**Then the load itself was wrong.** Both harnesses sent the next request only after the
last answer. A live recording doesn't wait: data arrives on a fixed clock. A client that
waits slows down with the server, so a stall is counted once per client instead of
once per request it delays. `scripts/latency_test.py` replays real MC_Maze windows as live
sessions, one request per person every 10 ms, and times each answer from when its request was
due. It found the server freezing for 24 ms on every full garbage collection, because
Python rescanned the loaded model and libraries each time. Freezing those objects after
warm-up and validating requests straight from the JSON took p99 with 8 people from 30 ms to
3 ms on a laptop CPU, which now holds [20 people inside
10 ms](../benchmarks/serving/results.md#latency-at-a-live-pace). The target itself moved
from an unsourced 30 ms to [10 ms at any load](slo.md#why-10-ms).

---

## 10. Observability and operations

- **Metrics:** Prometheus counters and histograms for requests, end-to-end and
  inference latency, queue depth and wait, batch size, errors by type, and GPU
  memory and utilisation.
- **Tracing:** OpenTelemetry spans run from the HTTP handler through the
  scheduler's dispatch. The caller's trace context is captured at `submit()` and
  restored at dispatch, so batch spans are children of request spans.
- **Dashboards:** three Grafana dashboards (traffic, latency, resources).
- **Logs:** structured, via structlog.
- **Alerts:** Prometheus rules: multi-window burn-rate alerts for the latency and
  availability SLOs, plus threshold alerts ([SLOs](slo.md)). No Alertmanager is
  configured to route them.
- **Deployment:** a multi-stage Dockerfile, a docker-compose stack (engine,
  Prometheus, Grafana, OTel collector, k6), and a Helm chart.

The status, stated plainly:

- **The compose stack runs on Linux** (the Grafana dashboards in the README come
  from it); a run on the Mac is still open. The review fixed both images, which
  only worked because of an editable install pointing at a path missing from the
  runtime stage. The CPU image was also missing a dependency.
- **Image size is unmeasured.** A CUDA PyTorch install alone is far over the
  500 MB target, so that target needs revisiting.

---

## 11. Results

| Area | Result | Status |
|---|---|---|
| Decoding, causal, every 5 ms bin | Cortex 0.929 ≈ plain GRU of its size trained the same way 0.929 > small GRU 0.903 > tuned Transformer 0.900 ≈ first Cortex 0.897 > Wiener 0.697 > Kalman 0.612 | measured |
| Decoding, causal, one target per trial, 50 ms bins (first version of Cortex) | GRU 0.725 > Transformer 0.711 > Cortex-XS 0.705 (4.8 M) ≈ 0.702 (2.4 M, selected) > Wiener 0.671 > Cortex-S 0.631 | measured |
| Decoding, causal, 5 ms bins | GRU 0.704 > Transformer 0.700 > Wiener 0.671 > Cortex-S 0.623 > Cortex-XS 0.617 | measured |
| Decoding, legacy | Wiener 0.697 > Transformer 0.646 > Cortex-S 0.597 > GRU 0.542 | measured |
| Profiling fix | `pack_events` 13.6 → 7.8 ms; forward 133.2 → 129.0 ms (MPS) | measured |
| Kernels vs production baseline | tokenizer wins only at batch ≥ 16; sparse attention loses to SDPA; RMSNorm kernel not applicable | measured (A10) |
| INT8 | ≤ 0.1% R² change vs bf16 on all five checkpoints; Cortex-S 27.8 MB vs 49.6 MB | measured |
| Serving | Cortex: 20 people at once with p99 ≤ 10 ms on a laptop CPU, live pace (small GRU: 36); GPU capacity pending (NVIDIA L4) | measured / pending |
| Tests | CPU suite incl. serving integration and 2-process checkpointing (`make test-fast`, run in CI) | passing |

Every row links to a script and raw JSON in [`BENCHMARKS.md`](../BENCHMARKS.md).

---

## 12. What I would do differently

**Test the evaluation before the model.** The misaligned velocity cost more time than
anything else, and a single plot of binned speed against population firing rate
would have shown it in minutes. Any time every model, including the simplest one, scores
zero, suspect the data first.

**Give the baseline the same tuning effort.** A Wiener filter with no intercept
and an arbitrary penalty is not a baseline, it's a foil. Cross-validating one
hyperparameter moved it from 0.48 to 0.58, and adding timing features took it to 0.70. Size counts
as effort too: Cortex beat a GRU a sixth of its size, and tied with one of its own.

**Check the input representation before the regulariser.** I reached for
dropout and more targets because the curves looked like overfitting. The fix
was giving the model rates instead of point events, which every classical
decoder does by default.

**Make a new objective memorise one batch first.** The masked-spike head was
wrong in a way no loss curve on real data could distinguish from "the task is
hard". A fixed-batch overfit test took a minute and found it.

**Decide causality up front.** For a BCI, "what can the decoder know at time t" is
the whole problem. A window that includes the future produces numbers that don't
mean anything for the use case.

**Make every benchmark prove its path.** The load test never touched the
scheduler, and its report template printed claims nobody had measured. Harnesses
now record what they did (batch sizes formed, warm-up discarded, device name), and the
kernel report is generated from the JSON so the prose can't drift from the data.

**Compare against what production runs.** The kernel speedups were real against the
eager reference and irrelevant against SDPA. The right question is always
"faster than what the model does today?"

**Exercise the distributed path.** FSDP on one GPU is configuration, not testing.
A two-process CPU test would have caught the checkpoint deadlock on day one.

---

## 13. What transfers to LLM serving

- **The continuous-batching scheduler:** deadline ordering, admission control,
  per-batch failure isolation and request timeouts carry over directly. LLM serving
  adds per-request decode state on top.
- **Caches, and when not to build one:** an LLM's KV cache pays because a token's
  K/V never changes once computed. In the first version of Cortex it did: tokens carried
  window-relative time, so every surviving spike got new K/V when the window slid. Even an exact
  per-token K/V table saved 0.3 ms of a 10 ms forward, so the paged embedding cache
  built in phase 3 was profiled and removed
  ([profile](../benchmarks/profiling/stream_cache.md)). Check the invariant the cache
  relies on before borrowing the layout.
- **Kernel work:** the same rule holds. Launch overhead dominates small batches, and
  vendor kernels are the baseline to beat, not eager PyTorch.
- **INT8:** per-channel weights with calibrated activation scales is standard static
  quantization, and simulating W8A8 before building the GEMM is a cheap way to know
  whether the GEMM is worth building.
- **FSDP2:** `fully_shard`, bf16 mixed precision and DCP checkpoints are the same as
  in LLM fine-tuning, collective-call pitfalls included.

---

## Reproduce

```bash
pip install -c constraints.txt -e ".[dev,train]"   # Python 3.12
make test-fast                  # CPU suite
make demo                       # server + REST + WebSocket round trip
make data                       # MC_Maze from DANDI (~690 MB)
make checkpoints                # trained weights from git-lfs
make eval                       # Wiener baselines + every checkpoint in benchmarks/training/
python scripts/eval_trial_aligned.py --neural-baselines    # + GRU / Transformer
make train-xs && make eval      # selected Cortex-XS, seed 0 (about 2 min on a 4-core CPU)
make train-s && make eval       # causal Cortex-S, 50 ms tokens (2 h 13 min on a 4-core CPU)
make bench-serving              # naive vs scheduler load test
make bench-kernels              # CUDA only
```

`make train-xs` and `make train-s` write to `benchmarks/training/` under the names of
the committed checkpoints, replacing them; set `OUT_DIR=<dir>` to keep the committed
weights. A rerun matches the committed one bit for bit only on the same CPU and thread
count.
