# Cortex-Engine

**Cortex-Engine reads the electrical activity of brain cells and predicts how a hand is
moving.** It is a neural network, a server built to run that network live, and a careful test
of how well both of them work.

```mermaid
flowchart LR
    A["<b>Brain cells fire</b><br/>recorded by electrodes"] --> B["<b>Cortex-Engine</b><br/>reads the last 0.6 seconds"]
    B --> C["<b>Prediction</b><br/>how fast the hand is moving,<br/>and in which direction"]
    C --> D["<b>What it could drive</b><br/>a cursor or a robotic arm"]
```

You don't need a background in neuroscience or machine learning to follow this page. Terms are
explained where they first appear, and again in the [word list](#word-list). The technical
detail is in the fold-out sections.

<details>
<summary><b>For machine learning readers: the 30-second version</b></summary>

- A 2.4 M-parameter Perceiver-style spike decoder, served through a deadline-aware batching
  scheduler behind FastAPI, with Triton kernels, INT8 and full observability.
- Causal hand-velocity decoding on MC_Maze: per-bin val R² **0.897**, against 0.903 for a
  0.5 M GRU (−0.006, 95% CI −0.010 to −0.002) and 0.884 for a Transformer (+0.014, 95% CI
  +0.010 to +0.017). Three seeds, paired bootstrap over 574 val trials.
- `/stream` round trip on a 4-core CPU: 13.6 ms p50, 21.3 ms p99. GPU latency is not measured
  yet, and I don't estimate it.

</details>

## The problem

When you reach for a cup, cells in a part of your brain called the **motor cortex** send out
tiny electrical pulses, called **spikes**. Record a hundred or so of those cells at once and
you can work out where the hand is going. No single cell tells you much. The information is in
how the whole group changes together over time
([Churchland et al., 2012](https://doi.org/10.1038/nature11129)).

This is the idea behind **brain-computer interfaces**, which let a person move a cursor or a
robotic arm by thinking about the movement. Two things make that hard:

- **It has to be fast.** If the prediction comes late, the cursor lags behind what the person
  meant to do.
- **Spikes are messy input.** They don't arrive as a neat table. They arrive one at a time, at
  irregular moments, from whichever cells the electrodes picked up that day.

I built Cortex-Engine to work through that problem end to end. It has three parts:

1. **The model**, called Cortex, turns spikes into a predicted hand movement. A model that does
   this is called a **decoder**.
2. **The server** runs the model live: it takes in spikes, groups requests so the most urgent
   go first, and sends predictions back.
3. **The test** checks both on real recordings: 137 cells in the motor cortex of a monkey
   reaching through on-screen mazes. The data is public. It is called MC_Maze, from the
   [Neural Latents Benchmark](https://neurallatents.github.io/)
   ([Pei et al., 2021](https://arxiv.org/abs/2109.04463)).

## How well does it work?

The score is called **R²**. A score of 1 is a perfect prediction. A score of 0 is no better than
always guessing the average movement.

I compared Cortex with three other decoders, all given the same data:

| Decoder | What it is | Size | Score (R²) |
|---|---|---|---|
| GRU | A small network that reads the signal step by step and keeps a running memory | 0.5 M | **0.903** |
| **Cortex (this project)** | Boils the spikes down to a short summary, then predicts from it | 2.4 M | **0.897** |
| Transformer | The general design behind modern chatbots, applied to the same data | 3.2 M | 0.884 |
| Wiener filter | A classic formula with no neural network, long used for this task | — | 0.697 |

"Size" is how many numbers the model learns during training, in millions.

- **Cortex predicts hand movement well.** It beats the Transformer, and it beats the classic
  formula by a wide margin.
- **It does not beat the GRU.** The much smaller GRU is still ahead by 0.006. That gap is small,
  but it is real.

![Left: scores of Cortex, the GRU and the Transformer. Right: the difference between Cortex and each of them, with its 95% range](docs/figures/hero_r2.png)

<sub>**How to read this.** Left: each large dot is a decoder's average score, and the small dots
are its three separate training runs. Further right is better. Right: how far Cortex is ahead of
(right of the dashed line) or behind (left of it) each decoder. If the bar doesn't touch the
dashed line, the difference is very unlikely to be luck. Drawn from
[`dense_training_val.json`](benchmarks/training/dense_training_val.json) by `make figures`.</sub>

<details>
<summary><b>Details: every score, its uncertainty, and a second test</b></summary>

MC_Maze, causal 600 ms windows, 3 seeds, val R². Intervals are paired bootstraps over whole val
trials ([per-bin report](benchmarks/training/dense_training_val.md),
[sliding-window report](benchmarks/training/sliding_window.md)):

| Model | Params | Sliding windows | Every 5 ms bin | Cortex − model, every bin |
|---|---|---|---|---|
| **Cortex-XS** (`make train-sliding`) | 2.4 M | 0.892 | **0.897** | reference |
| GRU | 0.5 M | **0.899** | **0.903** | −0.006 [−0.010, −0.002] |
| Vanilla Transformer | 3.2 M | 0.878 | 0.884 | +0.014 [+0.010, +0.017] |
| Wiener filter, 12×50 ms history | — | 0.572 | 0.697 | +0.201 [+0.191, +0.211] |

"Sliding windows" scores the velocity at the end of a window placed every 50 ms through each
trial. "Every 5 ms bin" scores each bin from 250 ms before movement onset to 450 ms after, and
is the score quoted above. Neither is the NLB leaderboard metric, which decodes acausally with a
100 ms lag.

**One target per trial** (velocity at movement onset, 574 targets;
[report](benchmarks/training/trial_aligned_causal.md)): Wiener 0.671, GRU 0.725 ± 0.007,
Transformer 0.711 ± 0.012, Cortex-XS 0.702 ± 0.007. With one target per trial the val set is too
small to rank these models: the Cortex − GRU interval is −0.051 to +0.007, and every
seed-ensemble comparison with the GRU also contains 0
([ensembles](benchmarks/training/ensemble_causal.md)). Scoring many bins per trial is what made
the differences measurable.

</details>

## Can you trust these numbers?

It is easy to fool yourself with results like these. These are the rules I used:

- **No looking into the future.** A live system can't see spikes that haven't happened yet, so
  the model never sees them either. It only gets the past 0.6 seconds.
- **No scoring on practice questions.** The models learn from about 1,550 reaches. I choose
  between versions on a separate set of about 170. The scores above come from 574 other reaches.
- **No lucky runs.** Training starts from random numbers, so I train each network three times and
  report the average.
- **No calling noise a win.** I redraw the 574 reaches at random 2,000 times and see how much
  each gap moves. I call a gap real only if the same decoder stays ahead across the middle 95%
  of those redraws.
- **I say so when something fails.** Two of my early results were wrong. In one, the spikes and
  the hand movement had slipped out of step by up to 128 seconds. In the other, I had set up the
  classic formula badly, which made Cortex look better than it was. Both are fixed, and the old
  numbers are still listed, marked as replaced, in the
  [training results](benchmarks/training/results.md).

## How the model works

```mermaid
flowchart LR
    A["<b>1. List the spikes</b><br/>which cell, when,<br/>how many"] --> B["<b>2. Summarise</b><br/>32 slots each collect<br/>what matters"]
    B --> C["<b>3. Combine</b><br/>the slots compare<br/>notes, twice"]
    C --> D["<b>4. Predict</b><br/>hand speed and<br/>direction"]
```

1. **List the spikes.** Time is cut into steps of 50 milliseconds. Each cell that fired in a
   step becomes one entry, called a **token**: which cell, when, and how many times. Quiet
   moments make fewer tokens, so they cost less to process.
2. **Summarise.** The number of tokens changes from moment to moment. The model has 32 fixed
   slots, called **latents**, that look over all the tokens and collect what matters.
3. **Combine.** The slots exchange information with each other, in two rounds.
4. **Predict.** The result becomes two numbers: how fast the hand is moving sideways, and how
   fast it is moving up or down.

This design is a **Perceiver** ([Jaegle et al., 2021](https://arxiv.org/abs/2107.14795)). I chose
it because the summary is the same size however many cells were recorded. A GRU is built for one
fixed set of cells. That's where a Perceiver should have an edge over a GRU: it can learn from
many recordings and many animals at once, as POYO does
([Azabou et al., 2023](https://arxiv.org/abs/2310.16046)). I haven't shown that here. My first
small attempt with several recordings didn't help, and the larger ones need a GPU and were not
run.

<details>
<summary><b>Details: layers, and how a request moves through the server</b></summary>

```mermaid
flowchart TD
    A["Spike events<br/>(neuron_id, time_bin, value)"]
    B["<b>SpikeTokenizer</b><br/>3 embedding lookups, summed → (E, D) tokens<br/>(fused Triton kernel available, off by default)"]
    C["<b>Cross-attention</b><br/>L latent queries × E spike tokens (SDPA)"]
    D["<b>Self-attention × N</b><br/>LayerNorm → QKV → SDPA → MLP"]
    E["<b>Behavior head</b><br/>hand velocity (x, y)"]
    A --> B --> C --> D --> E
```

```mermaid
flowchart LR
    client(["client"])
    validate["<b>validate</b><br/>(bounds, schema)"]
    sched["<b>Scheduler</b><br/>EDF queue, batch ≤ 32"]
    worker["<b>InferenceWorker</b><br/>1 thread, 1 GPU stream<br/>pinned H2D → forward → split per request"]
    errors["<b>422 / 429 / 503 / 504</b><br/>per-batch failure isolation, request timeout"]
    client -- "REST /decode" --> validate
    client -- "WS /stream" --> validate
    validate --> sched --> worker
    validate -.-> errors
    sched -.-> errors
    worker -.-> errors
    errors -.-> client
```

Nothing is cached between streaming windows. Tokens carry window-relative time bins, so a
spike's cross-attention K/V changes every time the window slides. An exact per-token K/V table
would save 0.3 ms of a 10 ms CPU forward, so I removed the earlier embedding cache
([profile](benchmarks/profiling/stream_cache.md)). The engineering decisions are written up in
[`docs/writeup.md`](docs/writeup.md).

</details>

## What helped, and what didn't

**Helped**

- **Longer time steps.** Grouping spikes into steps of 50 milliseconds instead of 5 raised Cortex
  from 0.617 to 0.705. (That was on an earlier test, which scores a single moment per reach and
  gives lower scores overall.) The other decoders gained from this too.
- **More varied examples.** Cutting the training recording into ten times as many overlapping
  pieces, for the same amount of computing, added 0.006 and halved the gap to the GRU
  ([report](benchmarks/training/dense_training.md)).

**Didn't help**

- **A bigger model.** A version ten times the size scored lower (0.631 against 0.702 on the
  earlier test). The limit here is the amount of data, not the size of the model.
- **A longer look back.** Giving Cortex 1.2 seconds of spikes instead of 0.6 made no difference I
  could tell apart from luck.
- **Practice on a guessing game.** Hiding some spikes and training the model to fill them in
  first didn't improve its predictions on this recording.
- **Averaging the model's settings** over the course of training.

Every experiment, including the failed ones, is in the
[experiment log](benchmarks/training/experiments/README.md).

## Is it fast enough?

Research systems aim to answer within a few hundredths of a second. My target is under 30
milliseconds for 99 out of 100 requests, on a graphics card (**GPU**) called the NVIDIA A10.

- **On an ordinary 4-core processor**, with one live stream, the small model (Cortex-XS) answers
  in 13.6 milliseconds in the typical case. 99 out of 100 answers arrive within 21.3 milliseconds.
- **On the A10, it isn't measured yet.** Those tests run together in one rented session at the
  end. Until then this page says "pending"; I don't guess.
- **Shrinking the model costs no accuracy.** Storing its numbers in 8 bits each cuts the file from
  9.8 MB to 3.7 MB with the same score. This is called **INT8**. It saves storage but not yet
  time.

<details>
<summary><b>Details: server throughput, custom GPU code and INT8</b></summary>

**Serving** (through the real scheduler, warm-up discarded;
[details](benchmarks/serving/results.md)):

| Hardware | Model | Measurement | Result |
|---|---|---|---|
| 4-core CPU | Cortex-XS | Throughput, naive batch 1 → scheduler, 8 clients | 160 → 184 req/s (1.15×) |
| 4-core CPU | Cortex-S | Same | 27 → 32 req/s (1.16×), p99 307 ms |
| 4-core CPU | Cortex-XS | `/stream` round trip p50 / p99, one session | 13.6 / 21.3 ms |
| NVIDIA A10 | Cortex-S | p99 through the scheduler (target < 30 ms) | pending |

The two CPU throughput rows used random weights and the old 5 ms batch timeout. The new default
is 0 ms, which measured 173–185 req/s for XS in a paired run
([batch timeout](benchmarks/serving/results.md#batch-timeout-5-ms-vs-0)). An earlier A10 report
(255 req/s, "p99 ≈ 28 ms") came from a harness that never called the scheduler, so I withdrew it.

**Kernels** (NVIDIA A10, against the baseline the model actually runs;
[details](benchmarks/kernels/results.md)):

| Kernel | Result at serving shapes | Used by model |
|---|---|---|
| Fused tokenizer | 0.64–0.79× (slower) at batch ≤ 4, 2.5–7.9× at batch ≥ 16 | opt-in |
| Block-sparse cross-attention | 0.27–0.53× vs SDPA; 1.57× only at E=2048 / 25% density | no |
| Fused RMSNorm + linear | 0.78–1.87×; model uses LayerNorm | no |

At these small shapes, FlashAttention and cuBLAS win. The earlier "27×" was measured against an
eager reference, not SDPA. All three kernels have CUDA correctness tests against PyTorch
references (`tests/unit/test_kernel_*.py`).

**INT8** (per-channel; [details](benchmarks/quantization/results_causal_xs_l32l2_tok50.md)):
weight-only 0.7071 and W8A8 0.7072 against bf16 0.7067 for the trial-aligned Cortex-XS, in 3.7 MB
instead of 9.8 MB fp32. The default forward pass still dequantizes, so it is no faster. A real
INT8 GEMM is available as an opt-in; its GPU speed is measured in the A10 session.

</details>

## Try it

You need Python 3.12. You don't need a GPU.

```bash
pip install -c constraints.txt -e ".[dev,train]"   # install
make demo                                          # start the server and send it spikes
```

The demo sends made-up spikes to an untrained model, so its predictions mean nothing. It shows
the path of a request: spikes go in, a hand velocity comes out, and the server reports how long
each step took.

![The demo in a terminal: the server starts, receives spikes and returns hand velocity](docs/figures/demo.gif)

<sub>Recorded on a 4-core CPU with the trained Cortex-XS loaded (trial-aligned recipe, 2.4 M
params, 50 ms tokens); re-record with `make demo-gif`.</sub>

<details>
<summary><b>Get the trained models, train your own, run the full stack</b></summary>

Install [Git LFS](https://git-lfs.com/) before `make checkpoints`; a normal clone does not
download the weights.

```bash
make test-fast                      # CPU test suite
make checkpoints                    # trained checkpoints (245 MB)
make data                           # download MC_Maze (~690 MB)
make train-sliding SEED=0           # train Cortex-XS, continuous-decoding recipe
make eval-dense                     # score Cortex and the baselines at every 5 ms bin
make train-xs                       # trial-aligned recipe (also train-s, train-m)
make eval                           # onset protocol: Wiener + every trained checkpoint
make train-fsdp MODEL=s NPROC=2     # multi-GPU FSDP2 via torchrun
make bench-serving                  # naive vs scheduler load test
make docker-up                      # engine + Prometheus + Grafana (docker-up-cpu without a GPU)
```

`make help` lists every target.

</details>

## Watching it run

A live system needs gauges, so you can see trouble before the user does. The server reports how
many requests arrive, how long each one takes and how hard the machine is working, and shows it
on dashboards. Here I raised the load step by step until the server couldn't keep up:

![Response times over 13 minutes: they climb as requests start to queue](docs/figures/grafana_latency.png)

<sub>Response times on an ordinary 4-core processor with the larger Cortex-S model. The dashed
line is the 30 ms target, which is set for a GPU; this processor goes far past it once requests
queue.</sub>

<details>
<summary><b>The other two dashboards, and how to start them</b></summary>

`make docker-up` (NVIDIA GPU) or `make docker-up-cpu` starts the engine with Prometheus and
Grafana; dashboards are at `localhost:3000` (admin / admin). The captures show 13 minutes of
closed-loop load stepping from 4 to 40 clients, through saturation and a burst that times out
(`scripts/grafana_screenshots.py` drives the traffic and takes them). The GPU panels fill during
the A10 session.

![Grafana traffic dashboard: request rate, error rate, queue depth, requests in flight](docs/figures/grafana_traffic.png)

![Grafana resources dashboard: process CPU and memory; GPU panels empty on a CPU deployment](docs/figures/grafana_resources.png)

</details>

## What is still open

- **Speed on a GPU.** One rented session will measure response times on the NVIDIA A10, time the
  custom GPU code, and train the largest model for the first time. The commands are ready, in
  order, in [the roadmap](ROADMAP.md#1-a10-re-run-of-the-numbers-that-need-a-gpu).
- **The gap to the GRU.** On one recording, the small GRU is still the better decoder. The open
  question is whether learning from many recordings changes that.

## Word list

| Word | Meaning |
|---|---|
| **Spike** | One short electrical pulse from a brain cell |
| **Motor cortex** | The part of the brain that helps plan and control movement |
| **Decoder** | A program that turns brain activity into a prediction, here hand movement |
| **R²** | The score. 1 is perfect; 0 is no better than always guessing the average |
| **95% interval** | The range a result stays in when the test reaches are redrawn at random. If it excludes 0, I call the difference real |
| **Parameters** | The numbers a model learns during training. More parameters means a bigger model |
| **Token** | One entry in the model's input: which cell, when, how many spikes |
| **Latents** | The model's fixed set of summary slots |
| **Seed** | The random starting point of a training run |
| **p50 / p99** | Half of all answers are faster than p50; 99 out of 100 are faster than p99 |
| **GPU** | A graphics card, which can run neural networks much faster than an ordinary processor |

## Go deeper

| If you want | Read |
|---|---|
| Every number in one place | [`BENCHMARKS.md`](BENCHMARKS.md) |
| The full story and the engineering decisions | [`docs/writeup.md`](docs/writeup.md) |
| Every experiment, including the failed ones | [Experiment log](benchmarks/training/experiments/README.md) |
| What happens next | [`ROADMAP.md`](ROADMAP.md) |
| How to run and fix the server | [`docs/runbook.md`](docs/runbook.md) |

<details>
<summary><b>What is in each folder</b></summary>

```
cortex/
  models/        tokenizer, perceiver, cortex (XS/S/M)
  kernels/       Triton kernels + benchmarks
  quantization/  per-channel INT8 (weight-only and W8A8)
  training/      FSDP2 loop, eval, sharded checkpointing, baselines
  data/          NLB / MC_Maze loader (pynwb + DANDI)
  serve/         FastAPI app, EDF scheduler, worker, metrics, tracing
configs/         Hydra configs (model / data / training / serving)
benchmarks/      per-concern results + raw JSON
ops/             Dockerfile, docker-compose, Grafana dashboards, Helm, k6
docs/            writeup, runbook, SLOs
```

</details>

## License

MIT
