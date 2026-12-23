# Cortex-Engine

**Cortex-Engine reads the electrical activity of brain cells and predicts how a hand is
moving.** This repository holds the whole path: the neural network, the server that runs it
live, and a careful test of both.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/flow_overview_dark.svg">
  <img alt="Flowchart. Brain cells fire and electrodes record them. Cortex-Engine reads the last 0.6 seconds. It predicts how fast the hand moves, and which way. That prediction could drive a cursor or a robotic arm, which is outside this project." src="docs/figures/flow_overview_light.svg" width="100%">
</picture>

You don't need to know any neuroscience or machine learning to follow this page. New words are
explained as they come up and collected in the [word list](#word-list). Each numbered section
opens with a summary in bold, so you can read only those and still get the whole story.

## At a glance

| | In plain words | For machine learning readers |
|---|---|---|
| **What it is** | A neural network that reads brain signals, and a server that runs it live | 2.4 M-parameter Perceiver-style spike decoder behind a deadline-aware batching scheduler |
| **Accuracy** | Scores **0.897**, where 1 is perfect. The best decoder I tested, a smaller network called a GRU, scores 0.903 | Causal per-bin val R². Cortex − GRU: −0.006, 95% CI −0.010 to −0.002 |
| **Speed** | A typical answer takes **13.6 milliseconds** on an ordinary processor | `/stream` round trip on a 4-core CPU: p50 13.6 ms, p99 21.3 ms. GPU not measured yet |
| **Tested on** | A public recording of 137 brain cells in a monkey reaching through mazes | MC_Maze, 3 seeds, paired bootstrap over 574 val trials |

**Contents:** [1. The problem](#1-the-problem) ·
[2. How it works](#2-how-it-works) ·
[3. Results](#3-results) ·
[4. Why you can trust the numbers](#4-why-you-can-trust-the-numbers) ·
[5. Try it](#5-try-it) ·
[6. What is still open](#6-what-is-still-open) ·
[Technical details](#technical-details) ·
[Word list](#word-list)

---

## 1. The problem

**Brain cells signal a movement with tiny electrical pulses. Turning those pulses into a
prediction has to be fast, and the pulses arrive in no neat order.**

### What brain cells tell us

When you reach for a cup, cells in a part of your brain called the **motor cortex** send out
tiny electrical pulses, called **spikes**. No single cell tells you much. But if you record a
hundred or so at once, the way the whole group changes over time shows where the hand is going
([Churchland et al., 2012](https://doi.org/10.1038/nature11129)).

A program that turns spikes into a predicted movement is called a **decoder**. Decoders are what
make **brain-computer interfaces** possible: systems that let a person move a cursor or a robotic
arm by thinking about the movement.

### What makes it hard

- **It has to be fast.** If the prediction comes late, the cursor lags behind what the person
  meant to do.
- **Spikes are messy input.** They don't come as a neat table. They come one at a time, at
  irregular moments, from whichever cells the electrodes picked up that day.

I built Cortex-Engine to work through that problem end to end, on real recordings. The data is a
public set called **MC_Maze**: 137 motor cortex cells, recorded while a monkey reached through
on-screen mazes. It comes from the [Neural Latents Benchmark](https://neurallatents.github.io/)
([Pei et al., 2021](https://arxiv.org/abs/2109.04463)).

---

## 2. How it works

**A neural network called Cortex boils the spikes down to a short summary and predicts the
movement from it. A server runs that network live.**

### The model: from spikes to movement

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/flow_model_steps_dark.svg">
  <img alt="Flowchart of the model in four steps. 1. List the spikes: which cell, when, how many. 2. Summarize: 32 slots each collect what matters. 3. Combine: the slots compare notes, twice. 4. Predict: hand speed and direction." src="docs/figures/flow_model_steps_light.svg" width="100%">
</picture>

1. **List the spikes.** Time is cut into steps of 50 milliseconds. Each cell that fired in a
   step becomes one entry, called a **token**: which cell, when, and how many times. Quiet
   moments make fewer tokens, so they cost less to process.
2. **Summarize.** The number of tokens changes from moment to moment, so the model has 32 fixed
   slots, called **latents**. Each one looks over all the tokens and collects what matters.
3. **Combine.** The slots exchange information with each other, in two rounds.
4. **Predict.** The result becomes two numbers: how fast the hand is moving sideways, and how
   fast it is moving up or down.

### Why I chose this design

This design is a **Perceiver** ([Jaegle et al., 2021](https://arxiv.org/abs/2107.14795)). Its
summary stays the same size however many cells were recorded, while a GRU is built for one fixed
set of cells. So a Perceiver should have the edge when it learns from many recordings and many
animals at once, as POYO does ([Azabou et al., 2023](https://arxiv.org/abs/2310.16046)).

I haven't shown that here. My first small attempt with several recordings didn't help, and the
larger ones need a graphics card and were not run.

### The server: answering live

The server loads the trained model, takes in spikes and sends predictions back. When several
requests arrive together, it groups them and puts the most urgent first. If one group fails, the
others carry on.

It also reports on itself: how many requests arrive, how long each one takes and how hard the
machine is working. That way you can see trouble before the user does. Here I raised the load
step by step until the server couldn't keep up:

![Response times over 13 minutes: they climb as requests start to queue](docs/figures/grafana_latency.png)

<sub>Response times on an ordinary 4-core processor with Cortex-S, a larger version of the
model. The dashed line is my 30 ms target, which is set for a graphics card. This processor goes
far past it once requests queue.</sub>

---

## 3. Results

**Cortex predicts hand movement well, just behind the best decoder I tested. On an ordinary
processor it typically answers in about 14 milliseconds.**

### Accuracy

The score is called **R²**. A score of 1 is a perfect prediction. A score of 0 is no better than
always guessing the average movement. I compared Cortex with three other decoders on the same
data:

| Decoder | What it is | Size | Score (R²) |
|---|---|---|---|
| GRU | A small network that reads the signal step by step and keeps a running memory | 0.5 M | **0.903** |
| **Cortex (this project)** | Boils the spikes down to a short summary, then predicts from it | 2.4 M | **0.897** |
| Transformer | The general design behind modern chatbots, applied to the same data | 3.2 M | 0.884 |
| Wiener filter | A classic formula with no neural network, long used for this task | — | 0.697 |

<sub>"Size" is how many numbers the model learns during training, in millions.</sub>

Cortex beats the Transformer, and it beats the classic formula by a wide margin. **It does not
beat the GRU.** That gap is small, 0.006, but it is real:

![Left: scores of Cortex, the GRU and the Transformer. Right: the difference between Cortex and each of them, with its 95% range](docs/figures/hero_r2.png)

<sub>**Left:** each large dot is a decoder's average score, and the small dots are its three
training runs. Further right is better. **Right:** how far Cortex is ahead of each decoder (right
of the dashed line) or behind it (left). If the bar doesn't touch the dashed line, the difference
is very unlikely to be luck. Drawn from
[`dense_training_val.json`](benchmarks/training/dense_training_val.json) by `make figures`.</sub>

### Speed

| Where it runs | Typical answer | 99 out of 100 answers within |
|---|---|---|
| Ordinary 4-core processor, one live stream | 13.6 ms | 21.3 ms |
| Graphics card (NVIDIA A10) | not measured yet | not measured yet; my target is 30 ms |

I don't guess the graphics card numbers. They will come from one rented session at the end.

The model can also be made smaller. Storing its numbers in 8 bits each, called **INT8**, cuts it
from 9.8 MB to 3.7 MB. That cost no accuracy on an earlier version of Cortex of the same size. I
haven't repeated the check on the version scored above. INT8 saves storage but not yet time.

### What helped, and what didn't

| What I tried | What happened | Helped? |
|---|---|---|
| **Longer time steps:** 50 milliseconds instead of 5 | 0.617 → 0.705 on an earlier test\*. The other decoders gained too | Yes |
| **More varied examples:** ten times as many overlapping pieces of the recording, for the same amount of computing | Added 0.006 and halved the gap to the GRU ([report](benchmarks/training/dense_training.md)) | Yes |
| **A bigger model:** ten times the size | 0.702 → 0.631 on the earlier test\*. This suggests the limit is the amount of data, not the size of the model | No |
| **A longer look back:** 1.2 seconds of spikes instead of 0.6 | No difference I could tell apart from luck | No |
| **Practice on a guessing game:** hide some spikes and learn to fill them in first | No better on this recording | No |
| **Averaging** the model's settings over the course of training | No better | No |

<sub>\* The earlier test scores a single moment per reach and gives lower scores overall. On it, the
bigger model and the 5 millisecond version were each trained once; the versions they are compared
with average three runs. Every experiment, including the failed ones, is in the
[experiment log](benchmarks/training/experiments/README.md).</sub>

---

## 4. Why you can trust the numbers

**Every score comes from reaches the model never learned from. The main scores average three
training runs, and I check small gaps against luck.**

It is easy to fool yourself with results like these. These are the rules I follow:

| Easy mistake | What I do instead |
|---|---|
| **Looking into the future** | The model only gets the past 0.6 seconds of spikes, as it would in a live system |
| **Scoring on practice questions** | The models learn from about 1,550 reaches. I choose between versions on about 170 others. The scores come from a further 574 |
| **Trusting a lucky run** | Training starts from random numbers, so every network in the accuracy table is trained three times and scored by its average |
| **Calling noise a win** | I redraw the 574 reaches at random 2,000 times. I call a gap real only if the same decoder stays ahead across the middle 95% of those redraws |

**Two of my early results were wrong.** In one, the spikes and the hand movement had slipped out
of step by up to 128 seconds. In the other, I had set up the classic formula badly, which made
Cortex look better than it was. Both are fixed. The old numbers are still listed, marked as
replaced, in the [training results](benchmarks/training/results.md).

---

## 5. Try it

**Two commands, and no graphics card needed.**

### Run the demo

You need Python 3.12.

```bash
pip install -c constraints.txt -e ".[dev,train]"   # install
make demo                                          # start the server and send it spikes
```

The demo shows the path of a request: spikes go in, a hand velocity comes out, and the server
reports how long each step took. It sends made-up spikes to an untrained model, so the
predictions themselves mean nothing.

![The demo in a terminal: the server starts, receives spikes and returns hand velocity](docs/figures/demo.gif)

<sub>Recorded on a 4-core CPU with the trained Cortex-XS loaded (trial-aligned recipe, 2.4 M
params, 50 ms tokens); re-record with `make demo-gif`.</sub>

### Use the trained models, or train your own

Install [Git LFS](https://git-lfs.com/) first. A normal clone does not download the trained
models.

```bash
# Get the trained models and the data
make checkpoints                    # trained checkpoints (245 MB)
make data                           # download MC_Maze (~690 MB)

# Reproduce the scores on this page
make train-sliding SEED=0           # train Cortex-XS, continuous-decoding recipe
make eval-dense                     # score Cortex and the baselines at every 5 ms bin
```

`make help` lists every other command, including the tests, the larger models, multi-GPU training,
the load test and the full server stack.

---

## 6. What is still open

**Two questions: how fast Cortex is on a graphics card, and whether learning from many recordings
lets it pass the GRU.**

- **Speed on a graphics card.** One rented session will measure response times on the NVIDIA A10,
  time the custom GPU code, and train the largest model for the first time. The commands are
  ready, in order, in [the roadmap](ROADMAP.md#1-a10-re-run-of-the-numbers-that-need-a-gpu).
- **The gap to the GRU.** On one recording, the small GRU is still the better decoder. The open
  question is whether learning from many recordings changes that.

---

## Technical details

For machine learning and systems readers. Click a line to open it.

<details>
<summary><b>Accuracy: every score, its uncertainty, and a second test</b></summary>
<br>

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

<details>
<summary><b>Model: the layers</b></summary>
<br>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/flow_model_layers_dark.svg">
  <img alt="Flowchart of the layers. Spike events (neuron_id, time_bin, value), then SpikeTokenizer (3 embedding lookups, summed; fused Triton kernel optional) giving E tokens, then cross-attention (L latent queries read the E spike tokens, SDPA) giving L latents, then N self-attention blocks (LayerNorm, QKV, SDPA, MLP), then the behavior head (one learned query per output) giving velocity x and y." src="docs/figures/flow_model_layers_light.svg" width="100%">
</picture>

Nothing is cached between streaming windows. Tokens carry window-relative time bins, so a
spike's cross-attention K/V changes every time the window slides. An exact per-token K/V table
would save 0.3 ms of a 10 ms CPU forward, so I removed the earlier embedding cache
([profile](benchmarks/profiling/stream_cache.md)). The engineering decisions are written up in
[`docs/writeup.md`](docs/writeup.md).

</details>

<details>
<summary><b>Server: how a request moves through it</b></summary>
<br>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/flow_request_dark.svg">
  <img alt="Flowchart of a request. The client calls REST /decode or WebSocket /stream. Validation checks the schema and embedding bounds. The scheduler takes the earliest deadline first, in batches of up to 32. The inference worker runs one thread and one GPU stream, and splits the result per request. The hand velocity goes back to the client. Errors also go back: 422 invalid, 429 queue full, 503 not running, 504 timed out, 500 batch failed. A failed batch does not stop the next one." src="docs/figures/flow_request_light.svg" width="100%">
</picture>

</details>

<details>
<summary><b>Server: speed and throughput</b></summary>
<br>

Measured through the real scheduler, warm-up discarded
([details](benchmarks/serving/results.md)):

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

</details>

<details>
<summary><b>Server: dashboards</b></summary>
<br>

`make docker-up` (NVIDIA GPU) or `make docker-up-cpu` starts the engine with Prometheus and
Grafana; dashboards are at `localhost:3000` (admin / admin). The captures show 13 minutes of
closed-loop load stepping from 4 to 40 clients, through saturation and a burst that times out
(`scripts/grafana_screenshots.py` drives the traffic and takes them). The GPU panels fill during
the A10 session.

![Grafana traffic dashboard: request rate, error rate, queue depth, requests in flight](docs/figures/grafana_traffic.png)

![Grafana resources dashboard: process CPU and memory; GPU panels empty on a CPU deployment](docs/figures/grafana_resources.png)

</details>

<details>
<summary><b>GPU: custom Triton kernels</b></summary>
<br>

NVIDIA A10, against the baseline the model actually runs
([details](benchmarks/kernels/results.md)):

| Kernel | Result at serving shapes | Used by model |
|---|---|---|
| Fused tokenizer | 0.64–0.79× (slower) at batch ≤ 4, 2.5–7.9× at batch ≥ 16 | opt-in |
| Block-sparse cross-attention | 0.27–0.53× vs SDPA; 1.57× only at E=2048 / 25% density | no |
| Fused RMSNorm + linear | 0.78–1.87×; model uses LayerNorm | no |

At these small shapes, FlashAttention and cuBLAS win. The earlier "27×" was measured against an
eager reference, not SDPA. All three kernels have CUDA correctness tests against PyTorch
references (`tests/unit/test_kernel_*.py`).

</details>

<details>
<summary><b>Size: INT8</b></summary>
<br>

Per-channel ([details](benchmarks/quantization/results_causal_xs_l32l2_tok50.md)): weight-only
0.7071 and W8A8 0.7072 against bf16 0.7067 for the trial-aligned Cortex-XS, in 3.7 MB instead of
9.8 MB fp32. Not yet repeated on the sliding-window checkpoint. The default forward pass still dequantizes, so it is no faster. A real INT8 GEMM is
available as an opt-in; its GPU speed is measured in the A10 session.

</details>

<details>
<summary><b>Code: what is in each folder</b></summary>
<br>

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

## Word list

| Word | Meaning |
|---|---|
| **Spike** | One short electrical pulse from a brain cell |
| **Motor cortex** | The part of the brain that helps plan and control movement |
| **Decoder** | A program that turns brain activity into a prediction, here hand movement |
| **R²** | The score. 1 is perfect; 0 is no better than always guessing the average |
| **95% interval (CI)** | The range a result stays in when the test reaches are redrawn at random. If it excludes 0, I call the difference real |
| **Parameters** | The numbers a model learns during training. More parameters means a bigger model |
| **Token** | One entry in the model's input: which cell, when, how many spikes |
| **Latents** | The model's fixed set of summary slots |
| **Seed** | The random starting point of a training run |
| **Millisecond (ms)** | One thousandth of a second |
| **p50 / p99** | Half of all answers are faster than p50; 99 out of 100 are faster than p99 |
| **GPU** | A graphics card, which can run neural networks much faster than an ordinary processor (**CPU**) |

## Read more

| If you want | Read |
|---|---|
| Every number in one place | [`BENCHMARKS.md`](BENCHMARKS.md) |
| The full story and the engineering decisions | [`docs/writeup.md`](docs/writeup.md) |
| Every experiment, including the failed ones | [Experiment log](benchmarks/training/experiments/README.md) |
| What happens next | [`ROADMAP.md`](ROADMAP.md) |
| How to run and fix the server | [`docs/runbook.md`](docs/runbook.md) |

## License

MIT
