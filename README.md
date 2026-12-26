# Cortex-Engine

Cortex-Engine reads the electrical activity of brain cells and predicts how a hand is moving. It
includes the neural network that makes the prediction, the server that runs it live, and all of
the testing I did to find out how well both of them work.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/flow_overview_dark.svg">
  <img alt="Flowchart. Brain cells fire and electrodes record them. Cortex-Engine reads the last 0.6 seconds. It predicts how fast the hand moves, and which way. That prediction could drive a cursor or a robotic arm, which is outside this project." src="docs/figures/flow_overview_light.svg" width="100%">
</picture>

If a term is new to you, there is a [word list](#word-list) near the bottom. If you already work in
ML, the right side of this table is the short version and the full numbers are under
[Technical details](#technical-details).

| | In plain words | For machine learning readers |
|---|---|---|
| **What it is** | A neural network that reads brain signals, and a server that runs it live | 2.4 M-parameter Perceiver-style spike decoder behind a deadline-aware batching scheduler |
| **Accuracy** | Scores **0.897**, where 1 is perfect. The best decoder I tested, a smaller network called a GRU, scores 0.903 | Causal per-bin val R². Cortex − GRU: −0.006, 95% CI −0.010 to −0.002. Cortex − tuned Transformer: −0.003, 95% CI −0.006 to +0.001 |
| **Speed** | A laptop can run it live for **18 people at once**, with 99 out of 100 answers back within 10 milliseconds | `/stream`, 100 requests/s per session sent on a fixed clock, 2 threads of an Apple M4 Pro: p50 5.4 to 5.5 ms, p99 7.7 to 8.2 ms over 3 servers. GPU pending |
| **Tested on** | A public recording of 137 brain cells in a monkey reaching through mazes | MC_Maze, 3 seeds, paired bootstrap over 574 val trials |

## The problem

When you reach for a cup, cells in a part of your brain called the **motor cortex** send out tiny
electrical pulses called **spikes**. One cell on its own does not tell you much, but if you record
a hundred or so of them at once, the way the whole group changes over time shows where the hand is
going ([Churchland et al., 2012](https://doi.org/10.1038/nature11129)). A program that turns those
spikes into a predicted movement is called a **decoder**, and decoders are what allow a person with
paralysis to move a cursor or a robotic arm by thinking about the movement.

I worked on this kind of technology during my senior year at Brown, as a product manager on
Neuralace, a brain-computer interface at Blackrock Neurotech, while writing my honors thesis on
detecting brain waves in EEG recordings. I built Cortex-Engine to work through the decoding problem
end to end.

Decoding is hard for two reasons. It has to be fast, because if the prediction comes late the cursor
lags behind what the person meant to do. The spikes also arrive one at a time, at irregular moments,
from whichever cells the electrodes happened to pick up that day, so there is no neat table of
numbers to hand to a network.

To test on real data I used MC_Maze, a public recording of 137 motor cortex cells in a monkey
reaching through on-screen mazes, which comes from the
[Neural Latents Benchmark](https://neurallatents.github.io/)
([Pei et al., 2021](https://arxiv.org/abs/2109.04463)).

## How it works

### The model

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/flow_model_steps_dark.svg">
  <img alt="Flowchart of the model in four steps. 1. List the spikes: which cell, when, how many. 2. Summarize: 32 slots each collect what matters. 3. Combine: the slots share what they found, twice. 4. Predict: hand speed and direction." src="docs/figures/flow_model_steps_light.svg" width="100%">
</picture>

The model, which I call Cortex, goes from spikes to a movement in four steps:

1. It lists the spikes. Time is cut into steps of 50 milliseconds, and each cell that fired during a
   step becomes one entry, called a **token**, that says which cell it was, when it fired and how
   many times. Quiet moments make fewer tokens, so they take less work to process.
2. It summarizes them. The number of tokens changes from one moment to the next, so Cortex has 32
   fixed slots, called **latents**, and each one looks over all of the tokens and collects what
   matters.
3. It combines the summaries by having the slots exchange information with each other, in two rounds.
4. It predicts two numbers from the result, which are how fast the hand is moving sideways and how
   fast it is moving up or down.

This design is called a **Perceiver** ([Jaegle et al., 2021](https://arxiv.org/abs/2107.14795)). I
chose it because the summary stays the same size no matter how many cells were recorded, while a
GRU is built for one fixed set of cells. That should give a Perceiver the edge when it learns from
many recordings and many animals at once, as an earlier model called POYO does
([Azabou et al., 2023](https://arxiv.org/abs/2310.16046)). I have not been able to show
that here, since my first small attempt with several recordings did not help and I have not run the
larger ones, which need a graphics card.

### The server

The server loads the trained model, takes in spikes and sends predictions back. When several
requests come in together, it groups them and puts the most urgent ones first, and if one group
fails the others still go through.

It also reports how many requests are arriving, how long each one takes and how hard the machine is
working, so that you can see a problem before the person using it does. To find out where it
breaks, I raised the load step by step until the server could not keep up:

![Response times over 13 minutes: they climb as requests start to queue](docs/figures/grafana_latency.png)

<sub>Response times on an ordinary 4-core processor with Cortex-S, a larger version of the model.
The dashed line is the 30 ms target I had when I took this picture. It is 10 ms now.</sub>

## Results

### Accuracy

The score is called **R²**. A perfect prediction scores 1, and always guessing the average movement
scores 0. I compared Cortex with three other decoders on the same data:

| Decoder | What it is | Size | Score (R²) |
|---|---|---|---|
| GRU | A small network that reads the signal step by step and keeps a running memory | 0.5 M | **0.903** |
| Transformer | The general design behind modern chatbots, applied to the same data | 3.2 M | 0.900 |
| **Cortex (this project)** | Boils the spikes down to a short summary, then predicts from it | 2.4 M | **0.897** |
| Wiener filter | A classic formula with no neural network, long used for this task | — | 0.697 |

<sub>Size is how many numbers the model learns during training, in millions.</sub>

Cortex beats the classic formula by a wide margin, but it does not beat the GRU, which is ahead by
0.006 at about a fifth of the size. That gap is small, but the GRU stays ahead when I redraw the
test reaches at random, which I explain under [How I tested it](#how-i-tested-it). The Transformer
is ahead by 0.003, and there the lead changes hands between redraws, so I count the two as level.
All three networks got a similar amount of tuning, about 17 settings each, and for the GRU none of
those was clearly better than the version I started with.

![Left: scores of Cortex, the GRU and the Transformer. Right: the difference between Cortex and each of them, with its 95% range](docs/figures/hero_r2.png)

<sub>On the left, each large dot is a decoder's average score and the small dots are its three
training runs, so further right is better. On the right is how far Cortex is ahead of each decoder
(right of the dashed line) or behind it (left). If the bar does not touch the dashed line, the
difference is unlikely to come from which reaches happened to be in the test. Drawn from
[`tuned_transformer_val.json`](benchmarks/training/tuned_transformer_val.json) by `make figures`.</sub>

### Speed

Speed matters because a late answer makes the cursor lag, and people overshoot when it does. My
target is 99 out of 100 answers within 10 milliseconds, however many people are connected, since a
[system tested with a person with paralysis](https://pmc.ncbi.nlm.nih.gov/articles/PMC11021878/)
takes in new data every 10 milliseconds. My laptop, an Apple M4 Pro without using its graphics card,
does that for 18 people at once, running one of the three trained copies of Cortex behind the score
above. A typical answer at that load takes 5.4 milliseconds.

To measure it I replay real recordings to the server the way they would arrive live, with a new
request from every person each 10 milliseconds whether or not the last answer has come back. My
earlier test waited for each answer before asking again, so whenever the server froze the test
stopped asking and hid the problem. The new one showed the server freezing for 24 milliseconds at a
time, about four times a second, while Python cleaned up its memory. Fixing that, and reading each
request once instead of twice, took the slowest 1 in 100 answers from 30 milliseconds to 3 with 8
people connected.

I have not measured these response times on a graphics card yet. An earlier number from one is
withdrawn, because that test skipped part of the server.

I also tried making the model smaller by storing its numbers in 8 bits each, which is called
**INT8**. That took it from 9.8 MB to 3.7 MB without losing accuracy, although I measured this on an
earlier version of Cortex of the same size and have not repeated it on the one scored above. By
default the numbers are converted back before they are used, so the smaller model takes up less space
but does not run any faster.

### What I tried along the way

| What I tried | Did it help? | What happened |
|---|---|---|
| Grouping spikes into steps of 50 milliseconds instead of 5 | Yes | The score went from 0.617 to 0.705 on an earlier test\*, and the other decoders gained too |
| Cutting the recording into ten times as many overlapping pieces, for the same amount of computing | Yes | It added 0.006, which halved the gap to the GRU ([report](benchmarks/training/dense_training.md)) |
| A model ten times the size | No | The score dropped from 0.702 to 0.631 on the earlier test\*, which suggests I am limited by the amount of data and not the size of the model |
| Looking back over 1.2 seconds of spikes instead of 0.6 | No | I could not tell the difference apart from luck |
| Hiding some spikes and having the model learn to fill them in first | No | It was no better on this recording |
| Averaging the numbers the model learns over the course of training | No | It was no better |

<sub>\* The earlier test scores a single moment per reach, so its scores are lower overall. On it, the
bigger model and the 5 millisecond version were each trained once, while the versions they are
compared with average three runs. Every experiment, including the failed ones, is in the
[experiment log](benchmarks/training/experiments/README.md).</sub>

## How I tested it

The model only sees the past 0.6 seconds of spikes, because a live system would not have the future
either. It learns from about 1,550 reaches, I choose between versions using about 170 others, and
the scores in the accuracy table come from a further 574 that it never learned from.

Training starts from random numbers, which means a single run can get lucky. This is why every
network in the accuracy table was trained three times and scored by its average. For small gaps,
like the one with the GRU, I also redraw the 574 reaches at random 2,000 times and see how much the
gap moves, and I only count it if the same decoder stays ahead across the middle 95% of those
redraws.

I got two results wrong early on and have since fixed them. In one, the spikes and the hand movement
had slipped out of step by up to 128 seconds, and in the other I had set up the classic formula
badly, which made Cortex look better than it was. The old numbers are still in the
[training results](benchmarks/training/results.md), marked as replaced.

I also used to say that Cortex beat the Transformer. That comparison was unfair, because I had tried
about 17 settings for Cortex and only one for the Transformer. When I gave the Transformer 18
settings of its own, its score went from 0.884 to 0.900 and the lead was gone
([log](benchmarks/training/experiments/README.md#tuning-the-transformer-2026-12-24-cpu)).

## Try it

You need Python 3.12, and you do not need a graphics card.

```bash
pip install -c constraints.txt -e ".[dev,train]"   # install
make demo                                          # start the server and send it spikes
```

The demo sends spikes to the server and prints the hand velocity that comes back, along with how
long each step took. The spikes are made up and the model is untrained, so it shows you how a
request moves through the system and not a real prediction.

![The demo in a terminal: the server starts, receives spikes and returns hand velocity](docs/figures/demo.gif)

<sub>For this recording I loaded a trained copy of Cortex-XS, the 2.4 M version of the model, on a
4-core CPU. You can record it again with `make demo-gif`.</sub>

To use the trained models or train your own, install [Git LFS](https://git-lfs.com/) first, because
a normal clone does not download the models.

```bash
make checkpoints                    # trained checkpoints (284 MB)
make data                           # download MC_Maze (~690 MB)
make train-sliding SEED=0           # train Cortex-XS, continuous-decoding recipe
make eval-tuned-transformer         # score Cortex and the baselines at every 5 ms bin
```

`make help` lists the rest, including the tests, the larger models, multi-GPU training, the load
test and the full server stack.

## What comes next

The next step is one rented session on an NVIDIA L4, a graphics card that several cloud companies
rent out by the hour, where I will measure response times, time the code I wrote specifically for
graphics cards and train the largest model for the first time. The graphics card numbers I already
have come from a different card, the A10, so the new ones will sit beside them. The commands are in
order in [the roadmap](ROADMAP.md#1-the-l4-session-numbers-that-need-a-gpu). The open question after
that is whether learning from many recordings would let Cortex pass the GRU, since on one recording
the GRU is still the better decoder.

## Technical details

These are for machine learning and systems readers. Click a line to open it.

<details>
<summary><b>Accuracy: every score, its uncertainty, and a second test</b></summary>
<br>

MC_Maze, causal 600 ms windows, 3 seeds, val R². Intervals are paired bootstraps over whole val
trials ([per-bin report](benchmarks/training/tuned_transformer_val.md),
[sliding-window report](benchmarks/training/sliding_window.md)):

| Model | Params | Sliding windows | Every 5 ms bin | Cortex − model, every bin |
|---|---|---|---|---|
| **Cortex-XS** (`make train-sliding`) | 2.4 M | 0.892 | **0.897** | reference |
| GRU (17 settings tried, first recipe kept) | 0.5 M | **0.899** | **0.903** | −0.006 [−0.010, −0.002] |
| Transformer, tuned (18 settings) | 3.2 M | 0.895 | 0.900 | −0.003 [−0.006, +0.001] |
| Transformer, first recipe | 3.2 M | 0.878 | 0.884 | +0.014 [+0.010, +0.017] |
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

Warm-up discarded ([details](benchmarks/serving/results.md)). The first three rows send requests at a
live pace on a fixed clock. The throughput rows keep the server saturated:

| Hardware | Model | Measurement | Result |
|---|---|---|---|
| Apple M4 Pro, 2 threads | Cortex-XS, scored above | 18 sessions at 100 requests/s each, `/stream` p50 / p99 | 5.4–5.5 / 7.7–8.2 ms |
| Apple M4 Pro, 2 threads | Same | 18 sessions sending at the same instant | 8.4–8.5 / 9.3–9.4 ms |
| Apple M4 Pro, 2 threads | Same | 1 session | 4.8 / 6.2–6.8 ms |
| 4-core CPU | Cortex-XS | Throughput, naive batch 1 → scheduler, 8 clients | 160 → 184 req/s (1.15×) |
| 4-core CPU | Cortex-S | Same | 27 → 32 req/s (1.16×) |
| NVIDIA L4 | Cortex-XS and Cortex-S | Sessions served with p99 under 10 ms | pending |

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
(`scripts/grafana_screenshots.py` drives the traffic and takes them). The GPU panels are empty
because this ran on a CPU, and the L4 session will check the measurements behind them.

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
references (`tests/unit/test_kernel_*.py`). I will time them again on an NVIDIA L4, and since that
is a different card, those results will sit beside the A10 ones above and not replace them.

</details>

<details>
<summary><b>Size: INT8</b></summary>
<br>

Per-channel ([details](benchmarks/quantization/results_causal_xs_l32l2_tok50.md)): weight-only
0.7071 and W8A8 0.7072 against bf16 0.7067 for the trial-aligned Cortex-XS, in 3.7 MB instead of
9.8 MB fp32. I have not repeated this on the sliding-window checkpoint. The default forward pass
still dequantizes, so it is no faster. A real INT8 GEMM is available as an opt-in, and its GPU
speed will be measured in the L4 session.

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
