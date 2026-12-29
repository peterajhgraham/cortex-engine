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
| **What it is** | A neural network that reads brain signals, and a server that runs it live | 2.9 M-parameter spike decoder (summed event embeddings, then three residual GRU blocks) behind a deadline-aware batching scheduler |
| **Accuracy** | Scores **0.918**, where 1 is perfect. That is level with a plain network of the same size, called a GRU, and ahead of the smaller GRU I started from, which scores 0.903 | Causal per-bin val R². Cortex − GRU of equal size: +0.001, 95% CI −0.002 to +0.004. Cortex − small GRU: +0.015, 95% CI +0.011 to +0.019. Cortex − tuned Transformer: +0.018, 95% CI +0.015 to +0.022 |
| **Speed** | A laptop can run it live for **20 people at once**, with 99 out of 100 answers back within 10 milliseconds | `/stream`, 100 requests/s per session sent on a fixed clock, 2 threads of an Apple M4 Pro: p50 5.4 to 5.6 ms, p99 7.7 to 7.9 ms over 3 servers. GPU pending |
| **Tested on** | A public recording of 137 brain cells in a monkey reaching through mazes, and a second one from another day | MC_Maze, 3 seeds, paired bootstrap over 574 val trials. Repeated from scratch on MC_Maze_Large |

![Five hand paths, each with the real path in black and the decoded one in orange. They run from one of the best, 7 mm apart on average, through a typical one at 13 mm, to one of the worst at 24 mm](docs/figures/hand_paths.png)

<sub>Five of the 574 test reaches, picked by where they rank from best to worst so that the bad ones
show too. The black line is where the hand went, and the orange line is where Cortex thought it went
from the electrical signals alone. I gave Cortex the real starting point (the open circle) and never
corrected it after that. In half of the test reaches it ends up within 18 mm of the hand, 0.65 seconds
after the movement starts, and a typical reach covers about 130 mm. Drawn from
[`hand_paths.json`](benchmarks/training/hand_paths.json) by `make figures`.</sub>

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
  <img alt="Flowchart of the model in four steps. 1. List the spikes: which cell, when, how many. 2. Add them up: one summary for every 50 milliseconds. 3. Read in order: oldest to newest, with a running memory. 4. Predict: hand speed and direction." src="docs/figures/flow_model_steps_light.svg" width="100%">
</picture>

The model, which I call Cortex, goes from spikes to a movement in four steps:

1. It lists the spikes. Time is cut into steps of 50 milliseconds, and each cell that fired during a
   step becomes one entry, called a **token**, that says which cell it was, when it fired and how
   many times. Quiet moments make fewer tokens, so they take less work to process.
2. It adds them up. Cortex learns a list of numbers for every cell, and for each step it adds
   together the lists of the cells that fired, counting a cell twice if it fired twice. The last 0.6
   seconds always become 12 summaries this way, however many cells fired.
3. It reads the 12 summaries in order, from the oldest to the newest, while keeping a running memory
   of what came before. It does this three times, and each pass, called a layer, reads what the one
   before it wrote down at every step.
4. It predicts two numbers from the memory at the last step, which are how fast the hand is moving
   sideways and how fast it is moving up or down.

The part that keeps the running memory is called a **GRU**
([Cho et al., 2014](https://arxiv.org/abs/1406.1078)), and it is the same building block as in the
plain networks I compare Cortex with. Cortex did not start out this way. The first version was a
**Perceiver** ([Jaegle et al., 2021](https://arxiv.org/abs/2107.14795)), which makes a fixed number
of summaries, and each one looks over all of the spikes at once and decides how much weight to give
to each. That weighing is called **attention**. The Perceiver lost to a small GRU by 0.006, so I tried 24
changes, and the one that helped the most was replacing the attention with a running memory that
takes in one step at a time. There is no attention left in the version I use now.

I had picked a Perceiver because it does not depend on which cells were recorded, while an ordinary
GRU is built for one fixed set of them. The new version still works with any set of up to 512 cells,
since it only adds together the lists of whichever ones fired. That should help when learning from
many recordings and many animals at once, as an earlier model called POYO does
([Azabou et al., 2023](https://arxiv.org/abs/2310.16046)), but I have not been able to show it here.
I tried it once on a small scale with the first version and it did not help, and I have not run the
larger experiments because they need a graphics card.

### The server

The server loads the trained model, takes in spikes and sends predictions back. When several
requests come in together, it groups them and puts the most urgent ones first, and if one group
fails the others still go through.

It also reports how many requests are arriving, how long each one takes and how hard the machine is
working, so that you can see a problem before the person using it does. To find out where it
breaks, I raised the load step by step until the server could not keep up:

![Response times over 13 minutes: they climb as requests start to queue](docs/figures/grafana_latency.png)

<sub>Response times on an ordinary 4-core processor with Cortex-S, a larger model of the first design.
The dashed line is the 30 ms target I had when I took this picture. It is 10 ms now.</sub>

## Results

### Accuracy

The score is called **R²**. A perfect prediction scores 1, and always guessing the average movement
scores 0. I compared Cortex with its own first version and five other decoders on the same data:

| Decoder | What it is | Size | Score (R²) |
|---|---|---|---|
| **Cortex (this project)** | Adds up the spikes in each time step, then reads the steps in order through three layers of running memory | 2.9 M | **0.918** |
| GRU, as large as Cortex | A plain network that reads the signal step by step and keeps a running memory, trained on as much data as Cortex | 2.9 M | **0.918** |
| GRU, small | The same kind of network with about a sixth of the size, which is the one I started from | 0.5 M | 0.903 |
| Transformer | The general design behind modern chatbots, applied to the same data | 3.2 M | 0.900 |
| Cortex, first version | Uses attention to boil the spikes down to a fixed number of summaries, then predicts from them | 2.4 M | 0.897 |
| Wiener filter | A classic formula with no neural network, long used for this task | — | 0.697 |
| Kalman filter | Another classic formula, which also keeps track of how a hand usually moves | — | 0.612 |

<sub>Size is how many numbers the model learns during training, in millions.</sub>

Cortex is ahead of the small GRU by 0.015, and it stays ahead when I pick the test reaches again at
random and compare the two on those, which I explain under [How I tested it](#how-i-tested-it). It does
not take my design to get there, though. When I made a plain GRU as large as Cortex, gave it as much
training data and tried 16 settings for it, the two scored the same
([log](benchmarks/training/experiments/README.md#a-gru-of-cortexs-size-2026-12-28)). What I can still do
with Cortex and not with a plain GRU is give it recordings of different sets of cells.

I also trained the main networks again from scratch on a second recording, with the same monkey and
task on another day, without changing any settings. Cortex scored 0.909 there, the large GRU 0.908,
and the small GRU 0.900 when it learned from the same amount of data.

The comparison is not perfectly even, because I tried about 41 settings for Cortex, counting both
versions, against 16 for the large GRU, 17 for the small one and 18 for the Transformer.

![Left: scores of Cortex, a GRU of the same size, the small GRU, the Transformer and the first version of Cortex. Right: the difference between Cortex and each of the others, with its 95% range](docs/figures/hero_r2.png)

<sub>On the left, each large dot is a decoder's average score and the small dots are its three
training runs, so further right is better. On the right is how far Cortex is ahead of each decoder
(right of the dashed line) or behind it (left). If the bar does not touch the dashed line, the
difference is unlikely to come from which reaches happened to be in the test. The bar for the GRU of
the same size does touch it, so I count those two as level. Drawn from
[`rate_path_val.json`](benchmarks/training/rate_path_val.json) and
[`size_matched_gru_val.json`](benchmarks/training/size_matched_gru_val.json) by `make figures`.</sub>

An earlier study, POYO, found the opposite order on this recording, with a transformer well ahead of
a GRU ([Azabou et al., 2023](https://arxiv.org/abs/2310.16046)). The size of the time step is enough
to cause that here. They cut the recording into pieces of 5 milliseconds for their GRU and I use 50,
and when I tried their shorter pieces with my small GRU its score fell from 0.901 to 0.876, which put
it behind my Transformer at 0.897. Those three scores come from the reaches I use to choose settings
and not from the test reaches, so they differ a little from the table. The gap in their study was
larger than the one I got, so there may be more to it
([log](benchmarks/training/experiments/README.md#why-poyo-finds-the-opposite-order-2026-12-28-cpu)).

### When electrodes stop working

Electrodes in a real implant fail over time, so I switched some of them off at random, without
training anything again, and scored the same decoders:

| Electrodes switched off | Cortex | GRU, small | Transformer |
|---|---|---|---|
| None | **0.914** | 0.899 | 0.895 |
| 1 in 10 | **0.889** | 0.871 | 0.862 |
| 1 in 5 | **0.846** | 0.829 | 0.799 |
| 3 in 10 | 0.764 | 0.765 | 0.697 |
| Half | 0.475 | **0.527** | 0.366 |

<sub>Average of 20 random picks of electrodes. The top row is a little lower than the table above
because these scores cover the whole recording of each reach and not only the movement. I have not
run this on the large GRU. The spread and the other decoders are in the
[report](benchmarks/training/lost_electrodes.md).</sub>

Cortex holds its lead over the small GRU until about 1 in 5 electrodes are gone. At 3 in 10 the two are
level, and with half of them gone Cortex is clearly behind. I don't know why it loses accuracy faster
at that point, and the next thing I would try is leaving out the signals from randomly chosen cells
while I train it.

### Speed

Speed matters because a late answer makes the cursor lag, and people overshoot when it does. My
target is 99 out of 100 answers within 10 milliseconds, however many people are connected, since a
[system tested with a person with paralysis](https://pmc.ncbi.nlm.nih.gov/articles/PMC11021878/)
takes in new data every 10 milliseconds. My laptop, an Apple M4 Pro without using its graphics card,
does that for 20 people at once, running one of the three trained copies of Cortex behind the score
above. A typical answer at that load takes about 5.5 milliseconds. The small GRU can serve 36 people
in the same test, because it needs about a fifth as many calculations for each answer, so the extra
accuracy of Cortex costs a bit less than half of the people I could serve. I have not timed the large
GRU.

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
**INT8**. That takes Cortex from 11.6 MB to 6.9 MB and changes the score by less than 0.001. I cannot
save much more this way, because the layers that keep the running memory still store their numbers at
the original precision. By default the numbers are converted back before they are used, so the smaller
model takes up less space but does not run any faster.

### What I tried along the way

| What I tried | Did it help? | What happened |
|---|---|---|
| Reading the time steps in order with a running memory, instead of attention | Yes | Together with a few smaller changes it added 0.021, which put Cortex ahead of the small GRU ([log](benchmarks/training/experiments/README.md#where-the-gain-comes-from)) |
| Making a plain GRU as large as Cortex | Yes | It scored the same as Cortex, so the lead over the small GRU does not depend on my design ([log](benchmarks/training/experiments/README.md#a-gru-of-cortexs-size-2026-12-28)) |
| Grouping spikes into steps of 50 milliseconds instead of 5 | Yes | The score went from 0.617 to 0.705 on an earlier test\*, and the other decoders gained too |
| Cutting the recording into ten times as many overlapping pieces, for the same amount of computing | Yes | It added 0.006, which halved the gap the first version had to the small GRU ([report](benchmarks/training/dense_training.md)) |
| A model ten times the size | No | The score dropped from 0.702 to 0.631 on the earlier test\*, which suggests I am limited by the amount of data and not the size of the model |
| Looking back over 1.2 seconds of spikes instead of 0.6 | No | I could not tell the difference apart from luck |
| Hiding some spikes and having the model learn to fill them in first | No | It was no better on this recording |
| Averaging the numbers the model learns over the course of training | No | It was no better |

<sub>Everything below the first two rows was tried on the first version of Cortex.
\* The earlier test scores a single moment per reach, so its scores are lower overall. On it, the
bigger model and the 5 millisecond version were each trained once, while the versions they are
compared with average three runs. Every experiment, including the failed ones, is in the
[experiment log](benchmarks/training/experiments/README.md).</sub>

## How I tested it

The model only sees the past 0.6 seconds of spikes, because a live system would not have the future
either. It learns from about 1,550 reaches, I choose between versions using about 170 others, and
the scores in the accuracy table come from a further 574 that it never learned from.

Training starts from random numbers, which means a single run can get lucky. This is why every
network in the accuracy table was trained three times and scored by its average. For small gaps,
like the one with the small GRU, I also redraw the 574 reaches at random 2,000 times and see how much the
gap moves, and I only count it if the same decoder stays ahead across the middle 95% of those
redraws.

I got two results wrong early on and have since fixed them. In one, the spikes and the hand movement
had slipped out of step by up to 128 seconds, and in the other I had set up the classic formula
badly, which made Cortex look better than it was. The old numbers are still in the
[training results](benchmarks/training/results.md), marked as replaced.

I also used to say that the first version of Cortex beat the Transformer. That comparison was unfair,
because I had tried about 17 settings for Cortex and only one for the Transformer. When I gave the
Transformer 18 settings of its own, its score went from 0.884 to 0.900 and the lead was gone
([log](benchmarks/training/experiments/README.md#tuning-the-transformer-2026-12-24-cpu)). The scores
above use that better Transformer.

The last thing I found was a small leak. The start and end of each reach were rounded to the nearest
5 milliseconds, so about 1 in every 11,000 spikes that Cortex learned from came from a test reach. I
trained Cortex and the small GRU again without them, and Cortex was still ahead, with 0.919 against
0.903 ([check](benchmarks/training/experiments/README.md#closing-the-trial-edges)).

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

<sub>For this recording I loaded a trained copy of the first version of Cortex on a 4-core CPU. You
can record it again with `make demo-gif`.</sub>

To use the trained models or train your own, install [Git LFS](https://git-lfs.com/) first, because
a normal clone does not download the models.

```bash
make checkpoints                    # trained checkpoints (325 MB)
make data                           # download MC_Maze (~690 MB)
make train-cortex SEED=0            # train Cortex
make eval-cortex                    # score Cortex and the baselines at every 5 ms bin
```

`make help` lists the rest, including the tests, the larger models, multi-GPU training, the load
test and the full server stack.

## What comes next

The next step is one rented session on an NVIDIA L4, a graphics card that several cloud companies
rent out by the hour, where I will measure response times, time the code I wrote specifically for
graphics cards and train the largest model of the first design, which has never been trained. The
graphics card numbers I already have come from a different card, the A10, so the new ones will sit
beside them. The commands are in order in
[the roadmap](ROADMAP.md#1-the-l4-session-numbers-that-need-a-gpu). The question after that is whether
Cortex can do something a plain GRU cannot, since the two are level on one recording at a time. I can
train it on cells recorded on different days and in different animals all at once, so that is where I
would look for an advantage. Both of the recordings I have used so far come from the same monkey doing
the same task.

## Technical details

These are for machine learning and systems readers. Click a line to open it.

<details>
<summary><b>Accuracy: every score, its uncertainty, and a second test</b></summary>
<br>

MC_Maze, causal 600 ms windows, 3 seeds, val R². Intervals are paired bootstraps over whole val
trials ([report](benchmarks/training/rate_path_val.md),
[how the design was chosen](benchmarks/training/experiments/README.md#a-rate-path-for-cortex-2026-12-26-cpu)):

| Model | Params | Sliding windows | Every 5 ms bin | Cortex − model, every bin |
|---|---|---|---|---|
| **Cortex** (`make train-cortex`) | 2.9 M | **0.914** | **0.918** | reference |
| GRU, plain, 3 layers of 425 (16 settings) | 2.9 M | 0.913 | **0.918** | +0.001 [−0.002, +0.004] |
| GRU, small, one-way, on Cortex's training recipe | 0.5 M | 0.907 | 0.912 | +0.006 [+0.004, +0.009] |
| GRU, small (17 settings tried, first recipe kept) | 0.5 M | 0.899 | 0.903 | +0.015 [+0.011, +0.019] |
| Transformer, tuned (18 settings) | 3.2 M | 0.895 | 0.900 | +0.018 [+0.015, +0.022] |
| Cortex, first version (`make train-sliding`) | 2.4 M | 0.892 | 0.897 | +0.021 [+0.017, +0.025] |
| Transformer, first recipe | 3.2 M | 0.878 | 0.884 | +0.035 [+0.031, +0.038] |
| Wiener filter, 12×50 ms history | — | 0.572 | 0.697 | +0.222 [+0.211, +0.232] |
| Kalman filter (18 settings) | — | 0.471 | 0.612 | +0.306 [+0.295, +0.318] |

The GRU rows of 2.9 M and on Cortex's recipe are from a [separate report](benchmarks/training/experiments/README.md#a-gru-of-cortexs-size-2026-12-28),
the [Kalman filter](benchmarks/training/kalman_val.md) from another, on the same trials and resamples.

"Sliding windows" scores the velocity at the end of a window placed every 50 ms through each
trial. "Every 5 ms bin" scores each bin from 250 ms before movement onset to 450 ms after, and
is the score quoted above. Neither is the NLB leaderboard metric, which decodes acausally with a
100 ms lag.

**Second recording** (MC_Maze_Large, 122 units, 125 val trials, every bin, trained from scratch with
no setting changed; [log](benchmarks/training/experiments/README.md#val-on-mc_maze_large-scored-once-2026-12-26)):
Cortex 0.909, plain GRU of its size 0.908, small GRU with Cortex's 1.536 M training samples 0.900, tuned
Transformer 0.887, small GRU with its own recipe 0.882, first version of Cortex 0.865. Cortex − GRU of
its size is +0.001 [−0.009, +0.013], and Cortex − small GRU at equal samples +0.009 [+0.002, +0.018].

**Lost electrodes** (sliding windows, whole electrodes silenced, 20 draws of the 80;
[report](benchmarks/training/lost_electrodes.md)): Cortex − small GRU is +0.018 [+0.009, +0.026] at 20%
silent, −0.001 [−0.011, +0.010] at 30% and −0.052 [−0.077, −0.027] at 50%.

**One target per trial** (velocity at movement onset, 574 targets, first version of Cortex;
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
  <img alt="Flowchart of the layers. Spike events (neuron_id, time_bin, value), then the rate path (one learned vector per neuron, times its count, summed in every 50 ms bin, plus a position vector) giving 12 steps, then three recurrent blocks (LayerNorm, one-way GRU, LayerNorm, MLP, with residuals) giving 12 steps, then the readout (LayerNorm and one linear layer on the last step) giving velocity x and y." src="docs/figures/flow_model_layers_light.svg" width="100%">
</picture>

The rate path is the GRU baseline's linear input layer computed from events, plus a learned vector for
each of the 12 positions, so it needs no fixed list of neurons (up to 512). In training every step
that falls in a training trial and has a recorded velocity is a target, and in use only the last one
is read. One window costs 66 MFLOPs against 181 for the first version. No state is carried
between windows, so every answer runs its whole 600 ms window again.

The first version (tokenizer, cross-attention into 32 latents, two self-attention blocks) is still in
the code and still the default configuration, and the larger Cortex-S and Cortex-M use it. The Triton
kernels and most of the engineering in [`docs/writeup.md`](docs/writeup.md) were built around it.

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

Warm-up discarded ([details](benchmarks/serving/results.md)). The first four rows send requests at a
live pace on a fixed clock. The throughput rows keep the server saturated. The first version of Cortex
held 18 sessions in the same test, and 19 when I ran it again on the day I measured the new one, so
the two are about equally fast:

| Hardware | Model | Measurement | Result |
|---|---|---|---|
| Apple M4 Pro, 2 threads | Cortex, scored above | 20 sessions at 100 requests/s each, `/stream` p50 / p99 | 5.4–5.6 / 7.7–7.9 ms |
| Apple M4 Pro, 2 threads | Same | 20 sessions sending at the same instant | 8.7 / 9.1–9.2 ms |
| Apple M4 Pro, 2 threads | Same | 1 session | 5.0 / 6.6–6.9 ms |
| Apple M4 Pro, 2 threads | GRU, small, behind the same server | 36 sessions at 100 requests/s each | 4.2–4.6 / 6.0–7.0 ms |
| 4-core CPU | Cortex-XS, first version | Throughput, naive batch 1 → scheduler, 8 clients | 160 → 184 req/s (1.15×) |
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

I wrote these for the first version of Cortex. The new one has no tokenizer or attention, so it uses
none of them. NVIDIA A10, against the baseline the first version actually runs
([details](benchmarks/kernels/results.md)):

| Kernel | Result at serving shapes | Used by model |
|---|---|---|
| Fused tokenizer | 0.64–0.79× (slower) at batch ≤ 4, 2.5–7.9× at batch ≥ 16 | opt-in, first version only |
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

Per-channel, sliding val R² ([details](benchmarks/quantization/results_rate_path.md)): 0.9136
weight-only and 0.9134 for W8A8, simulated or as a real int8 GEMM, against bf16 0.9137, in 6.9 MB instead
of 11.6 MB fp32.
Only the linear layers convert, which hold 54% of the parameters, and the GRU layers stay in fp32.
The first version of Cortex, which has none, went from 9.8 MB to 3.7 MB with 0.7071 and 0.7072 against
0.7067 on the trial-aligned test
([details](benchmarks/quantization/results_causal_xs_l32l2_tok50.md)). The default forward pass still
dequantizes, so it is no faster. The real GEMM is an opt-in, and its GPU speed will be measured in the
L4 session.

</details>

<details>
<summary><b>Code: what is in each folder</b></summary>
<br>

```
cortex/
  models/        rate path, recurrent and attention blocks, tokenizer, cortex (XS/S/M)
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
| **GRU** | A network that reads a signal step by step and keeps a running memory |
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
