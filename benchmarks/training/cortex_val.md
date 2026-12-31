# Every decoder on MC_Maze val

Measured 2026-12-31 00:54 EST on **cpu (Apple M4 Pro, 3 threads)** (torch 2.16.0, 3 threads) from the committed
checkpoints by `scripts/eval_cortex.py scores`; raw numbers in `cortex_val.json`. Causal 600 ms
windows, 574 val trials, mean of 3 seeds. "Sliding" scores a window every 50 ms of each trial, "per bin"
all 140 bins of 5 ms around movement onset. Intervals are 95% from 2,000 resamples of whole val trials, the same
for every row; they do not cover the training seeds. The row "GRU of Cortex's size, without the new training" is copied from
[`beat_gru_val.json`](beat_gru_val.json), which used these trials and resamples, because its weights are not in the repository.

"The new training" hides 30% of the neurons from every training window, first trains for 24,000 steps on four earlier days of
the same monkey, and then for 24,000 on this recording, twice as many as before ([how it was chosen](experiments/README.md#beating-a-gru-of-cortexs-size-2026-12-29)).
Only the first two networks have it.

| Decoder | Sliding R² | Per-bin R² | Per-bin seeds | Cortex − decoder, sliding | Cortex − decoder, per bin |
|---|---|---|---|---|---|
| GRU of Cortex's size, trained the same way | 0.9269 | 0.9294 | 0.9287, 0.9307, 0.9289 | -0.002 [-0.004, +0.000] | -0.001 [-0.003, +0.001] |
| Cortex | 0.9252 | 0.9286 | 0.9283, 0.9289, 0.9284 | — | — |
| Cortex, without the new training | 0.9136 | 0.9184 | 0.9185, 0.9177, 0.9189 | +0.012 [+0.009, +0.015] | +0.010 [+0.007, +0.013] |
| GRU of Cortex's size, without the new training | 0.9131 | 0.9176 | 0.9182, 0.9180, 0.9168 | +0.012 [+0.009, +0.015] | +0.011 [+0.008, +0.014] |
| GRU, small | 0.8990 | 0.9034 | 0.9021, 0.9055, 0.9027 | +0.026 [+0.022, +0.031] | +0.025 [+0.021, +0.029] |
| Transformer | 0.8951 | 0.9000 | 0.9008, 0.8989, 0.9003 | +0.030 [+0.026, +0.034] | +0.029 [+0.025, +0.033] |
| Cortex, first version | 0.8916 | 0.8975 | 0.8960, 0.8992, 0.8973 | +0.034 [+0.029, +0.038] | +0.031 [+0.027, +0.035] |
| Wiener filter | 0.5724 | 0.6967 | 0.6967 | +0.353 [+0.342, +0.365] | +0.232 [+0.221, +0.243] |
| Kalman filter | 0.4712 | 0.6123 | 0.6123 | +0.454 [+0.441, +0.467] | +0.316 [+0.305, +0.328] |
