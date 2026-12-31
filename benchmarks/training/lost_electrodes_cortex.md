# Lost electrodes, with the current Cortex

Measured 2026-12-31 01:36 EST on **mps (Apple M4 Pro, 4 threads)** (torch 2.16.0) by `scripts/eval_cortex.py electrodes`; raw numbers in
`lost_electrodes_cortex.json`. Whole electrodes go silent, and no model is retrained or told. 20 random orders of the
electrodes, the ones of [the first report](lost_electrodes.md), whose R² the last three decoders reproduce on every order. Sliding windows,
33,650 of them in 574 val trials, 3 seeds.

The first two decoders were trained with 30% of the neurons hidden from every window. The others were not.

## Val R², mean of draws and seeds, by share of electrodes silent

| Decoder | 0% | 5% | 10% | 20% | 30% | 50% |
|---|---|---|---|---|---|---|
| Cortex | 0.925 | 0.922 | 0.918 | 0.906 | 0.881 | 0.660 |
| GRU of Cortex's size, trained the same way | 0.927 | 0.924 | 0.920 | 0.910 | 0.890 | 0.694 |
| Cortex, without the new training | 0.914 | 0.903 | 0.889 | 0.846 | 0.764 | 0.475 |
| GRU, small | 0.899 | 0.887 | 0.871 | 0.829 | 0.765 | 0.527 |
| Transformer | 0.895 | 0.882 | 0.862 | 0.799 | 0.697 | 0.366 |

Lowest of the 20 orders:

| Decoder | 0% | 5% | 10% | 20% | 30% | 50% |
|---|---|---|---|---|---|---|
| Cortex | 0.925 | 0.919 | 0.910 | 0.888 | 0.831 | 0.062 |
| GRU of Cortex's size, trained the same way | 0.927 | 0.922 | 0.916 | 0.898 | 0.845 | 0.070 |
| Cortex, without the new training | 0.914 | 0.888 | 0.853 | 0.764 | 0.587 | 0.031 |
| GRU, small | 0.899 | 0.866 | 0.836 | 0.708 | 0.613 | 0.053 |
| Transformer | 0.895 | 0.853 | 0.827 | 0.681 | 0.489 | 0.010 |

## Cortex − decoder

95% intervals from 2,000 resamples of whole trials and, independently, of the orders. They do not cover the training seeds.

| Decoder | 0% | 5% | 10% | 20% | 30% | 50% |
|---|---|---|---|---|---|---|
| GRU of Cortex's size, trained the same way | -0.002 [-0.004, +0.000] | -0.002 [-0.004, -0.000] | -0.003 [-0.005, -0.001] | -0.005 [-0.007, -0.002] | -0.009 [-0.012, -0.006] | -0.034 [-0.045, -0.024] |
| Cortex, without the new training | +0.012 [+0.009, +0.015] | +0.019 [+0.015, +0.023] | +0.029 [+0.023, +0.035] | +0.060 [+0.048, +0.072] | +0.117 [+0.096, +0.139] | +0.184 [+0.155, +0.213] |
| GRU, small | +0.026 [+0.022, +0.031] | +0.035 [+0.030, +0.041] | +0.047 [+0.040, +0.055] | +0.077 [+0.062, +0.094] | +0.116 [+0.096, +0.139] | +0.133 [+0.101, +0.168] |
| Transformer | +0.030 [+0.026, +0.034] | +0.041 [+0.035, +0.046] | +0.056 [+0.047, +0.065] | +0.107 [+0.087, +0.128] | +0.184 [+0.154, +0.216] | +0.294 [+0.250, +0.333] |
