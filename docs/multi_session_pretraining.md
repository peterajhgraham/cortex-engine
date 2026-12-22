# Multi-session pretraining: design

Status: **Tier A implemented and run on CPU, no gain** (see [Tier A
results](#tier-a-results-2026-12)); Tiers B and C not started (they need a GPU and
download approval). ROADMAP item 2 ("Multi-session data") points here. Sections 1–5
are the design as written before the run; §6 marks what was built.

## Why

On MC_Maze alone, masked-spike pretraining trains (loss 1.00 → ~0.85) but does not
help decoding: pretrain + fine-tune scored 0.699 val R² against 0.710 for the plain
run with the same seed, and the auxiliary-loss variant was unstable across seeds
([experiment log](../benchmarks/training/experiments/README.md)). One 137-neuron
recording is little data for self-supervision, and a GRU with a fixed 137-wide input
can already use all of it.

What the Perceiver can do and a GRU cannot is take any number of sessions with
different neuron sets: each spike is a `(neuron, time, value)` token, and the latent
array has a fixed size whatever the neuron count. This design tests whether that
pays off. It asks one question:

> Does pretraining on other sessions raise Cortex-XS above its from-scratch
> 0.705 ± 0.019 val R² on MC_Maze, under the unchanged causal protocol, and by
> how much when MC_Maze training data is scarce?

A "no" is an acceptable answer and gets reported the same way.

## 1. Data survey

Every number in the first table was read from the NWB files on DANDI on 2026-11-30
over HTTP range requests (units, trials and behavior groups only, no full download).
"Units" counts all units; "held-in" is what the repo uses (NLB's held-out neurons are
never loaded). The spikes/unit/s column is a rough rate: total spikes ÷ units ÷
span of the trials table. It only sets the token-count estimates in §5.

### NLB datasets (sorted units, NLB train/val/test splits)

| Dandiset | Session | Subject, area | Recorded | Units (held-in) | Trials in train file | Kinematics | File size | ~Hz/unit |
|---|---|---|---|---|---|---|---|---|
| 000128 MC_Maze | full | Jenkins, M1+PMd | 2009-09-25 | 182 (137) | 2,295 (1,721 train / 574 val); test file: 574 | `hand_vel`, `hand_pos` | 691 MB + 3 MB test | 2.9 |
| 000138 MC_Maze_Large | large | Jenkins, M1+PMd | 2009-10-06 | 162 (122) | 500 (375 / 125) | `hand_vel` | 149 MB | 3.8 |
| 000139 MC_Maze_Medium | medium | Jenkins, M1+PMd | 2009-09-29 | 152 (114) | 250 (188 / 62) | `hand_vel` | 77 MB | 3.1 |
| 000140 MC_Maze_Small | small | Jenkins, M1+PMd | 2009-09-28 | 142 (107) | 100 (75 / 25) | `hand_vel` | 29 MB | 3.2 |
| 000129 MC_RTT | 20170202_02 | Indy, M1 | 2017-02-02 | 130 (98) | 1,080 (810 / 270), continuous task, no `move_onset_time` | `finger_vel` | 50 MB | 4.0 |
| 000127 Area2_Bump | 20171207 | Han, **S1 area 2** | 2017-12-07 | 65 (49) | 826 (272 / 92 / 462 `none`) | `hand_vel`, joints, muscles, force | 1.82 GB | 7.0 |
| 000130 DMFC_RSG | | Haydn, DMFC | | | | none (timing task) | | |

MC_Maze L/M/S are three separate recording days, not subsets of MC_Maze: their
`session_start_time` differs from MC_Maze's, and their trial counts are their own.

### Non-NLB datasets with spikes and hand or cursor kinematics

| Dandiset | Contents (measured on the files listed) | Size | Fit |
|---|---|---|---|
| **000070** Churchland et al., "Neural population dynamics during reaching" | Jenkins 2009-09-12, -16, -18, -23 and Nitschke 2010-08/09 (6 days). Same maze task and Utah arrays as MC_Maze. **192 units = one per electrode (threshold crossings, not sorted)**, 45–90 M spikes per session (~22–27 Hz/channel), 1,588–3,038 trials. Hand **position** only (`Position/Hand`, 1 kHz): velocity has to be differentiated. | 50 GB as files (2.6–7.3 GB each, mostly an `ecephys` module); the units table + hand position is ~0.5–0.9 GB per session | Best match to MC_Maze. Needs a range-read loader. |
| **000688** Perich, Miller et al., "Long-term recordings … during reaching" | 111 sessions, monkeys C (68), M (28), T (12), J (3); center-out (CO) and random-target (RT). Sorted units (T: threshold crossings), 38–165 per session (sampled 7 files). `Velocity`, `Position`, `Acceleration` of the cursor. | 13.2 GB total, 3–150 MB per file | Many sessions and subjects; the corpus POYO pretrained on. |
| 001055–001058 NeuroTask | Repackaging of public motor datasets as **pre-binned** spike counts, several sessions stacked per file, units padded to a common width | 0.1–2.5 GB | Skip: fixed bin width, and it duplicates sources above (duplicates make the leakage audit harder). |
| 000941 / 001209 FALCON M1 | Reach-to-grasp, M1 threshold crossings, **EMG** targets | 0.2–0.3 GB | Later: no hand velocity. |
| 001201 LINK | 312 days of one monkey's 96-ch M1, **finger** positions, threshold crossings + spiking-band power | 12.6 GB | Later: different effector. |
| O'Doherty Indy/Loco (Zenodo, not DANDI) | ~47 random-target sessions; MC_RTT is one of them (Indy 2017-02-02) | ~ tens of GB | Out of scope here; if added, drop the MC_RTT day. |

### What this means

- **Same subject, same arrays, nearby days.** The four Jenkins days in 000070 are 2–13
  days before MC_Maze, and MC_Maze_S/M/L are 3–11 days after it. Many electrodes will
  record the same neurons. That is real cross-session transfer, not leakage (different
  days, different trials), but it is the easy case. §3 adds an arm without any Jenkins
  data so the result is not read as general cross-subject transfer.
- **Sorted units vs threshold crossings.** MC_Maze has 182 sorted units on 87 of
  192 electrodes; 000070 has 192 multi-unit channels at ~8× the rate. A unit embedding
  cannot be shared between the two even on the same electrode. §2 gives each source its
  own rows plus a session vector.
- **No in-repo session duplicates MC_Maze.** Checked by `session_start_time` against
  2009-09-25 for every candidate above. The NeuroTask and Zenodo repackagings are
  excluded so this check stays possible.

## 2. Per-session neuron embeddings

### Today

`SpikeTokenizer` sums three tables: `neuron_emb[unit] + time_emb[bin] + value_emb[count]`.
`max_neurons = 512` is a constant in `CortexConfig`, and `load_sessions` already gives
each session a contiguous `neuron_id_offset`. Only MC_Maze has ever filled it (rows
0–136).

### Proposal

**Unit registry.** One row per `(dandiset, asset_id, unit_id)`, assigned in a fixed
order (sorted by dandiset, then asset path, then unit id) and stored as a JSON
manifest. `max_neurons` comes from the registry, not a constant. The registry is saved
into the checkpoint next to the config, so a checkpoint always knows which unit a row
means. Fine-tuning on a new session appends rows; it never renumbers.

Size: Tier A (§3) is 627 held-in units (578 without Area2_Bump); with Tier B ~2,550; with all of 000688 about
10 k. At `hidden_dim=256` that is 2.6 M parameters at the top end, half of Cortex-XS.
That is acceptable because only the rows of units in a batch get gradients, but it
means the optimizer should not apply weight decay to rows that are absent from a
batch (AdamW's decoupled decay would shrink them every step). Use no weight decay on
the neuron table, or sparse updates.

**Session embedding.** Add a fourth table, `session_emb[session]`, summed into every
token of that session:

```
token = neuron_emb[unit] + session_emb[session(unit)] + time_emb[bin] + value_emb[count]
```

Within one session this is only a reparameterisation: `session_emb` could be folded
into each unit's row. It earns its place in three ways:

1. A brand-new session's units start from a shared, learned offset (its session
   vector initialised to the mean of same-source sessions) rather than from noise.
2. It carries per-recording facts that every unit shares: sorted vs threshold
   crossings, firing-rate scale, array drift. A separate small `source_emb`
   (sorted / threshold crossing) is the same idea one level up; start without it and
   add it only if the session vectors cluster by source anyway.
3. It gives the latents a cue for which session they are reading, so one behavior
   head can serve sessions whose kinematics have different scales.

**Serving stays unchanged.** At export, fold `session_emb` into the neuron table
(`neuron_emb[u] += session_emb[session(u)]`) and drop the session table. The fused
Triton tokenizer keeps its three-table signature, and the serving schema's check
`neuron_id < max_neurons` still holds.

**Adapting to a new session (fine-tuning on MC_Maze).** MC_Maze's 137 units are new
rows unless MC_Maze was in the pretraining mix. Two stages, following POYO's unit
identification:

1. *Unit identification.* Freeze everything except the new neuron rows and the new
   session vector. Train them with the masked-spike loss on MC_Maze **train-split**
   windows (no labels needed). This puts the new units into the existing latent space
   before the behavior loss can move the encoder.
2. *Fine-tune.* Unfreeze and train with the behavior loss as today, with the same
   holdout selection.

Ablations: skip stage 1 (random init); freeze the encoder in stage 2 and train only
the embeddings and the behavior head ("frozen probe", which tests the representation
directly).

**Electrode-anchored initialisation (ablation only).** MC_Maze units carry electrode
ids, and 000070 has one threshold-crossing channel per electrode on the same arrays.
A MC_Maze unit could start from the 000070 row of its electrode. This needs a check
that the two files index electrodes the same way (both have 96 M1 + 96 PMd, but under
different column names), and it ties the claim to the Jenkins arrays, so it is not
the default.

**One code change this forces in the masked-spike loss.** `mask_spikes` draws "empty"
query positions from `[0, max neuron id in the batch]`. With several sessions in a
batch that would ask the model to predict silence for units that were not even
recorded in that window, which is a free and wrong target. Empty queries must be
sampled from the window's own session's units.

## 3. Pretraining mix that never sees MC_Maze val or test

### Tiers

| Tier | Sessions | Held-in units | Download | Runs on CPU? |
|---|---|---|---|---|
| **A** (NLB) | MC_Maze train-split spans; MC_Maze_L, _M, _S (all train+val trials); MC_RTT (all); Area2_Bump (all, S1, see note) | 627 | ~1 GB, or ~2.8 GB with Area2_Bump as whole files (range-read units + `hand_vel` instead to keep it near 1 GB) | Yes, slowly |
| **B** (+000070) | + 4 Jenkins days, + 6 Nitschke days | +1,920 | ~2.5 GB for Jenkins and ~5 GB for Nitschke (extrapolated from the one Nitschke file probed) if only units and hand position are range-read; 50 GB as files | GPU |
| **C** (+000688) | + 111 Perich sessions, 4 monkeys | ~+8 k | 13.2 GB | GPU |

Area2_Bump is somatosensory cortex. It belongs in the mix only if its arm does no
harm. Report Tier A with and without it. (As run, Tier A left Area2_Bump out: five
sessions, 578 held-in units. The with-Area2_Bump arm was not run.)

**Downloads above a few GB (Tier B, Tier C) wait for an explicit go-ahead.**

### Rules

These are the requirements the loader and the audit must enforce.

1. **MC_Maze val trials are never seen.** Every MC_Maze window that overlaps a val
   trial's `[start_time − window, stop_time]` is dropped. `unlabeled_windows` already
   does this for self-supervision; the supervised pretraining windows go through the
   same filter.
2. **The MC_Maze test file is never opened.** The loader reads only assets listed in a
   committed allow-list of DANDI asset ids, and refuses any path containing
   `desc-test`, for every dataset (other datasets' test files carry no labels, but one
   rule is easier to audit than per-dataset exceptions).
3. **MC_Maze holdout trials are excluded too.** Today `unlabeled_windows` excludes
   val and test but not the 10% of train trials used to select checkpoints, so masked
   pretraining sees the holdout's spikes. That is not label leakage, but it makes the
   selection signal slightly optimistic. Fix it here: pass the holdout trial ids into
   the exclusion. The holdout is drawn with the fine-tuning seed, so pretraining that
   includes MC_Maze is per seed.
4. **MC_Maze held-out neurons are never used.** They are recorded during val trials
   and NLB reserves them; the repo has always used held-in units only.
5. **No duplicate recordings.** A session whose subject and date match MC_Maze
   (Jenkins, 2009-09-25) is rejected, and so is any second copy of a session already in
   the mix (this is why NeuroTask and the Zenodo RTT set are out).
6. **Nothing in pretraining is selected on MC_Maze val.** Pretraining checkpoints are
   chosen by loss on held-out windows of the pretraining sessions (10% of each session's
   trials, split by trial), and fine-tuned checkpoints by the MC_Maze holdout, as now.
   No hyperparameter in this doc is tuned against val.
7. **Normalisation uses training data only.** Velocity z-scores per session, from that
   session's training windows; MC_Maze's from its fit trials, as now.
8. **Audit.** Each pretraining run writes the manifest of every `(asset_id, t_start,
   t_end)` span it read into its `*_train.json`. A unit test loads a manifest and
   asserts that no span overlaps an MC_Maze val trial and that no `desc-test` asset
   appears.

### Objectives

Two pretraining objectives, compared as separate arms:

- **SSL:** masked-spike loss only, on unlabelled windows from every session. This is
  the objective that failed on one session.
- **SSL + supervised:** masked-spike loss plus causal velocity regression on the
  *other* sessions' labelled windows (and MC_Maze **train** trials when MC_Maze is in
  the mix). POYO's results suggest the supervised multi-session signal is what
  transfers, so this arm matters more than the pure SSL one. Targets: a causal window
  ending at the target time, velocity at its last bin, as in `NLBDataset`. Kinematic
  sources differ (`hand_vel`; `finger_vel` for RTT; cursor `Velocity` for 000688;
  differentiated hand position for 000070) and are z-scored per session, so the one
  2-D behavior head predicts "this session's velocity in its own units".

### Sampling and batching

- One token resolution everywhere: 5 ms native bins summed to 50 ms tokens, 600 ms
  windows (12 time positions), so `time_emb` means the same thing in every session.
- Sample sessions with probability ∝ (windows in session)^0.5, so the long 000070 days
  do not drown MC_Maze_S's 100 trials.
- Batch by token budget, not by window count. A 50 ms window of 137 MC_Maze units
  averages 229 events; 192 threshold-crossing channels at ~22 Hz give about 1,500
  (estimated: P(count > 0) ≈ 0.67 per channel-bin × 192 × 12). Cross-attention cost
  grows with events, so a fixed batch of 32 windows would be ~7× more expensive on
  000070 batches.
- Mix sessions inside a batch. The model already takes a flat event list with
  `batch_indices`, so no padding is needed for this.

## 4. Fine-tuning evaluation on the existing causal protocol

### Protocol (unchanged)

MC_Maze train file, NWB `split` column: 1,721 train / 574 val trials. Input: the
600 ms window ending at `move_onset_time`. Target: hand velocity at onset. 50 ms
tokens. 10% of train trials held out to select the checkpoint; val scored once.
R² averaged over x and y, mean ± std over seeds 0, 1, 2. Scored with
`scripts/eval_trial_aligned.py` into `benchmarks/training/trial_aligned_causal.md`,
next to the existing rows.

Reference rows (all measured, same protocol):

| Model | Val R² |
|---|---|
| Wiener, 12×50 ms history bins | 0.671 |
| Vanilla Transformer, 50 ms bins | 0.711 ± 0.012 |
| GRU, 50 ms bins | 0.725 ± 0.007 |
| Cortex-XS from scratch, 50 ms tokens | 0.705 ± 0.019 |

### Arms

| Arm | Pretraining | MC_Maze in mix? | Answers |
|---|---|---|---|
| A0 | none (existing) | n/a | the bar |
| A1 | SSL, Tier A | train spans only | does SSL help once there are several sessions? |
| A2 | SSL + supervised, Tier A | train spans only | does supervised multi-session transfer help? |
| A2′ | A2, MC_Maze removed from the mix | no | a fully new session (needs unit identification) |
| A3 | A2 with Tier B | train spans only | does more same-task data help? |
| A4 | A3 without any Jenkins data | no | cross-subject transfer only |
| A5 | A3 with Tier C | train spans only | scale |

Each arm is run with full fine-tuning; A2′ and A4 also with the frozen probe (§2).
Build order is A1 → A2 → A2′ on CPU-sized Tier A, then B and C only if Tier A shows a
signal or the cause of its failure is understood.

### Data-efficiency curve

Pretraining is most likely to matter when labels are scarce. For the best arm and A0,
fine-tune on 10%, 25%, 50% and 100% of MC_Maze train trials (subset drawn by trial
with the seed; holdout carved from that subset), 3 seeds each, and plot val R² against
the fraction. Give the GRU and Transformer the same subsets so the curve has its
baselines.

### What counts as a result

- **Adopt** an arm if its mean val R² over 3 seeds beats A0 by more than A0's seed
  std (0.019) and its holdout R² agrees in direction. Otherwise record it as tried, in
  the experiment log, with numbers.
- **Claim "beats the baselines"** only if the mean beats the GRU's 0.725, and phrase it
  as "with pretraining data the single-session baselines cannot use". A fair
  multi-session baseline would be a GRU with a per-session linear read-in (NDT-style
  stitching) pretrained on the same mix. Build it if the Cortex result is going into
  the README headline; the project rule is to give baselines the same information.
- Report A4 (no Jenkins) next to A3 whatever it shows, so a gain from neighbouring days
  of the same arrays is not presented as general transfer.

## 5. Cost

Estimates, to be replaced by measurements.

- Tier A pretraining windows (50 ms stride): ~95 k from MC_Maze train spans (the
  existing count, before holdout exclusion) plus roughly as many again from the other
  NLB sessions, all at ~100–300 events per window. The previous 1,500-step SSL run on
  MC_Maze fit on the 4-core CPU; Tier A at a few thousand steps is CPU-feasible for
  Cortex-XS.
- Tier B adds ~7× events per window on 000070 and more than 20 h of recording (the four Jenkins days alone are 13.8 h). That, and Tier C,
  is a GPU job. Measure tokens/s on the A10 run in ROADMAP item 1 before sizing it.

## 6. Code this needed, and what was built for Tier A

1. Unit registry and session manifest: **done**, `UnitRegistry`, `build_manifest` and
   `assert_manifest_clean` in `cortex/data/multisession.py`;
   `scripts/pretrain_multisession.py` sizes `max_neurons` from the registry.
2. Source adapters: **NLB files done** (`load_session`); 000070 (units +
   `Position/Hand`, differentiated, range-read) and 000688 (units + cursor `Velocity`)
   **not started** (Tiers B and C).
3. `session_emb` in `SpikeTokenizer`: **done**. A fold-into-neuron-table export was
   written and later removed because nothing used it; a served multi-session model
   adds each unit's session vector at lookup.
4. Per-session empty-query sampling in `mask_spikes`: **done** (`cortex/training/train.py`).
5. Holdout exclusion in `unlabeled_windows` (`exclude_trials`), asset allow-list and
   `desc-test` refusal in the loader (`check_allowed`): **done**.
6. Mixed-session sampler: sessions sampled by the square root of their size
   (`MultiSessionDataset.session_weights`): **done**. Token-budget batching: **not
   built**; Tier A batches by window count.
7. Flags: pretraining is its own script, `scripts/pretrain_multisession.py`
   (`--sessions`, `--exclude-mc-maze`, `--objective`), instead of a `--pretrain-mix`
   flag. `scripts/train_benchmark.py` gained `--init-checkpoint`, `--unit-id-steps`
   (plus `--unit-id-objective`, `--unit-id-eval-every`, `--unit-id-patience`) and
   `--train-fraction`. `--freeze-encoder` (the frozen probe) was **not built**.
8. Tests: manifest audit, registry stability, fold-in equivalence and per-session empty
   queries: **done** (`tests/unit/test_data_multisession.py`,
   `tests/unit/test_models_cortex.py`, `tests/unit/test_training_train.py`).

Per the project rule, the data refactor in items 2 and 5 must reproduce the committed
MC_Maze results exactly (0.7095 / 0.6803 / 0.7254 for seeds 0–2) before any
pretraining run lands.

## Tier A results (2026-12)

Run on CPU: A0 0.695 ± 0.023, A2 0.696 ± 0.020, A2′ 0.685 ± 0.010 val R² over
3 seeds, A1 0.678 (seed 0). No arm passes the adoption rule, and A2′ is worse
than A0 at 10% of the labels. The unit-identification step (§2) learns firing
rates rather than tuning with the masked-spike loss; a supervised, early-stopped
version (`--unit-id-objective sup --unit-id-eval-every 25`) fixes that stage
but not the result (0.654 ± 0.025; 0.320 at 10% of labels). Details and caveats:
[experiment log](../benchmarks/training/experiments/README.md#multi-session-pretraining-tier-a-2026-12).
Implementation: `cortex/data/multisession.py`, `scripts/pretrain_multisession.py`,
`--init-checkpoint`, `--unit-id-*` and `--train-fraction` in
`scripts/train_benchmark.py`.

## Open questions

- Download budget: Tier B (~2.5 GB Jenkins, ~5 GB Nitschke as range reads) and Tier C
  (13 GB) are above "a few GB" and need a go-ahead.
- Compute: Tier B and beyond need a GPU.
- Whether Area2_Bump (S1) helps or hurts is unknown: its Tier A arm was not run.
