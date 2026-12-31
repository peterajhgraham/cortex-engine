"""Can Cortex beat a plain GRU of its own size? One bench, the same extras for both.

Every idea is a field of `Arm`, and all of them work on both backbones: `cortex` (summed
neuron vectors, residual GRU+MLP blocks) and `gru` (a plain stack on binned counts). The
rules were written before the first fit: benchmarks/training/experiments/README.md,
"Beating a GRU of Cortex's size".

    python scripts/fetch_other_days.py                 # four earlier days, for the `days` arms
    python scripts/beat_gru.py stage round1            # every arm of a round, seeds 0-2
    python scripts/beat_gru.py report                  # holdout scores, paired intervals

Selection uses the whole-trial holdout R² only; seed s trains and is scored on holdout
draw s. Nothing here builds the val split.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import screen_rate_path as rate
import torch
from eval_sliding_window import BIN_MS, add_protocol_args, trial_bootstrap
from fetch_other_days import DAYS
from screen_dense_training import OUT_DIR, ci, split
from torch import Tensor, nn

from cortex.data.nlb import NLBDataset, SessionData, zscore_stats
from cortex.models.config import CORTEX_S, CORTEX_XS
from cortex.models.perceiver import RecurrentBlock
from cortex.training.eval import r2_score
from cortex.training.train import build_scheduler
from cortex.utils.device import hardware_name
from cortex.utils.logging import get_logger

log = get_logger(__name__)

MAZE = "000128"
OTHER_DAYS = "000070"
OUT = OUT_DIR / "beat_gru_holdout.json"
STEPS_PER_WINDOW, PHASES = 12, 5  # 50 ms steps, each five 10 ms phases
FINE = 50 // PHASES // BIN_MS  # native bins in a phase
WINDOW = STEPS_PER_WINDOW * PHASES * FINE
BATCH, WARMUP, GRAD_CLIP = 128, 100, 1.0
WEIGHT_DECAY, BETAS = 0.01, (0.9, 0.95)
EVALS = 24
MPS_GB = 9.0  # a fit fails rather than take more GPU memory than this


@dataclass(frozen=True)
class Arm:
    """One setting; the defaults are C2's recipe."""

    backbone: str = "cortex"  # or "gru", a plain stack; "mixed": one of each, as two members
    width: int = 256
    layers: int = 3
    members: int = 1  # independent stacks of this width, each with its own loss; mean output
    lr: float = 3e-4
    dropout: float = 0.1
    every_step: bool = True  # a loss at all 12 steps, else at the last
    units: float = 0.0  # share of neurons hidden from each training window
    timing: bool = False  # keep the 10 ms phase of a spike inside its 50 ms step
    attend: bool = False  # each step also reads its active neurons by attention
    ema: float = 0.0  # decay of a running average of the weights, which is then scored
    steps: int = 12_000
    days: int = 0  # steps of training on the four earlier days before the recording itself
    teachers: tuple[str, ...] = ()  # arms whose mean answer makes up half of the training target


BIG = Arm(backbone="gru", width=425, lr=1e-3, every_step=False)
C2 = Arm()
U3 = replace(C2, units=0.3)
GRU_EVERY = replace(BIG, units=0.3, lr=3e-4, every_step=True)
PLAIN_WIDTH = 295  # of the plain stack beside a 180-wide Cortex stack: 2.9 M together
TEACHERS = ("cortex-units3-long", "cortex-units3-timing", "gru-units3")
ROUNDS: dict[str, dict[str, Arm]] = {
    "round1": {
        "gru": BIG,
        "cortex": C2,
        "cortex-lr10": replace(C2, lr=1e-3),
        "cortex-lr10-last": replace(C2, lr=1e-3, every_step=False),
        "cortex-units1": replace(C2, units=0.1),
        "cortex-units3": replace(C2, units=0.3),
        "cortex-timing": replace(C2, timing=True),
        "cortex-ema": replace(C2, ema=0.999),
        "cortex-four": replace(C2, width=128, members=4),
    },
    "round2": {
        "cortex-units5": replace(U3, units=0.5),
        "cortex-units3-four": replace(U3, width=128, members=4),
        "cortex-units3-ema": replace(U3, ema=0.999),
        "cortex-units3-timing": replace(U3, timing=True),
        "cortex-units3-long": replace(U3, steps=24_000),
        "cortex-units3-days": replace(U3, days=24_000),
        "gru-units1": replace(BIG, units=0.1),
        "gru-units3": replace(BIG, units=0.3),
        "gru-units3-days": replace(BIG, units=0.3, days=24_000),
    },
    "round3": {
        "cortex-units3-long-days": replace(U3, steps=24_000, days=24_000),
        "cortex-units3-taught": replace(U3, teachers=TEACHERS),
        "cortex-units3-long-taught": replace(U3, steps=24_000, teachers=TEACHERS),
        "gru-units3-long": replace(BIG, units=0.3, steps=24_000),
        "gru-units3-taught": replace(BIG, units=0.3, teachers=TEACHERS),
        "gru-units3-days-lr3": replace(BIG, units=0.3, days=24_000, lr=3e-4),
        "gru-units3-days-every": replace(BIG, units=0.3, days=24_000, lr=3e-4, every_step=True),
    },
    "round4": {
        "cortex-units3-attend": replace(U3, attend=True),
        "cortex-units3-mixed": replace(U3, backbone="mixed", width=180),
        "gru-units3-every": GRU_EVERY,
        "gru-units3-every-lr10": replace(GRU_EVERY, lr=1e-3),
        "gru-units3-long-days-every": replace(GRU_EVERY, days=24_000, steps=24_000),
    },
    "small": {"gru-small-units3-every": replace(GRU_EVERY, width=214, layers=2)},
}
ARMS = {name: arm for arms in ROUNDS.values() for name, arm in arms.items()}
PAIRS_WITH = (
    "gru",
    "cortex",
    "gru-units3",
    "gru-units3-every",
    "gru-units3-days-every",
    "gru-units3-long-days-every",
)
# Arms whose predictions the log averages: is a mix of the two backbones better?
MIXES = (
    ("cortex-units3-long", "gru-units3"),
    ("gru-units3", "gru-units1"),
    ("cortex-units3-long", "cortex-units3-timing"),
)

# The few-trials test: how many labelled reaches a new day needs.
FEW_TRIALS, FEW_STEPS = (50, 100, 200, 400), 6_000
# Its repeat with 50 reaches, on draws that no result above has used.
FIFTY_ARMS, FIFTY_SEEDS = ("cortex-units3", "gru-units3-every"), range(3, 23)
FEW_ARMS = (
    "cortex-units3",
    "cortex-units3-days",
    "gru",
    "gru-units3",
    "gru-units3-days",
    "gru-units3-days-lr3",
    "gru-units3-days-every",
    "gru-units3-every",
    "gru-units3-every-lr10",
    "gru-small-units3-every",
)


# ── Models: (B, 12, 5, N) counts -> (members, B, 12, 2) ───────────────────────


class NeuronAttention(nn.Module):
    """Each step asks its active neurons a question that depends on the whole population's
    sum, so what a spike adds can depend on what the others do. The output starts at 0."""

    HEADS = 4

    def __init__(self, d: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.query, self.key_value = nn.Linear(d, d), nn.Linear(d, 2 * d)
        self.phase = nn.Parameter(torch.randn(PHASES, d) * 0.05)
        self.out = nn.Linear(d, d)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, h: Tensor, x: Tensor, neurons: Tensor) -> Tensor:
        b, t, _, n = x.shape
        count = x.sum(2)
        # A token is the neuron's vector plus when in the step it fired, on average.
        when = torch.einsum("btpn,pd->btnd", x / count.clamp(min=1)[:, :, None], self.phase)
        k, v = self.key_value(neurons * count[..., None] + when).chunk(2, -1)
        q = self.query(self.norm(h)).view(b * t, self.HEADS, 1, -1)
        split_heads = (b * t, n, self.HEADS, -1)
        silent = count == 0
        silent = silent & ~silent.all(-1, keepdim=True)  # an empty step reads everything: no NaN
        read = nn.functional.scaled_dot_product_attention(
            q,
            k.reshape(split_heads).transpose(1, 2),
            v.reshape(split_heads).transpose(1, 2),
            attn_mask=~silent.view(b * t, 1, 1, n),
        )
        out: Tensor = self.out(read.reshape(b, t, -1))
        return out


class CortexStack(nn.Module):
    """Cortex on dense counts: summed neuron vectors, then residual GRU+MLP blocks.

    The sum equals the event form in cortex.models.rate_path. With `timing`, the five
    phases of a step pass through their own matrix before the sum; all start as the
    identity, which is the plain sum.
    """

    def __init__(self, arm: Arm, n_neurons: int) -> None:
        super().__init__()
        d = arm.width
        config = CORTEX_XS.model_copy(update={"latent_dim": d, "dropout": arm.dropout})
        self.neurons = nn.Parameter(torch.randn(n_neurons, d) * 0.05)
        self.time = nn.Parameter(torch.randn(STEPS_PER_WINDOW, d))
        self.phase = nn.Parameter(torch.eye(d).repeat(PHASES, 1, 1)) if arm.timing else None
        self.reader = NeuronAttention(d) if arm.attend else None
        self.blocks = nn.Sequential(*(RecurrentBlock(config) for _ in range(arm.layers)))
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, 2)

    def forward(self, x: Tensor) -> Tensor:
        if self.phase is None:
            h = x.sum(2) @ self.neurons
        else:
            h = torch.einsum("btpd,pde->bte", x @ self.neurons, self.phase)
        if self.reader is not None:
            h = h + self.reader(h + self.time, x, self.neurons)
        out: Tensor = self.head(self.norm(self.blocks(h + self.time)))
        return out


class PlainStack(nn.Module):
    """A plain one-way GRU stack on the counts, all phases side by side with `timing`."""

    def __init__(self, arm: Arm, n_neurons: int) -> None:
        super().__init__()
        self.timing = arm.timing
        n_in = n_neurons * (PHASES if arm.timing else 1)
        self.gru = nn.GRU(n_in, arm.width, arm.layers, batch_first=True, dropout=arm.dropout)
        self.head = nn.Linear(arm.width, 2)

    def forward(self, x: Tensor) -> Tensor:
        out: Tensor = self.head(self.gru(x.flatten(2) if self.timing else x.sum(2))[0])
        return out


class Decoder(nn.Module):
    """`members` stacks side by side. Each hides its own random neurons in training."""

    def __init__(self, arm: Arm, n_neurons: int) -> None:
        super().__init__()
        self.units = arm.units
        if arm.backbone == "mixed":
            plain = PlainStack(replace(arm, width=PLAIN_WIDTH), n_neurons)
            self.stacks = nn.ModuleList([CortexStack(arm, n_neurons), plain])
        else:
            stack = {"cortex": CortexStack, "gru": PlainStack}[arm.backbone]
            self.stacks = nn.ModuleList(stack(arm, n_neurons) for _ in range(arm.members))

    def forward(self, x: Tensor) -> Tensor:
        return torch.stack([m(self._hide(x)) for m in self.stacks])

    def _hide(self, x: Tensor) -> Tensor:
        if not (self.training and self.units):
            return x
        kept = torch.rand(x.shape[0], 1, 1, x.shape[3], device=x.device) >= self.units
        return x * kept / (1 - self.units)


# ── Data on the training device ───────────────────────────────────────────────


def strict(session: SessionData) -> SessionData:
    """The session with holdout-safe edges: every span one bin wider on both sides, so a
    train window cannot hold the partial bin at the edge of a trial it must not see."""
    assert session.trial_spans is not None
    return replace(session, trial_spans=session.trial_spans + np.array([-1, 1]))


class Windows:
    """Windows of one recording by start bin, gathered on the device a batch at a time."""

    def __init__(self, counts: np.ndarray, device: torch.device) -> None:
        self.counts = torch.from_numpy(counts.astype(np.uint8)).to(device)
        self.offsets = torch.arange(WINDOW, device=device)

    def __call__(self, starts: Tensor) -> Tensor:
        x = self.counts[starts[:, None] + self.offsets].float()
        return x.unflatten(1, (STEPS_PER_WINDOW, PHASES, FINE)).sum(3)


@dataclass
class Recording:
    """What training reads of one recording: windows, z-scored velocity, labelled bins and
    the first bin of every train window. Its neurons are inputs `offset`, `offset` + 1, ..."""

    windows: Windows
    velocity: Tensor
    labelled: Tensor
    starts: np.ndarray
    offset: int = 0


def recording(
    counts: np.ndarray,
    behavior: np.ndarray,
    scale: tuple[np.ndarray, np.ndarray],
    labelled: np.ndarray,
    starts: np.ndarray,
    device: torch.device,
    offset: int = 0,
) -> Recording:
    z = np.nan_to_num((behavior - scale[0]) / scale[1]).astype(np.float32)
    return Recording(
        Windows(counts, device),
        torch.from_numpy(z).to(device),
        torch.from_numpy(labelled).to(device),
        starts,
        offset,
    )


def earlier_days(args: argparse.Namespace, device: torch.device) -> list[Recording]:
    """The four days of fetch_other_days.py: every successful trial is a train trial, and
    each day has its own velocity scale and its own neurons."""
    out, offset = [], 0
    files = [Path(args.data_root) / OTHER_DAYS / f"{day}.npz" for day in DAYS]
    if not all(path.exists() for path in files):
        raise SystemExit("run scripts/fetch_other_days.py first")
    for path in files:
        day = np.load(path)
        counts, velocity = day["counts"], day["velocity"]
        labelled = np.zeros(len(counts), bool)
        for a, b in day["trial_spans"][day["trial_ok"]]:
            labelled[max(a, 0) : b] = True
        labelled &= np.isfinite(velocity).all(1)
        ends = np.flatnonzero(labelled)
        scale = zscore_stats(velocity[labelled])
        starts = ends[ends >= WINDOW - 1] - WINDOW + 1
        out.append(recording(counts, velocity, scale, labelled, starts, device, offset))
        offset += counts.shape[1]
    return out


def train_starts(session: SessionData, args: argparse.Namespace) -> tuple[np.ndarray, np.ndarray]:
    """(starts, step_ok) of the train split at a 5 ms stride, with strict trial edges."""
    edges = strict(session)
    ds = NLBDataset(
        [edges],
        "train",
        BIN_MS,
        args.window_ms,
        BIN_MS,
        CORTEX_S.max_neurons,
        holdout_frac=args.holdout_frac,
        holdout_seed=args.seed,
        token_bin_ms=50,
        step_targets=True,
    )
    assert ds.step_ok is not None
    return np.array([a for _, a, _ in ds.windows]), ds.step_ok[0]


def batches(
    recordings: list[Recording], n_neurons: int, last: int
) -> Iterator[tuple[Tensor, Tensor, Tensor]]:
    """Endless shuffled (counts, velocity, labelled) batches over all windows of all recordings,
    with targets at the `last` steps. A window's other neurons, those of other days, are 0."""
    day = np.repeat(np.arange(len(recordings)), [len(r.starts) for r in recordings])
    pairs = torch.from_numpy(np.stack([day, np.concatenate([r.starts for r in recordings])], 1))
    device = recordings[0].velocity.device
    ends = torch.arange(1, STEPS_PER_WINDOW + 1, device=device) * PHASES * FINE - 1
    while True:
        for batch in pairs[torch.randperm(len(pairs))].split(BATCH):
            xs, ys, oks = [], [], []
            for i in batch[:, 0].unique().tolist():
                r = recordings[i]
                s = batch[batch[:, 0] == i, 1].to(device)
                at = s[:, None] + ends[-last:]
                x = r.windows(s)
                if x.shape[-1] != n_neurons:
                    x = nn.functional.pad(x, (r.offset, n_neurons - r.offset - x.shape[-1]))
                xs.append(x)
                ys.append(r.velocity[at])
                oks.append(r.labelled[at][..., None])
            yield torch.cat(xs), torch.cat(ys), torch.cat(oks)


# ── One fit ───────────────────────────────────────────────────────────────────


def keep_devices_apart(args: argparse.Namespace) -> None:
    """Fits from a CPU or CUDA run get their own folder; the published ones are from MPS."""
    if args.device != "mps":
        args.cache = args.cache / args.device


def fit_path(args: argparse.Namespace, arm: str, seed: int) -> Path:
    recording = f"{args.dandiset}-{args.trials}trials" if args.trials else args.dandiset
    out: Path = args.cache / recording / f"{arm}_seed{seed}"
    return out


def predict(model: Decoder, windows: Windows, starts: Tensor) -> Tensor:
    model.eval()
    with torch.no_grad():
        parts = [model(windows(s))[:, :, -1].mean(0) for s in starts.split(256)]
    return torch.cat(parts).cpu()


def train(
    arm: Arm,
    model: Decoder,
    stream: Iterator[tuple[Tensor, Tensor, Tensor]],
    steps: int,
    after: Callable[[int, Decoder], None],
) -> None:
    """C2's loop: AdamW, warmup, cosine to 0. Calls `after(step, model to score)` each step."""
    averaged = copy.deepcopy(model) if arm.ema else model
    opt = torch.optim.AdamW(model.parameters(), arm.lr, BETAS, weight_decay=WEIGHT_DECAY)
    scheduler = build_scheduler(opt, WARMUP, steps)
    for step in range(1, steps + 1):
        model.train()
        x, y, ok = next(stream)
        pred = model(x)[:, :, -y.shape[1] :]
        loss = (((pred - y) ** 2) * ok).sum() / (ok.sum() * y.shape[-1] * len(pred))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        opt.step()
        scheduler.step()
        if arm.ema:
            # A short memory at first, so the average is not held back by the random start.
            decay = min(arm.ema, (1 + step) / (10 + step))
            with torch.no_grad():
                torch._foreach_lerp_(
                    list(averaged.parameters()), list(model.parameters()), 1 - decay
                )
        after(step, averaged)


# Per-neuron weights: everything else carries over from the earlier days to a new recording.
NEURON_WEIGHTS = (".neurons", ".gru.weight_ih_l0")


def pretrained(args: argparse.Namespace, arm: Arm, device: torch.device) -> dict[str, Tensor]:
    """The arm's weights after `arm.days` steps on the earlier days, without the neurons'.
    Seed s trains one backbone, shared by every recording and arm with the same recipe."""
    recipe = {k: v for k, v in asdict(arm).items() if k not in ("steps", "teachers")}
    if not arm.attend:
        del recipe["attend"]  # the field is younger than the first cached backbones
    key = hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()[:12]
    path: Path = args.cache / OTHER_DAYS / f"{key}_seed{args.seed}.pt"
    if not path.exists():
        torch.manual_seed(args.seed)
        days = earlier_days(args, device)
        n_neurons = sum(r.windows.counts.shape[1] for r in days)
        model = Decoder(arm, n_neurons).to(device)
        stream = batches(days, n_neurons, STEPS_PER_WINDOW if arm.every_step else 1)
        kept: dict[str, Tensor] = {}

        def after(step: int, scored: Decoder) -> None:
            if step % 2000 == 0:
                log.info("earlier_days", step=step, of=arm.days)
            if step == arm.days:
                kept.update({k: v.detach().cpu() for k, v in scored.state_dict().items()})

        train(arm, model, stream, arm.days, after)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({k: v for k, v in kept.items() if not k.endswith(NEURON_WEIGHTS)}, path)
    out: dict[str, Tensor] = torch.load(path)
    return out


def few_trials(
    session: SessionData, starts: np.ndarray, labelled: np.ndarray, n: int, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """The windows and labels of `n` of the train trials, drawn with `seed`: larger draws hold
    the smaller ones. Spikes between them stay readable, as they would be on a new day."""
    assert session.trial_spans is not None
    trial_of_bin = np.full(len(labelled), -1)
    for k, (a, b) in enumerate(session.trial_spans):
        trial_of_bin[max(a, 0) : b] = k
    trials = np.unique(trial_of_bin[starts + WINDOW - 1])
    drawn = np.random.default_rng(seed).permutation(trials[trials >= 0])[:n]
    chosen = np.isin(trial_of_bin, drawn)
    return starts[chosen[starts + WINDOW - 1]], labelled & chosen


def teach(args: argparse.Namespace, arm: Arm, data: Recording) -> None:
    """Replace half of every train target by the teachers' mean answer. For a squared error
    this equals a loss that is half against the hand and half against the teachers."""
    answers: Tensor | float = 0.0
    starts = torch.from_numpy(data.starts).to(data.velocity.device)
    for name in arm.teachers:
        model = Decoder(ARMS[name], data.windows.counts.shape[1]).to(data.velocity.device)
        model.load_state_dict(torch.load(fit_path(args, name, args.seed) / "fit.pt")["state"])
        answers = answers + predict(model, data.windows, starts) / len(arm.teachers)
    at = starts + WINDOW - 1
    data.velocity[at] = (data.velocity[at] + torch.as_tensor(answers).to(at.device)) / 2


def run_fit(args: argparse.Namespace) -> None:
    """Train one arm and seed; keep its weights and holdout predictions. With few trials the
    last step is kept, because a new day has no trials to spare for choosing a step."""
    out = fit_path(args, args.arm, args.seed)
    if (out / "fit.json").exists():
        return
    arm, device = ARMS[args.arm], torch.device(args.device)
    if device.type == "mps":
        torch.mps.set_per_process_memory_fraction(
            MPS_GB * 2**30 / torch.mps.recommended_max_memory()
        )
    sessions = rate.sessions_of(args)
    (session,) = sessions
    held = {s: split(sessions, args, "holdout", args.seed, s == "per_bin") for s in rate.SETS}
    held_starts = {
        s: torch.tensor([a for _, a, _ in ds.windows], device=device) for s, ds in held.items()
    }
    targets = {s: torch.from_numpy(ds.targets_normalized) for s, ds in held.items()}
    starts, step_ok = train_starts(session, args)
    scale = held["whole_trial"].behavior_mean, held["whole_trial"].behavior_std
    if args.trials:
        arm = replace(arm, steps=FEW_STEPS)
        starts, step_ok = few_trials(session, starts, step_ok, args.trials, args.seed)
    data = recording(session.bin_counts, session.behavior, scale, step_ok, starts, device)
    if arm.teachers:
        teach(args, arm, data)

    t0 = time.time()
    carried = pretrained(args, arm, device) if arm.days else {}
    torch.manual_seed(args.seed)
    n_neurons = session.bin_counts.shape[1]
    model = Decoder(arm, n_neurons).to(device)
    model.load_state_dict({**model.state_dict(), **carried})
    best: tuple[float, int, dict[str, Tensor]] = (float("-inf"), 0, {})
    curve = []

    def after(step: int, scored: Decoder) -> None:
        nonlocal best
        if step % (arm.steps // EVALS):
            return
        pred = predict(scored, data.windows, held_starts["whole_trial"])
        curve.append(r2_score(targets["whole_trial"], pred))
        log.info("eval", arm=args.arm, seed=args.seed, step=step, r2=curve[-1])
        if curve[-1] > best[0] or args.trials:
            best = (curve[-1], step, copy.deepcopy(scored.state_dict()))

    stream = batches([data], n_neurons, STEPS_PER_WINDOW if arm.every_step else 1)
    train(arm, model, stream, arm.steps, after)
    model.load_state_dict(best[2])
    wall = time.time() - t0
    preds = {s: predict(model, data.windows, held_starts[s]) for s in rate.SETS}
    summary = {
        "arm": args.arm,
        "recipe": asdict(arm),
        "seed": args.seed,
        "dandiset": args.dandiset,
        "trials": args.trials or None,
        **{f"{s}_r2": r2_score(targets[s], preds[s]) for s in rate.SETS},
        "selected_step": best[1],
        "holdout_curve": curve,
        "n_params": sum(p.numel() for p in model.parameters()),
        "train_windows": len(starts),
        "wall_s": round(wall, 1),
        "hardware": hardware_name(device),
        "torch": torch.__version__,
        "date": time.strftime("%Y-%m-%d"),
    }
    out.mkdir(parents=True, exist_ok=True)
    state = {k: v.cpu() for k, v in model.state_dict().items()}
    torch.save({"state": state, **preds}, out / "fit.pt")
    (out / "fit.json").write_text(json.dumps(summary, indent=2))
    log.info("fit_done", arm=args.arm, seed=args.seed, r2=summary["whole_trial_r2"], wall=wall)


# ── Stages and report ─────────────────────────────────────────────────────────


def run_stage(args: argparse.Namespace) -> None:
    """Train a stage's missing fits, `--jobs` at a time, all arms of seed 0 first."""
    arms, sizes, seeds = {
        "few": (FEW_ARMS, FEW_TRIALS, range(3)),
        "fifty": (FIFTY_ARMS, (50,), FIFTY_SEEDS),
    }.get(args.stage) or (tuple(ROUNDS[args.stage]), (args.trials,), range(3))
    todo = [(arm, seed, n) for seed in seeds for n in sizes for arm in arms]

    def one(job: tuple[str, int, int]) -> int:
        arm, seed, trials = job
        out = fit_path(argparse.Namespace(**{**vars(args), "trials": trials}), arm, seed)
        out.mkdir(parents=True, exist_ok=True)
        flags = ["--seed", seed, "--dandiset", args.dandiset, "--device", args.device]
        flags += ["--trials", trials]
        flags += ["--cache", args.base_cache, "--data-root", args.data_root]
        with (out / "fit.log").open("a") as f:
            return subprocess.run(
                [sys.executable, __file__, "fit", arm, *map(str, flags)],
                stdout=f,
                stderr=subprocess.STDOUT,
                env={**os.environ, "OMP_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1"},
            ).returncode

    with ThreadPoolExecutor(args.jobs) as pool:
        codes = dict(zip(todo, pool.map(one, todo), strict=True))
    if failed := [job for job, code in codes.items() if code]:
        raise SystemExit(f"failed fits (see fit.log under {args.cache}): {failed}")


def run_report(args: argparse.Namespace) -> None:
    """Three-seed holdout R² of every finished arm, and paired differences with the
    reference arms: each seed's holdout trials are resampled on their own."""
    sessions = rate.sessions_of(args)
    done = [a for a in ARMS if all((fit_path(args, a, s) / "fit.json").exists() for s in range(3))]
    rows: dict[str, Any] = {}
    mixes: dict[str, Any] = {" + ".join(m): {"r2_seeds": [], "error_r_seeds": []} for m in MIXES}
    point: dict[str, dict[str, list[float]]] = {s: {a: [] for a in done} for s in rate.SETS}
    boot: dict[str, dict[str, list[np.ndarray]]] = {s: {a: [] for a in done} for s in rate.SETS}
    for seed in range(3):
        fits = {a: torch.load(fit_path(args, a, seed) / "fit.pt") for a in done}
        for s in rate.SETS:
            ds = split(sessions, args, "holdout", seed, s == "per_bin")
            r2, draws = trial_bootstrap(
                ds.targets_normalized,
                {a: [f[s]] for a, f in fits.items()},
                np.array([t for _, t in ds.trial_ids]),
                args.n_boot,
                seed,
            )
            for a in done:
                point[s][a].append(r2[a])
                boot[s][a].append(draws[a])
            if s == "whole_trial" and not args.trials:
                y = torch.from_numpy(ds.targets_normalized)
                for a, b in MIXES:
                    p, q = fits[a][s], fits[b][s]
                    errors = np.corrcoef((p - y).flatten(), (q - y).flatten())
                    mix = mixes[f"{a} + {b}"]
                    mix["r2_seeds"].append(r2_score(y, (p + q) / 2))
                    mix["error_r_seeds"].append(float(errors[0, 1]))
    for a in done:
        fits_json = [json.loads((fit_path(args, a, s) / "fit.json").read_text()) for s in range(3)]
        rows[a] = {
            "recipe": fits_json[0]["recipe"],  # as trained: few trials take fewer steps
            "n_params": fits_json[0]["n_params"],
            "selected_step": [f["selected_step"] for f in fits_json],
            "wall_s": [f["wall_s"] for f in fits_json],
        }
        for s in rate.SETS:
            mean = {b: np.mean(boot[s][b], axis=0) for b in (a, *PAIRS_WITH) if b in done}
            rows[a][s] = {
                "r2": float(np.mean(point[s][a])),
                "r2_seeds": point[s][a],
                **{
                    f"minus_{b}": ci(
                        mean[a] - mean[b], float(np.mean(point[s][a]) - np.mean(point[s][b]))
                    )
                    for b in PAIRS_WITH
                    if b in done and b != a
                },
            }
    record = json.loads(args.out.read_text()) if args.out.exists() else {}
    key = f"{args.trials}_trials" if args.trials else "all_trials"
    stamp = {**rate.stamp(1), "trained_and_predicted_on": fits_json[0]["hardware"]}
    extra = {} if args.trials else {"averaged_predictions": mixes}
    args.out.write_text(json.dumps({**record, **stamp, **extra, key: rows}, indent=2))
    for a, row in sorted(rows.items(), key=lambda kv: -kv[1]["whole_trial"]["r2"]):
        w = row["whole_trial"]
        d = w.get("minus_gru", {"point": 0.0, "lo": 0.0, "hi": 0.0})
        print(
            f"{a:26s} {w['r2']:.4f}  {' '.join(f'{v:.4f}' for v in w['r2_seeds'])}  "
            f"- gru {d['point']:+.4f} [{d['lo']:+.4f}, {d['hi']:+.4f}]  "
            f"per-bin {row['per_bin']['r2']:.4f}  {row['n_params'] / 1e6:.2f} M  "
            f"{row['selected_step']}  {np.mean(row['wall_s']):.0f} s"
        )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    commands = {"fit": run_fit, "stage": run_stage, "report": run_report}
    for name in commands:
        c = sub.add_parser(name)
        add_protocol_args(c)
        c.add_argument("--cache", type=Path, default=Path("checkpoints/beat_gru"))
        c.add_argument("--dandiset", default=MAZE)
        c.add_argument("--trials", type=int, default=0, help="train on this many trials (0: all)")
        c.set_defaults(device="mps")
        if name == "fit":
            c.add_argument("arm", choices=sorted(ARMS))
            c.add_argument("--seed", type=int, default=0)
        elif name == "stage":
            c.add_argument("stage", choices=[*sorted(ROUNDS), "few", "fifty"])
            c.add_argument("--jobs", type=int, default=1)
        else:
            c.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args()
    args.base_cache = args.cache
    keep_devices_apart(args)
    commands[args.command](args)


if __name__ == "__main__":
    main()
