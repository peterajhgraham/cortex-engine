"""The README's accuracy table and lost-electrodes table, from committed checkpoints only.

    python scripts/eval_cortex.py scores       # every decoder on val, MC_Maze
    python scripts/eval_cortex.py electrodes   # the same with 0 to 50% of the electrodes silent

Nothing is trained but the Wiener and Kalman filters, which are closed-form, and nothing is
chosen. Rows that an earlier report scored must reproduce it, or the script stops; the two
networks that `make train-cortex` can retrain only get a note. How the checkpoints were
trained and chosen: benchmarks/training/experiments/README.md, "Beating a GRU of Cortex's
size".
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import beat_gru as bench
import eval_kalman as ek
import eval_lost_electrodes as el
import numpy as np
import torch
from eval_sliding_window import (
    BIN_MS,
    add_protocol_args,
    cortex_predictions,
    run_wiener,
    trial_bootstrap,
)
from screen_dense_training import ci, split
from torch import Tensor, nn

from cortex.data.nlb import MC_MAZE_NWB, NLBDataset
from cortex.models.cortex import load_checkpoint_model
from cortex.training.baselines import (
    CausalGRU,
    GRUDecoder,
    VanillaTransformer,
    lazy_dense_loader,
    predict,
)
from cortex.training.eval import r2_score
from cortex.utils.device import hardware_name, select_device

OUT = Path("benchmarks/training/cortex_val.md")
ELECTRODES_OUT = Path("benchmarks/training/lost_electrodes_cortex.md")
BEAT_GRU_VAL = Path("benchmarks/training/beat_gru_val.json")
CORTEX, LARGE_GRU = "Cortex", "GRU of Cortex's size, trained the same way"
UNTRAINED_GRU = "GRU of Cortex's size, without the new training"
OLD_CORTEX = "Cortex, without the new training"
FILES = {
    CORTEX: "cortex_xs_gru3_units3_days_tok50_stride5_sliding_seed{}_final.pt",
    LARGE_GRU: "gru_large_units3_days_sliding_seed{}_final.pt",
}
# This report's name for a row of eval_kalman.py, and that row.
OLDER = {
    OLD_CORTEX: ek.CORTEX,
    "GRU, small": ek.GRU,
    "Transformer": ek.TRANSFORMER,
    "Cortex, first version": ek.CORTEX_C1,
}
CLOSED_FORM = {"Wiener filter": ek.WIENER, "Kalman filter": ek.KALMAN}
SILENCED = (CORTEX, LARGE_GRU, OLD_CORTEX, "GRU, small", "Transformer")
TOLERANCE = 1e-4  # of a reproduced R²: thread counts and devices round differently


def reproduces(what: str, got: float, want: float, retrainable: bool = False) -> None:
    if abs(got - want) > TOLERANCE:
        text = f"{what}: R² {got:.4f}, an earlier report has {want:.4f}"
        if not retrainable:
            raise SystemExit(text)
        print(f"note: {text}; expected only if you trained this checkpoint yourself")


def large_gru(seed: int) -> CausalGRU:
    ckpt = torch.load(ek.SLIDING / FILES[LARGE_GRU].format(seed), weights_only=True)
    model = CausalGRU(**ckpt["model"])
    model.load_state_dict(ckpt["state"])
    return model


class LastStep(nn.Module):
    """(B, T, N) counts -> the model's answer at the last step."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, x: Tensor) -> Tensor:
        out: Tensor = self.model(x)[:, -1]
        return out


# ── Scores ────────────────────────────────────────────────────────────────────


def row_predictions(row: str, seed: int, ds: NLBDataset) -> Tensor:
    if row in OLDER:
        return ek.checkpoint_predictions(OLDER[row], seed, ds)
    if row == CORTEX:
        return cortex_predictions(ds, ek.SLIDING / FILES[row].format(seed), ek.CPU)[0]
    loader = lazy_dense_loader(ds, 50 // BIN_MS, 256, shuffle=False)
    return predict(LastStep(large_gru(seed)), loader, ek.CPU)[1]


def run_scores(args: argparse.Namespace) -> None:
    session, position = ek.load(args)
    val = {p: split([session], args, "val", 0, p == "per_bin") for p in ek.PROTOCOLS}
    kalman = json.loads(ek.OUT.with_suffix(".json").read_text())
    setting = ek.Setting(**kalman["chosen"])
    wiener = run_wiener([session], args, 12, {"per_bin": val["per_bin"]})
    fitted = ek.fit(session, position, setting, val["sliding"], holdout_frac=0.0)
    earlier = json.loads(BEAT_GRU_VAL.read_text())
    committed = json.loads(ek.COMMITTED.read_text())["models"]

    models: dict[str, dict[str, Any]] = {}
    for p, ds in val.items():
        y, trials = ds.targets_normalized, np.array([t for _, t in ds.trial_ids])
        preds = {row: [row_predictions(row, s, ds) for s in range(3)] for row in (*FILES, *OLDER)}
        preds["Wiener filter"] = wiener["preds"] if p == "sliding" else wiener["extra_preds"][p]
        preds["Kalman filter"] = [ek.predict_windows(fitted, ds, setting)]
        point, boot = trial_bootstrap(y, preds, trials, args.n_boot)

        for row, old in (OLDER | {"Wiener filter": ek.WIENER}).items():
            m = committed[old]
            reproduces(f"{row}, {p}", point[row], m["sliding_r2"] if p == "sliding" else m[p]["r2"])
        reproduces(f"Kalman, {p}", point["Kalman filter"], kalman["models"][ek.KALMAN][p]["point"])
        old_run = earlier["MC_Maze"]["whole_trial" if p == "sliding" else p]
        reproduces(f"Cortex, {p}", point[CORTEX], old_run["r2"][earlier["C3"]], True)
        reproduces(f"Large GRU, {p}", point[LARGE_GRU], old_run["r2"][earlier["GRU_PLUS"]], True)

        for row, ps in preds.items():
            entry: dict[str, Any] = {
                "r2": point[row],
                "r2_seeds": [r2_score(torch.from_numpy(y), q) for q in ps],
            }
            if row != CORTEX:
                entry["cortex_minus_this"] = ci(
                    boot[CORTEX] - boot[row], point[CORTEX] - point[row]
                )
            models.setdefault(row, {})[p] = entry
        # Its fits are not in the repository; that run used the same trials and resamples.
        models.setdefault(UNTRAINED_GRU, {})[p] = {
            "r2": old_run["r2"]["committed"],
            "r2_seeds": old_run["r2_seeds"]["committed"],
            "cortex_minus_this": old_run["differences"][f"{earlier['C3']} - committed"],
        }
    res = {
        **ek.stamp(),
        "n_boot": args.n_boot,
        "n_val_trials": len(np.unique(trials)),
        "n_windows": {p: len(ds) for p, ds in val.items()},
        "offsets_per_trial": len(val["per_bin"]) // len(np.unique(trials)),
        "window_ms": args.window_ms,
        "models": dict(sorted(models.items(), key=lambda kv: -kv[1]["per_bin"]["r2"])),
    }
    OUT.with_suffix(".json").write_text(json.dumps(res, indent=2))
    write_scores(res)


def write_scores(res: dict[str, Any]) -> None:
    rows = "\n".join(
        f"| {name} | {m['sliding']['r2']:.4f} | {m['per_bin']['r2']:.4f} | "
        + ", ".join(f"{s:.4f}" for s in m["per_bin"]["r2_seeds"])
        + " | "
        + " | ".join(ek.interval(m[p].get("cortex_minus_this")) for p in ek.PROTOCOLS)
        + " |"
        for name, m in res["models"].items()
    )
    OUT.write_text(f"""# Every decoder on MC_Maze val

Measured {res['date']} on **{res['hardware']}** (torch {res['torch']}, {res['threads']} threads) from the committed
checkpoints by `scripts/eval_cortex.py scores`; raw numbers in `{OUT.with_suffix('.json').name}`. Causal {res['window_ms']} ms
windows, {res['n_val_trials']} val trials, mean of 3 seeds. "Sliding" scores a window every 50 ms of each trial, "per bin"
all {res['offsets_per_trial']} bins of 5 ms around movement onset. Intervals are 95% from {res['n_boot']:,} resamples of whole val trials, the same
for every row; they do not cover the training seeds. The row "{UNTRAINED_GRU}" is copied from
[`{BEAT_GRU_VAL.name}`]({BEAT_GRU_VAL.name}), which used these trials and resamples, because its weights are not in the repository.

"The new training" hides 30% of the neurons from every training window, first trains for 24,000 steps on four earlier days of
the same monkey, and then for 24,000 on this recording, twice as many as before ([how it was chosen](experiments/README.md#beating-a-gru-of-cortexs-size-2026-12-29)).
Only the first two networks have it.

| Decoder | Sliding R² | Per-bin R² | Per-bin seeds | Cortex − decoder, sliding | Cortex − decoder, per bin |
|---|---|---|---|---|---|
{rows}
""")


# ── Lost electrodes ───────────────────────────────────────────────────────────


def dense_model(
    row: str, seed: int, n_neurons: int, device: torch.device
) -> Callable[[Tensor], Tensor]:
    """The checkpoint as (B, 12, N) counts -> (B, 2). Cortex takes at most 7 spikes of a
    neuron per step, as its served tokens do."""
    if row in (CORTEX, OLD_CORTEX):
        file = FILES[row] if row == CORTEX else ek.CHECKPOINTS[ek.CORTEX]
        served, config, _ = load_checkpoint_model(ek.SLIDING / file.format(seed))
        state = served.state_dict()
        names = {
            "encoder.self_attn_blocks.": "stacks.0.blocks.",
            "encoder.final_norm.": "stacks.0.norm.",
            "behavior_head.proj.": "stacks.0.head.",
        }
        dense = {
            new + key.removeprefix(old): v
            for key, v in state.items()
            for old, new in names.items()
            if key.startswith(old)
        }
        dense["stacks.0.time"] = state["rates.time_emb"]
        dense["stacks.0.neurons"] = state["rates.neuron_emb.weight"][:n_neurons]
        decoder = bench.Decoder(bench.C2, n_neurons)
        decoder.load_state_dict(dense)
        cap = config.spike_value_buckets - 1
        decoder.to(device).eval()
        return lambda x: decoder(x.clamp(max=cap)[:, :, None])[0, :, -1]
    model: nn.Module
    if row == LARGE_GRU:
        model = LastStep(large_gru(seed))
    else:
        path = ek.SLIDING / ek.CHECKPOINTS[OLDER[row]].format(seed)
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        model = {"GRU, small": GRUDecoder, "Transformer": VanillaTransformer}[row](**ckpt["model"])
        model.load_state_dict(ckpt["state"])
    return model.to(device).eval()


def run_electrodes(args: argparse.Namespace) -> None:
    device = select_device()
    electrode_of = el.unit_electrodes(Path(args.data_root) / MC_MAZE_NWB)
    first = json.loads(el.OUT.with_suffix(".json").read_text())
    draws = el.draw_losses(electrode_of, el.SHARES, first["n_draws"], first["draw_seed"])
    session, _ = ek.load(args)
    val = split([session], args, "val", 0)
    y, trials = val.targets_normalized, np.array([t for _, t in val.trial_ids])
    windows = bench.Windows(session.bin_counts, device)
    starts = torch.tensor([a for _, a, _ in val.windows], device=device)
    counts = torch.cat([windows(s).sum(2) for s in starts.split(1024)])  # (windows, 12, N)
    pick = np.random.default_rng(1).integers(0, len(draws), size=(args.n_boot, len(draws)))

    # {row: [seed][share or "none"][draw]} predictions would not fit in memory at once, so
    # each row keeps only its R² per draw and per resample.
    models: dict[str, Any] = {}
    boots: dict[tuple[str, int], np.ndarray] = {}
    for row in SILENCED:
        nets = [dense_model(row, s, counts.shape[-1], device) for s in range(3)]
        shares = []
        for k, share in enumerate((0.0, *el.SHARES)):
            points, resamples = [], []
            for draw in draws if share else draws[:1]:
                alive = np.ones(len(electrode_of), bool)
                if share:
                    alive[np.isin(electrode_of, draw[k - 1])] = False
                mask = torch.from_numpy(alive).to(device)
                with torch.no_grad():
                    preds = [
                        torch.cat([net(c * mask) for c in counts.split(2048)]).cpu() for net in nets
                    ]
                point, boot = trial_bootstrap(y, {row: preds}, trials, args.n_boot)
                points.append(point[row])
                resamples.append(boot[row])
            stacked = np.stack(resamples)
            boots[row, k] = (
                stacked[pick, np.arange(args.n_boot)[:, None]].mean(1) if share else stacked[0]
            )
            shares.append({"share": share, "r2": float(np.mean(points)), "draws": points})
            if row in OLDER:
                old = first["shares"][k]["models"][OLDER[row]]
                for a, b in zip(points, old["draws"], strict=True):
                    reproduces(f"{row}, {share:.0%} silent", a, b)
        models[row] = shares
        print(row, [round(s["r2"], 3) for s in shares], flush=True)
    for row in SILENCED[1:]:
        for k, entry in enumerate(models[row]):
            gap = models[CORTEX][k]["r2"] - entry["r2"]
            entry["cortex_minus_this"] = ci(boots[CORTEX, k] - boots[row, k], gap)
    res = {
        **{k: v for k, v in ek.stamp().items() if k != "threads"},
        "hardware": hardware_name(device),
        "n_boot": args.n_boot,
        "n_draws": len(draws),
        "draw_seed": first["draw_seed"],
        "n_windows": len(y),
        "n_val_trials": len(np.unique(trials)),
        "models": models,
    }
    ELECTRODES_OUT.with_suffix(".json").write_text(json.dumps(res, indent=2))
    write_electrodes(res)


def write_electrodes(res: dict[str, Any]) -> None:
    shares = [s["share"] for s in res["models"][CORTEX]]
    head = "| Decoder | " + " | ".join(f"{s:.0%}" for s in shares) + " |\n" + "|---" * 7 + "|"

    def table(cell: Callable[[dict[str, Any]], str], rows: tuple[str, ...]) -> str:
        return "\n".join(
            [head, *(f"| {r} | " + " | ".join(map(cell, res["models"][r])) + " |" for r in rows)]
        )

    ELECTRODES_OUT.write_text(f"""# Lost electrodes, with the current Cortex

Measured {res['date']} on **{res['hardware']}** (torch {res['torch']}) by `scripts/eval_cortex.py electrodes`; raw numbers in
`{ELECTRODES_OUT.with_suffix('.json').name}`. Whole electrodes go silent, and no model is retrained or told. {res['n_draws']} random orders of the
electrodes, the ones of [the first report](lost_electrodes.md), whose R² the last three decoders reproduce on every order. Sliding windows,
{res['n_windows']:,} of them in {res['n_val_trials']} val trials, 3 seeds.

The first two decoders were trained with 30% of the neurons hidden from every window. The others were not.

## Val R², mean of draws and seeds, by share of electrodes silent

{table(lambda s: f"{s['r2']:.3f}", SILENCED)}

Lowest of the {res['n_draws']} orders:

{table(lambda s: f"{min(s['draws']):.3f}", SILENCED)}

## Cortex − decoder

95% intervals from {res['n_boot']:,} resamples of whole trials and, independently, of the orders. They do not cover the training seeds.

{table(lambda s: ek.interval(s['cortex_minus_this']), SILENCED[1:])}
""")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    commands = {"scores": run_scores, "electrodes": run_electrodes}
    for name in commands:
        c = sub.add_parser(name)
        add_protocol_args(c)
        c.add_argument("--threads", type=int, default=4)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    commands[args.command](args)


if __name__ == "__main__":
    main()
