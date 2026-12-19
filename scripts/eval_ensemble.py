"""Seed ensembles on the causal protocol: is Cortex's gap to the GRU variance?

Averages the val predictions of each model's seeds and scores the average,
for Cortex and for the GRU / Transformer baselines on 50 ms bins, so every
model gets the same treatment. Each seed is first re-scored on its own and
must reproduce the committed per-seed R² in trial_aligned_causal.json, which
checks that the predictions being averaged are the committed models'.

    python scripts/eval_ensemble.py \\
        --cortex "XS (2.44 M, selected)" benchmarks/training/cortex_xs_l32l2_tok50_seed{0,1,2}_final.pt \\
        --cortex "XS (4.83 M)" benchmarks/training/cortex_xs_tok50_seed{0,1,2}_final.pt

Val is scored once per model and once per ensemble; nothing is selected on it.
Writes benchmarks/training/ensemble_causal.{md,json}.
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import DataLoader

from cortex.data.nlb import TrialAlignedDataset, build_trial_aligned_datasets, collate_events, rebin
from cortex.models import CortexModel
from cortex.models.config import CORTEX_S, config_from_checkpoint
from cortex.models.cortex import load_weights, unwrap_state_dict
from cortex.training.baselines import dense_loader, train_gru, train_transformer
from cortex.training.eval import r2_score
from cortex.utils.device import select_device
from cortex.utils.logging import configure_logging, get_logger

log = get_logger(__name__)
NWB_REL = "000128/sub-Jenkins/sub-Jenkins_ses-full_desc-train_behavior+ecephys.nwb"
BIN_MS = 5
OUT = Path("benchmarks/training/ensemble_causal")
COMMITTED = Path("benchmarks/training/trial_aligned_causal.json")


@torch.no_grad()
def cortex_predictions(
    val_ds: TrialAlignedDataset, checkpoint: Path, device: torch.device
) -> Tensor:
    """(N_val, 2) normalized-velocity predictions of one Cortex checkpoint,
    scored at the token resolution it was trained with (as eval_trial_aligned)."""
    state = torch.load(str(checkpoint), map_location=device, weights_only=False)
    model = CortexModel(config_from_checkpoint(state.get("config"))).to(device).eval()
    load_weights(model, unwrap_state_dict(state))
    view = copy.copy(val_ds)
    view.token_bin_ms = int((state.get("protocol") or {}).get("token_bin_ms", BIN_MS))
    loader = DataLoader(view, batch_size=64, shuffle=False, collate_fn=collate_events)
    keys = ("neuron_ids", "time_bins", "values", "batch_indices")
    return torch.cat(
        [model(*(b[k].to(device) for k in keys))["behavior"].float().cpu() for b in loader]
    )


def baseline_predictions(
    kind: str,
    train_ds: TrialAlignedDataset,
    val_ds: TrialAlignedDataset,
    seeds: int,
    epochs: int,
    bin_ms: int,
    device: torch.device,
) -> list[Tensor]:
    """Per-seed val predictions of the GRU or Transformer, trained exactly as
    eval_trial_aligned.run_neural_baseline trains them (same seeds, loaders, hparams)."""

    def dense(ds: TrialAlignedDataset) -> tuple[Tensor, Tensor]:
        x = np.stack([rebin(ds.window_counts(i), bin_ms // BIN_MS) for i in range(len(ds))])
        return torch.from_numpy(x.astype(np.float32)), torch.from_numpy(ds._targets_normalized)

    (X_tr, Y_tr), (X_va, Y_va) = dense(train_ds), dense(val_ds)
    preds = []
    for seed in range(seeds):
        torch.manual_seed(seed)
        train = dense_loader(X_tr, Y_tr, batch_size=32, shuffle=True)
        val = dense_loader(X_va, Y_va, batch_size=256, shuffle=False)
        common: dict[str, Any] = {
            "n_neurons": X_tr.shape[2],
            "behavior_dim": 2,
            "epochs": epochs,
            "device": device,
        }
        if kind == "gru":
            model, _ = train_gru(train, val, hidden_dim=128, num_layers=2, **common)
        else:
            model, _ = train_transformer(
                train,
                val,
                hidden_dim=256,
                num_layers=4,
                num_heads=4,
                max_time_bins=X_tr.shape[1],
                lr=3e-4,
                **common,
            )
        model.eval()
        with torch.no_grad():
            preds.append(torch.cat([model(b.features.to(device)).cpu() for b in val]))
    return preds


def summarize(name: str, preds: list[Tensor], y: Tensor, committed: list[float]) -> dict[str, Any]:
    """Per-seed R² (checked against the committed values) and the ensemble's R²."""
    seeds = [r2_score(y, p) for p in preds]
    if committed and not np.allclose(seeds, committed, rtol=0, atol=1e-6):
        raise RuntimeError(f"{name}: per-seed R² {seeds} do not reproduce {committed}")
    return {
        "seeds_r2": seeds,
        "mean_r2": float(np.mean(seeds)),
        "std_r2": float(np.std(seeds)),
        "ensemble_r2": r2_score(y, torch.stack(preds).mean(0)),
        "n_seeds": len(preds),
        "reproduces_committed": bool(committed),
    }


def bootstrap_r2(y: np.ndarray, pred: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """R² (mean over output dims) of `pred` on each bootstrap resample of val trials.

    y, pred: (N, D); idx: (B, N) trial indices -> (B,)
    """
    yb, pb = y[idx], pred[idx]
    ss_res = ((yb - pb) ** 2).sum(1)
    ss_tot = ((yb - yb.mean(1, keepdims=True)) ** 2).sum(1)
    r2: np.ndarray = (1 - ss_res / ss_tot).mean(-1)
    return r2


def paired_intervals(
    y: Tensor, preds: dict[str, list[Tensor]], ref: str, n_boot: int, seed: int = 0
) -> dict[str, dict[str, float]]:
    """95% paired-bootstrap intervals (over val trials) of each model's R² minus
    `ref`'s, for the ensemble and for the mean of single seeds."""
    yn = y.numpy()
    idx = np.random.default_rng(seed).integers(0, len(yn), size=(n_boot, len(yn)))

    def stats(ps: list[Tensor]) -> tuple[np.ndarray, np.ndarray]:
        ens = bootstrap_r2(yn, torch.stack(ps).mean(0).numpy(), idx)
        single = np.mean([bootstrap_r2(yn, q.numpy(), idx) for q in ps], axis=0)
        return ens, single

    ref_ens, ref_single = stats(preds[ref])
    out = {}
    for name, ps in preds.items():
        if name == ref:
            continue
        ens, single = stats(ps)
        d_ens, d_single = ens - ref_ens, single - ref_single
        out[name] = {
            "ensemble_diff_lo": float(np.percentile(d_ens, 2.5)),
            "ensemble_diff_hi": float(np.percentile(d_ens, 97.5)),
            "ensemble_p_better": float((d_ens > 0).mean()),
            "single_diff_lo": float(np.percentile(d_single, 2.5)),
            "single_diff_hi": float(np.percentile(d_single, 97.5)),
        }
    return out


def _vs(res: dict[str, Any], name: str) -> str:
    iv = res["models"][name].get("vs_gru")
    if iv is None:
        return "reference"
    return f"{iv['ensemble_diff_lo']:+.4f} to {iv['ensemble_diff_hi']:+.4f}"


def write_md(res: dict[str, Any], path: Path) -> None:
    rows = [
        f"| {name} | {r['mean_r2']:.4f} ± {r['std_r2']:.4f} | **{r['ensemble_r2']:.4f}** | "
        f"{r['ensemble_r2'] - r['mean_r2']:+.4f} | {_vs(res, name)} |"
        for name, r in res["models"].items()
    ]
    path.write_text(
        "\n".join(
            [
                "# Seed ensembles (MC_Maze, causal protocol)",
                "",
                f"Measured {res['date']} on {res['device']}. Raw numbers: `{path.with_suffix('.json').name}`.",
                "",
                "Each model's val predictions are averaged over its 3 seeds and the average is",
                "scored once. Per-seed R² reproduce `trial_aligned_causal.json` exactly",
                "(checked by the script), so the averaged predictions are the committed models'.",
                "Reproduce: `python scripts/eval_ensemble.py` with the arguments in its docstring.",
                "",
                "| Model (50 ms input bins) | Mean of seeds (± std) | Ensemble of 3 | Gain "
                f"| Ensemble minus {res['reference']} ensemble, 95% CI |",
                "|---|---|---|---|---|",
                *rows,
                "",
                f"Intervals: paired bootstrap over the {res['n_val']} val trials "
                f"({res['n_boot']} resamples): every model is scored on the same resampled",
                "trials, so trial difficulty cancels. They cover val-set sampling only; seed",
                "sampling (which 3 seeds) is not in them.",
                "",
            ]
        )
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--cortex",
        nargs="+",
        action="append",
        default=[],
        metavar="NAME_THEN_CKPTS",
        help="a name, then that model's seed checkpoints; repeat per model",
    )
    p.add_argument("--data-root", default="./data")
    p.add_argument("--device", default="cpu")
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--baseline-bin-ms", type=int, default=50)
    p.add_argument("--n-boot", type=int, default=2000, help="bootstrap resamples for the CIs")
    args = p.parse_args()
    configure_logging(level="INFO")
    device = select_device(args.device)
    committed = json.loads(COMMITTED.read_text())

    train_ds, val_ds = build_trial_aligned_datasets(
        nwb_path=Path(args.data_root) / NWB_REL,
        bin_size_ms=BIN_MS,
        window_ms=600,
        target_offset_ms=0,
        post_target_ms=0,
        max_neurons=CORTEX_S.max_neurons,
        spike_value_buckets=CORTEX_S.spike_value_buckets,
    )
    y = torch.from_numpy(val_ds._targets_normalized)
    by_ckpt = {c["checkpoint"]: c["r2"] for c in committed["cortex"]}
    models: dict[str, Any] = {}
    all_preds: dict[str, list[Tensor]] = {}
    for name, *ckpts in args.cortex:
        preds = [cortex_predictions(val_ds, Path(c), device) for c in ckpts]
        models[f"Cortex-{name}"] = summarize(name, preds, y, [by_ckpt[c] for c in ckpts])
        all_preds[f"Cortex-{name}"] = preds
    suffix = "" if args.baseline_bin_ms == BIN_MS else f"_{args.baseline_bin_ms}ms"
    for kind, label in (("gru", "GRU"), ("transformer", "Transformer")):
        preds = baseline_predictions(
            kind, train_ds, val_ds, args.seeds, args.epochs, args.baseline_bin_ms, device
        )
        ref = committed.get(kind + suffix, {}).get("r2_seeds", [])
        models[label] = summarize(label, preds, y, ref if len(ref) == args.seeds else [])
        all_preds[label] = preds
        log.info(
            "ensemble", model=label, **{k: models[label][k] for k in ("mean_r2", "ensemble_r2")}
        )

    for name, iv in paired_intervals(y, all_preds, "GRU", args.n_boot).items():
        models[name]["vs_gru"] = iv
    res = {
        "reference": "GRU",
        "n_val": len(y),
        "n_boot": args.n_boot,
        "date": time.strftime("%Y-%m-%d"),
        "device": str(device),
        "baseline_bin_ms": args.baseline_bin_ms,
        "models": models,
    }
    OUT.with_suffix(".json").write_text(json.dumps(res, indent=2))
    write_md(res, OUT.with_suffix(".md"))
    log.info("ensemble_done", path=str(OUT.with_suffix(".md")))


if __name__ == "__main__":
    main()
