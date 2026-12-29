"""Render the README hero figure from the per-bin eval JSON.

Every number is read from benchmarks/training/rate_path_val.json (written by
`make eval-cortex`) and, for the GRU of Cortex's size, size_matched_gru_val.json
(scripts/size_matched_gru.py), so re-running those evals and then this script
keeps the figure true to the data. Both score the same trials with the same resamples.

    make figures

Left: per-bin pooled val R² per model; the large dot is the mean of 3 seeds,
small dots are the seeds. Right: the paired difference Cortex − model with its
95% bootstrap interval over val trials; an interval that excludes 0 is a real
difference on this val set.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_JSON = ROOT / "benchmarks" / "training" / "rate_path_val.json"
SIZE_JSON = ROOT / "benchmarks" / "training" / "size_matched_gru_val.json"
DEFAULT_OUT = ROOT / "docs" / "figures" / "hero_r2.png"

# Cortex (`make train-cortex`), then the models it is compared with.
CORTEX = "Cortex, rate path (2.90 M)"
FIRST_CORTEX = "Cortex, 5 ms train stride (2.44 M)"
LARGE_GRU = "GRU of Cortex's size"
BASELINES = (LARGE_GRU, "GRU", "Transformer, tuned", FIRST_CORTEX)
WIENER = "Wiener, 12×50 ms history"
LABELS = {
    CORTEX: "Cortex\n(2.9 M params)",
    LARGE_GRU: "GRU, same size\n(2.9 M params)",
    "GRU": "GRU, small\n(0.5 M params)",
    "Transformer, tuned": "Transformer\n(3.2 M params)",
    FIRST_CORTEX: "Cortex, first version\n(2.4 M params)",
}

# Reference categorical palette, slots 1-2 (validated adjacent pair).
CORTEX_COLOR, BASE_COLOR = "#f47230", "#257de0"
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"


def _fmt(x: float) -> str:
    return f"{x:+.3f}".replace("-", "−")


def add_large_gru(d: dict[str, Any], size: dict[str, Any]) -> None:
    """Put the size-matched report's plain GRU beside the other rows of `d`."""
    r = size["MC_Maze"]
    cortex = d["models"][CORTEX]["per_bin"]
    # The same Cortex, up to the float rounding of another thread count.
    np.testing.assert_allclose(
        r["models"]["C2"]["per_bin"]["r2_seeds"], cortex["r2_seeds"], atol=1e-4
    )
    d["models"][LARGE_GRU] = {"per_bin": r["models"]["big"]["per_bin"]}
    cortex["this_minus"][LARGE_GRU] = r["differences"]["per_bin"]["C2 - big"]


def render(d: dict[str, Any], out: Path) -> None:
    models = d["models"]
    rows = (CORTEX, *BASELINES)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "svg.hashsalt": "0"})
    fig, (ax_r2, ax_diff) = plt.subplots(
        1, 2, figsize=(10, 5.0), dpi=150, sharey=True, gridspec_kw={"width_ratios": [3, 2]}
    )
    fig.patch.set_facecolor("white")
    y = {name: i for i, name in enumerate(reversed(rows))}

    for name in rows:
        pb = models[name]["per_bin"]
        color = CORTEX_COLOR if name == CORTEX else BASE_COLOR
        ax_r2.scatter(
            pb["r2_seeds"],
            [y[name]] * len(pb["r2_seeds"]),
            s=14,
            color=color,
            alpha=0.4,
            lw=0,
            zorder=2,
        )
        ax_r2.scatter(
            pb["r2"], y[name], s=80, color=color, edgecolor="white", linewidth=2, zorder=3
        )
        ax_r2.annotate(
            f"{pb['r2']:.3f}",
            (pb["r2"], y[name]),
            xytext=(0, 9),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
            color=TEXT,
            weight="bold" if name == CORTEX else "normal",
        )

    this_minus = models[CORTEX]["per_bin"]["this_minus"]
    for name in BASELINES:
        ci = this_minus[name]
        ax_diff.errorbar(
            ci["point"],
            y[name],
            xerr=[[ci["point"] - ci["lo"]], [ci["hi"] - ci["point"]]],
            fmt="o",
            color=TEXT,
            ms=7,
            lw=2,
            capsize=4,
            capthick=2,
            zorder=3,
        )
        # Anchor the label on the interval end nearest 0, or just beside 0 if the
        # interval contains it, so the text grows away from the 0 line.
        right = ci["point"] > 0
        crosses = ci["lo"] < 0 < ci["hi"]
        ax_diff.annotate(
            f"{_fmt(ci['point'])}  [{_fmt(ci['lo'])}, {_fmt(ci['hi'])}]",
            (0 if crosses else ci["lo"] if right else ci["hi"], y[name]),
            xytext=((5 if right else -5) if crosses else 0, 9),
            textcoords="offset points",
            ha="left" if right else "right",
            va="bottom",
            fontsize=9,
            color=TEXT,
        )
    ax_diff.text(
        0,
        y[CORTEX],
        "reference",
        ha="center",
        va="center",
        fontsize=9,
        color=TEXT_2,
        bbox={"fc": "white", "ec": "none", "pad": 2},
        zorder=4,
    )
    ax_diff.axvline(0, color=TEXT_2, lw=1, ls=(0, (4, 3)), zorder=1)

    seeds = [s for n in rows for s in models[n]["per_bin"]["r2_seeds"]]
    ax_r2.set_xlim(
        np.floor(min(seeds) * 100) / 100 - 0.005, np.ceil(max(seeds) * 100) / 100 + 0.005
    )
    span = max(abs(this_minus[n][k]) for n in BASELINES for k in ("lo", "hi"))
    ax_diff.set_xlim(-span * 2, span * 2)
    ax_diff.xaxis.set_major_locator(MaxNLocator(4, symmetric=True))
    ax_r2.set_yticks(range(len(rows)), [LABELS[n] for n in reversed(rows)])
    ax_r2.set_ylim(-0.6, len(rows) - 0.4)
    ax_r2.set_xlabel("val R², hand velocity at every 5 ms bin", color=TEXT)
    ax_diff.set_xlabel("Cortex − model, 95% paired interval", color=TEXT)
    for ax in (ax_r2, ax_diff):
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color(TEXT_2)
        ax.tick_params(colors=TEXT, length=0)

    p = d["protocol"]
    wiener = models[WIENER]["per_bin"]["r2"]
    fig.suptitle(
        "MC_Maze hand-velocity decoding from motor cortex spikes, causal",
        x=0.02,
        ha="left",
        fontsize=12,
        weight="bold",
        color=TEXT,
    )
    fig.text(
        0.02,
        0.905,
        f"{p['window_ms']} ms of past spikes per prediction · {p['n_val_trials']} val trials × "
        f"{len(p['offsets_ms'])} bins · small dots = 3 seeds · Wiener filter with spike "
        f"history: {wiener:.3f}\nIntervals: {d['n_boot']} bootstrap resamples of whole val "
        "trials, the same resamples for every model",
        ha="left",
        va="top",
        fontsize=8.5,
        color=TEXT_2,
        linespacing=1.5,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    out.parent.mkdir(parents=True, exist_ok=True)
    # Strip the matplotlib version from PNG metadata so reruns are byte-stable.
    fig.savefig(out, metadata={"Software": None})
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", type=Path, default=DEFAULT_JSON)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    d = json.loads(args.input.read_text())
    add_large_gru(d, json.loads(SIZE_JSON.read_text()))
    render(d, args.output)


if __name__ == "__main__":
    main()
