"""Render the README hero figure from the per-bin eval JSON.

Every number is read from benchmarks/training/cortex_val.json (written by
`make eval-cortex`), so re-running that eval and then this script keeps the figure
true to the data.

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
DEFAULT_JSON = ROOT / "benchmarks" / "training" / "cortex_val.json"
DEFAULT_OUT = ROOT / "docs" / "figures" / "hero_r2.png"

# Cortex (`make train-cortex`), then the models it is compared with.
CORTEX = "Cortex"
FIRST_CORTEX = "Cortex, first version"
LARGE_GRU = "GRU of Cortex's size, trained the same way"
BASELINES = (LARGE_GRU, "GRU, small", "Transformer", FIRST_CORTEX)
WIENER = "Wiener filter"
LABELS = {
    CORTEX: "Cortex\n(2.9 M params)",
    LARGE_GRU: "GRU, same size\nand training (2.9 M)",
    "GRU, small": "GRU, small\n(0.5 M params)",
    "Transformer": "Transformer\n(3.2 M params)",
    FIRST_CORTEX: "Cortex, first version\n(2.4 M params)",
}

# Reference categorical palette, slots 1-2 (validated adjacent pair).
CORTEX_COLOR, BASE_COLOR = "#f47230", "#257de0"
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"


def _fmt(x: float) -> str:
    return f"{x:+.3f}".replace("-", "−")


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

    this_minus = {name: models[name]["per_bin"]["cortex_minus_this"] for name in BASELINES}
    for name, ci in this_minus.items():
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
        f"{d['window_ms']} ms of past spikes per prediction · {d['n_val_trials']} val trials × "
        f"{d['offsets_per_trial']} bins · small dots = 3 seeds · Wiener filter with spike "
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
    render(json.loads(args.input.read_text()), args.output)


if __name__ == "__main__":
    main()
