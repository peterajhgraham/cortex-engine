"""Render the README hero figure from the causal-protocol eval JSON.

Every point is computed from benchmarks/training/trial_aligned_causal.json, so
re-running `make eval` and then this script keeps the figure true to the data.

    make figures

Points are the mean val R² over seeds; error bars are the seed std (ddof=0, the
convention the JSON's r2_std uses); small dots are the individual seeds. Rows
without seeds are single fits and have no error bar.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_JSON = ROOT / "benchmarks" / "training" / "trial_aligned_causal.json"
DEFAULT_OUT = ROOT / "docs" / "figures" / "hero_r2.png"

# Reference categorical palette, slots 1-2 (validated adjacent pair).
BIN_COLOR = {5: "#257de0", 50: "#f47230"}
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"
# Checkpoints of the selected recipe (`make train-xs`); their value labels are bold.
SELECTED = "cortex_xs_l32l2_tok50_seed"


@dataclass
class Point:
    seeds: list[float] = field(default_factory=list)

    @property
    def mean(self) -> float:
        return float(np.mean(self.seeds))

    @property
    def std(self) -> float:
        return float(np.std(self.seeds)) if len(self.seeds) > 1 else 0.0


def collect(d: dict[str, Any]) -> dict[str, dict[int, Point]]:
    """model label -> input bin (ms) -> seed values, in display order.

    Cortex rows are labelled by model and size, so the selected recipe and the
    larger XS it replaced are separate rows.
    """
    rows: dict[str, dict[int, Point]] = defaultdict(dict)

    def seeds(entry: dict[str, Any]) -> list[float]:
        return list(entry.get("r2_seeds") or [entry["r2"]])

    wh = d["wiener_history"]
    wiener = f"Wiener filter\n({wh['n_history_bins']}×50 ms history)"
    rows[wiener][50] = Point([wh["r2"]])
    for key, name in (("gru", "GRU"), ("transformer", "Transformer")):
        label = f"{name}\n({d[key]['n_params'] / 1e6:.1f} M)"
        rows[label][5] = Point(seeds(d[key]))
        if f"{key}_50ms" in d:
            rows[label][d[f"{key}_50ms"].get("bin_ms", 50)] = Point(seeds(d[f"{key}_50ms"]))
    for c in sorted(d["cortex"], key=lambda c: -c["params_M"]):
        label = f"{c['model']}\n({c['params_M']:.1f} M)"
        rows[label].setdefault(c["token_bin_ms"], Point()).seeds.append(c["r2"])
    return rows


def selected_label(d: dict[str, Any]) -> str | None:
    """The row label of the selected recipe's checkpoints, if they were scored."""
    for c in d["cortex"]:
        if SELECTED in c.get("checkpoint", ""):
            return f"{c['model']}\n({c['params_M']:.1f} M)"
    return None


def render(d: dict[str, Any], out: Path) -> None:
    rows = collect(d)
    selected = selected_label(d)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "svg.hashsalt": "0"})
    fig, ax = plt.subplots(figsize=(9, 4.6), dpi=150)
    fig.patch.set_facecolor("white")

    offsets = {5: -0.13, 50: 0.13}
    for i, (label, by_bin) in enumerate(rows.items()):
        for bin_ms, p in sorted(by_bin.items()):
            x = i + offsets[bin_ms]
            color = BIN_COLOR[bin_ms]
            if len(p.seeds) > 1:
                ax.scatter(
                    [x] * len(p.seeds), p.seeds, s=12, color=color, alpha=0.35, lw=0, zorder=2
                )
                ax.errorbar(
                    x, p.mean, yerr=p.std, color=color, lw=2, capsize=4, capthick=2, zorder=3
                )
            ax.scatter(x, p.mean, s=64, color=color, edgecolor="white", linewidth=2, zorder=4)
            ax.annotate(
                f"{p.mean:.3f}",
                (x, p.mean),
                xytext=(-9 if bin_ms == 5 else 9, 0),
                textcoords="offset points",
                ha="right" if bin_ms == 5 else "left",
                va="center",
                fontsize=8.5,
                color=TEXT,
                weight="bold" if label == selected else "normal",
            )

    wm = d["wiener_mean_rate"]["r2"]
    ax.axhline(wm, color=TEXT_2, lw=1, ls=(0, (4, 3)), zorder=1)
    ax.text(
        len(rows) - 0.5,
        wm,
        f"Wiener, mean rates  {wm:.3f}",
        ha="right",
        va="bottom",
        fontsize=8.5,
        color=TEXT_2,
    )

    ax.set_xticks(range(len(rows)), list(rows))
    ax.set_xlim(-0.5, len(rows) - 0.5)
    lo = min(min(min(p.seeds) for p in b.values()) for b in rows.values())
    hi = max(max(max(p.seeds) for p in b.values()) for b in rows.values())
    ax.set_ylim(np.floor(min(lo, wm) * 50) / 50 - 0.01, np.ceil(hi * 50) / 50 + 0.01)
    ax.set_ylabel("val R²  (hand velocity)", color=TEXT)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(TEXT_2)
    ax.tick_params(colors=TEXT, length=0)

    handles = [
        plt.Line2D(
            [], [], marker="o", ls="", color=BIN_COLOR[b], markersize=8, label=f"{b} ms input bins"
        )
        for b in (5, 50)
    ]
    ax.legend(handles=handles, loc="upper left", frameon=False, ncol=2, fontsize=9)
    p = d["protocol"]
    fig.suptitle(
        "MC_Maze hand-velocity decoding, causal protocol",
        x=0.06,
        ha="left",
        fontsize=12,
        weight="bold",
        color=TEXT,
    )
    ax.set_title(
        f"{p['window_ms']} ms window ending at movement onset · {d['n_train']} train / "
        f"{d['n_val']} val trials · mean ± seed std, dots = seeds",
        loc="left",
        fontsize=9,
        color=TEXT_2,
    )
    fig.tight_layout()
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
