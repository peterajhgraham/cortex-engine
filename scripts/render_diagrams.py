"""Draw the README and writeup flowcharts as SVG, one light and one dark file each.

    make figures

Drawn rather than written in Mermaid because GitHub puts pan and zoom buttons on
top of every Mermaid diagram. Blue marks recorded brain activity, orange marks
Cortex, and a dashed outline marks something outside this project.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from html import escape
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "docs" / "figures"

Theme = dict[str, str]
Icon = Callable[[float, float, Theme], str]

# Blue and orange match the hero figure; the neutrals match GitHub's page colors.
THEMES: dict[str, Theme] = {
    "light": {
        "text": "#1f2328",
        "muted": "#59636e",
        "card": "#f6f8fa",
        "border": "#d1d9e0",
        "line": "#818b98",
        "blue": "#257de0",
        "orange": "#f47230",
        "tint": "#fff3ec",
    },
    "dark": {
        "text": "#f0f6fc",
        "muted": "#a5adb7",
        "card": "#151b23",
        "border": "#3d444d",
        "line": "#7d8590",
        "blue": "#5aa5ff",
        "orange": "#ff8c52",
        "tint": "#271a14",
    },
}
FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', 'Noto Sans', Helvetica, Arial, sans-serif"
WIDTH = 880


def text(x: float, y: float, s: str, fill: str, size: float = 14, *, bold: bool = False) -> str:
    weight = ' font-weight="600"' if bold else ""
    return (
        f'<text x="{x:g}" y="{y:g}" fill="{fill}" font-size="{size:g}"{weight} '
        f'text-anchor="middle">{escape(s)}</text>'
    )


def line(
    x1: float, y1: float, x2: float, y2: float, stroke: str, width: float = 1.5, extra: str = ""
) -> str:
    return (
        f'<line x1="{x1:g}" y1="{y1:g}" x2="{x2:g}" y2="{y2:g}" stroke="{stroke}" '
        f'stroke-width="{width:g}" stroke-linecap="round" {extra}/>'
    )


def path(d: str, stroke: str, width: float = 1.5, extra: str = "") -> str:
    return (
        f'<path d="{d}" fill="none" stroke="{stroke}" stroke-width="{width:g}" '
        f'stroke-linecap="round" stroke-linejoin="round" {extra}/>'
    )


def dot(x: float, y: float, r: float, fill: str, extra: str = "") -> str:
    return f'<circle cx="{x:g}" cy="{y:g}" r="{r:g}" fill="{fill}" {extra}/>'


def rect(
    x: float, y: float, w: float, h: float, r: float, fill: str, stroke: str, extra: str = ""
) -> str:
    return (
        f'<rect x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" rx="{r:g}" fill="{fill}" '
        f'stroke="{stroke}" stroke-width="1.5" {extra}/>'
    )


def arrow(x1: float, y1: float, x2: float, y2: float, color: str, extra: str = "") -> str:
    """A straight connector with an open chevron at (x2, y2)."""
    a = math.atan2(y2 - y1, x2 - x1)
    (ax, ay), (bx, by) = (
        (x2 - 7 * math.cos(a + s), y2 - 7 * math.sin(a + s)) for s in (0.65, -0.65)
    )
    head = path(f"M{ax:.1f} {ay:.1f}L{x2:g} {y2:g}L{bx:.1f} {by:.1f}", color, 1.75)
    return line(x1, y1, x2, y2, color, 1.75, extra) + head


# --- Illustrations, each centered on (cx, cy) and about 100 x 56 -------------


def spikes(cx: float, cy: float, t: Theme) -> str:
    """A spike raster: one row per cell, one tick per spike."""
    rows = (
        (0, 9, 31, 36, 58, 80, 85),
        (5, 24, 44, 49, 54, 92),
        (14, 19, 40, 66, 71, 76),
        (2, 33, 61, 88, 93),
    )
    out = []
    for i, ticks in enumerate(rows):
        y = cy - 24 + 16 * i
        out.append(line(cx - 50, y + 5, cx + 50, y + 5, t["border"], 1))
        out += [line(cx - 47 + x, y - 5, cx - 47 + x, y + 4, t["blue"], 2.25) for x in ticks]
    return "".join(out)


def funnel(cx: float, cy: float, t: Theme) -> str:
    """Many spikes drawn into a few summary slots."""
    dots = ((-46, -22), (-38, -6), (-48, 8), (-36, 22), (-28, -18), (-24, 8), (-45, -8), (-30, 27))
    slots = [-21, -7, 7, 21]
    out = [
        path(
            f"M{cx + x:g} {cy + y:g}C{cx:g} {cy + y:g} {cx + 5:g} {cy + s:g} {cx + 26:g} {cy + s:g}",
            t["orange"],
            1,
            'opacity="0.45"',
        )
        for i, (x, y) in enumerate(dots)
        for s in (slots[i % 4], slots[(i + 2) % 4])
    ]
    out += [dot(cx + x, cy + y, 3, t["blue"]) for x, y in dots]
    out += [rect(cx + 27, cy + s - 5, 18, 10, 3, t["orange"], t["orange"]) for s in slots]
    return "".join(out)


def sums(cx: float, cy: float, t: Theme) -> str:
    """The spikes of each time step stacked up, and one summary under every stack."""
    out = []
    for i, count in enumerate((3, 1, 4, 2, 3)):
        x = cx - 44 + 22 * i
        out += [dot(x, cy + 6 - 10 * k, 3, t["blue"]) for k in range(count)]
        out.append(rect(x - 7, cy + 18, 14, 10, 3, t["orange"], t["orange"]))
    return "".join(out)


def chain(cx: float, cy: float, t: Theme) -> str:
    """Summaries read left to right, the memory carried from each step to the next."""
    out = []
    for i in range(4):
        x = cx - 45 + 30 * i
        out.append(rect(x - 7, cy + 18, 14, 10, 3, t["orange"], t["orange"]))
        out.append(line(x, cy + 14, x, cy + 2, t["orange"], 1, 'opacity="0.45"'))
        out.append(dot(x, cy - 8, 7, t["orange"], f'fill-opacity="{0.25 * (i + 1):g}"'))
        if i:
            out.append(arrow(x - 21, cy - 8, x - 10, cy - 8, t["line"]))
    return "".join(out)


def hand_motion(cx: float, cy: float, t: Theme) -> str:
    """The path of a hand so far, and its predicted speed and direction."""
    trail = path(
        f"M{cx - 44:g} {cy + 22:g}C{cx - 34:g} {cy - 12:g} {cx - 14:g} {cy + 24:g} {cx:g} {cy + 4:g}",
        t["line"],
        2,
        'stroke-dasharray="0.1 6"',
    )
    ring = dot(cx, cy + 4, 9, t["orange"], 'opacity="0.2"')
    return (
        trail
        + ring
        + dot(cx, cy + 4, 4.5, t["orange"])
        + arrow(cx + 5, cy, cx + 40, cy - 24, t["orange"])
    )


def devices(cx: float, cy: float, t: Theme) -> str:
    """A cursor and a robotic arm."""
    x, y = cx - 42, cy - 15
    cursor = (
        f'<path d="M{x:g} {y:g}v26l7 -6.5l4.5 10.5l5 -2.2l-4.5 -10.3h9.5z" fill="{t["muted"]}" '
        f'stroke="{t["muted"]}" stroke-width="1.5" stroke-linejoin="round"/>'
    )
    joints = ((cx + 12, cy + 20), (cx + 8, cy - 6), (cx + 32, cy - 18))
    (ax, ay), (bx, by), (hx, hy) = joints
    arm = path(f"M{ax:g} {ay:g}L{bx:g} {by:g}L{hx:g} {hy:g}", t["muted"], 4)
    base = line(ax - 11, ay + 5, ax + 11, ay + 5, t["muted"], 4)
    grip = path(
        f"M{hx + 12:g} {hy - 6:g}L{hx + 4:g} {hy - 5:g}L{hx:g} {hy:g}L{hx + 5:g} {hy + 6:g}"
        f"L{hx + 13:g} {hy + 5:g}",
        t["muted"],
        2.5,
    )
    pins = "".join(
        dot(px, py, 3.5, t["card"], f'stroke="{t["muted"]}" stroke-width="2"')
        for px, py in joints[:2]
    )
    return cursor + arm + base + grip + pins


def tokens(cx: float, cy: float, t: Theme) -> str:
    """A list of tokens: which cell, when, how many."""
    out = []
    for i, (when, count) in enumerate(((12, 1), (30, 3), (20, 2))):
        y = cy - 25 + 18 * i
        out.append(rect(cx - 50, y, 100, 14, 4, "none", t["border"]))
        out.append(dot(cx - 40, y + 7, 3.5, t["blue"]))
        out.append(line(cx - 26, y + 7, cx + 14, y + 7, t["border"], 2))
        out.append(line(cx - 26 + when, y + 4, cx - 26 + when, y + 10, t["blue"], 2.25))
        out += [
            line(cx + 26 + 6 * k, y + 4, cx + 26 + 6 * k, y + 10, t["blue"], 2.25)
            for k in range(count)
        ]
    return "".join(out)


def velocity(cx: float, cy: float, t: Theme) -> str:
    """One arrow split into its sideways and up-down parts."""
    x, y = cx - 28, cy + 24
    tip_x, tip_y = cx + 28, cy - 20
    dash = 'stroke-dasharray="3 4"'
    return (
        line(x, y, tip_x + 8, y, t["line"])
        + line(x, y, x, tip_y - 6, t["line"])
        + line(tip_x, tip_y, tip_x, y, t["line"], 1.25, dash)
        + line(x, tip_y, tip_x, tip_y, t["line"], 1.25, dash)
        + arrow(x, y, tip_x, tip_y, t["orange"])
        + dot(x, y, 4, t["orange"])
    )


# --- Diagrams: each returns (height, body) ------------------------------------


def card_row(cards: tuple[tuple[str, str, str, Icon, str], ...], t: Theme) -> tuple[int, str]:
    """Four illustrated cards joined left to right. Style: plain, cortex or outside."""
    w, h, gap = 190, 188, 39
    out = []
    for i, (title, first, second, icon, style) in enumerate(cards):
        x = 1.5 + i * (w + gap)
        cx = x + w / 2
        fill, stroke = (t["tint"], t["orange"]) if style == "cortex" else (t["card"], t["border"])
        if style == "outside":
            fill, stroke = "none", t["line"]
        out.append(
            rect(
                x, 2, w, h, 14, fill, stroke, 'stroke-dasharray="5 5"' if style == "outside" else ""
            )
        )
        out.append(icon(cx, 54, t))
        out.append(text(cx, 121, title, t["text"], 17, bold=True))
        out.append(text(cx, 146, first, t["muted"], 14.5))
        out.append(text(cx, 166, second, t["muted"], 14.5))
        if i:
            out.append(arrow(x - gap + 7, 96, x - 8, 96, t["line"]))
    return h + 4, "".join(out)


def overview(t: Theme) -> tuple[int, str]:
    return card_row(
        (
            ("Brain cells fire", "recorded by", "electrodes", spikes, "plain"),
            ("Cortex-Engine", "reads the last", "0.6 seconds", funnel, "cortex"),
            ("Prediction", "how fast the hand", "moves, and which way", hand_motion, "plain"),
            ("What it could drive", "a cursor or", "a robotic arm", devices, "outside"),
        ),
        t,
    )


def model_steps(t: Theme) -> tuple[int, str]:
    return card_row(
        (
            ("1. List the spikes", "which cell, when,", "how many", tokens, "plain"),
            ("2. Add them up", "one summary for", "every 50 ms", sums, "plain"),
            ("3. Read in order", "oldest to newest, with", "a running memory", chain, "plain"),
            ("4. Predict", "hand speed", "and direction", velocity, "plain"),
        ),
        t,
    )


def model_layers(t: Theme) -> tuple[int, str]:
    """The model's layers, top to bottom, with what each one passes on."""
    rows = (
        ("Spike events", "neuron_id, time_bin, value", "E events", "blue"),
        (
            "Rate path",
            "neuron vectors × spike counts, summed per 50 ms bin, + position",
            "12 steps",
            "blue",
        ),
        (
            "Recurrent block × 3",
            "LayerNorm → one-way GRU → LayerNorm → MLP, with residuals",
            "12 steps",
            "orange",
        ),
        ("Readout", "LayerNorm → linear, on the last step only", "velocity (x, y)", "orange"),
    )
    w, h, gap, x = 640, 64, 30, 120
    out = []
    for i, (title, body, shape, color) in enumerate(rows):
        y = 2 + i * (h + gap)
        out.append(rect(x, y, w, h, 12, t["card"], t["border"]))
        out.append(line(x + 16, y + 16, x + 16, y + h - 16, t[color], 4))
        left = 'text-anchor="middle"', 'text-anchor="start"'
        out.append(text(x + 32, y + 27, title, t["text"], 16, bold=True).replace(*left))
        out.append(text(x + 32, y + 48, body, t["muted"], 13.5).replace(*left))
        out.append(rect(x + w - 134, y + 18, 118, 28, 14, "none", t[color]))
        out.append(text(x + w - 75, y + 37, shape, t["text"], 13.5))
        if i:
            out.append(arrow(x + w / 2, y - gap + 5, x + w / 2, y - 6, t["line"]))
    return len(rows) * (h + gap) - gap + 4, "".join(out)


def request_path(t: Theme) -> tuple[int, str]:
    """One request through the server: the answer returns above, errors below."""
    stages = (
        ("Client", ("REST /decode or", "WebSocket /stream"), ()),
        ("Validate", ("schema and", "embedding bounds"), ("422 invalid",)),
        (
            "Scheduler",
            ("earliest deadline first,", "batches up to 32"),
            ("429 queue full", "503 not running", "504 timed out"),
        ),
        (
            "Inference worker",
            ("1 thread, 1 GPU stream,", "split per request"),
            ("500 batch failed",),
        ),
    )
    w, h, gap, top = 190, 104, 39, 52
    centers = [1.5 + i * (w + gap) + w / 2 for i in range(len(stages))]
    first, last = centers[0], centers[-1]
    out = [
        path(
            f"M{last:g} {top - 7}V34Q{last:g} 22 {last - 12:g} 22H{first + 12:g}Q{first:g} 22 {first:g} 34",
            t["orange"],
            1.75,
        ),
        arrow(first, 34, first, top - 8, t["orange"]),
        rect((first + last) / 2 - 74, 8, 148, 28, 14, t["tint"], t["orange"]),
        text((first + last) / 2, 27, "hand velocity (x, y)", t["text"], 13.5),
    ]
    bottom = top + h
    rail = bottom + 124
    dash = 'stroke-dasharray="4 5"'
    for i, ((title, body, errors), cx) in enumerate(zip(stages, centers, strict=True)):
        x = cx - w / 2
        fill, stroke = (t["tint"], t["orange"]) if i == 3 else (t["card"], t["border"])
        out.append(rect(x, top, w, h, 14, fill, stroke))
        out.append(text(cx, top + 34, title, t["text"], 17, bold=True))
        out += [text(cx, top + 60 + 20 * k, s, t["muted"], 14) for k, s in enumerate(body)]
        if i:
            out.append(arrow(x - gap + 7, top + h / 2, x - 8, top + h / 2, t["line"]))
            out.append(line(cx, bottom + 8, cx, rail, t["line"], 1.5, dash))
        for k, s in enumerate(errors):
            y = bottom + 20 + 32 * k
            out.append(
                f'<rect x="{cx - 66:g}" y="{y:g}" width="132" height="26" rx="13" fill="{t["card"]}" stroke="{t["border"]}" stroke-width="1.5"/>'
            )
            out.append(text(cx, y + 17.5, s, t["muted"], 13))
    out.append(
        path(
            f"M{last:g} {rail}H{first + 12:g}Q{first:g} {rail} {first:g} {rail - 12}",
            t["line"],
            1.5,
            dash,
        )
    )
    out.append(arrow(first, rail - 12, first, bottom + 8, t["line"], dash))
    out.append(
        text(
            (first + last) / 2,
            rail + 24,
            "Errors go back to the client. A failed batch doesn't stop the next one.",
            t["muted"],
            13.5,
        )
    )
    return rail + 34, "".join(out)


DIAGRAMS: dict[str, tuple[str, Callable[[Theme], tuple[int, str]]]] = {
    "flow_overview": ("From brain cells to a predicted hand movement", overview),
    "flow_model_steps": ("How the model works, in four steps", model_steps),
    "flow_model_layers": ("The model's layers", model_layers),
    "flow_request": ("How a request moves through the server", request_path),
}


def main() -> None:
    for name, (title, draw) in DIAGRAMS.items():
        for theme, colors in THEMES.items():
            height, body = draw(colors)
            out = OUT / f"{name}_{theme}.svg"
            out.write_text(
                f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {height}" '
                f'width="{WIDTH}" height="{height}" role="img" font-family="{FONT}">'
                f"<title>{escape(title)}</title>{body}</svg>\n".replace("><", ">\n<")
            )
            print(f"wrote {out.relative_to(OUT.parent.parent)}")


if __name__ == "__main__":
    main()
