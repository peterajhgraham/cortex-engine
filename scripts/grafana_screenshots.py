"""Drive realistic traffic at a running engine and capture the Grafana dashboards.

Two subcommands, run against the compose stack (`make docker-up-cpu`):

  traffic   Closed-loop HTTP clients with exponential think time, stepped
            through a profile that goes from light load, through saturation,
            to a burst and back down. About 0.4% of requests carry an
            out-of-range neuron id, so the error panel shows real 422s.
            Prints the start and end Unix times to pass to `capture`.

  capture   Opens each dashboard over a fixed time range in headless Chromium
            and writes 2x PNGs to docs/figures/grafana_<uid>.png.

The screenshots are styled to match peterajhgraham.com (sage paper, ink, pine
accent; Newsreader for titles, JetBrains Mono for labels and numbers). Series
colours and thresholds live in the dashboard JSON, so they show in the live
stack too. Grafana has no custom-theme setting, so the page background, fonts
and the editorial header are a stylesheet injected only at capture time; the
data in every panel is what Grafana rendered.

Usage
-----
  python scripts/grafana_screenshots.py traffic
  python scripts/grafana_screenshots.py capture --start 1766174400 --end 1766175200 \\
      --subtitle "Cortex-S, random weights, 4-core CPU"

Needs httpx (traffic) and playwright with a Chromium build (capture).
"""

from __future__ import annotations

import argparse
import asyncio
import random
import time
from dataclasses import dataclass, field
from pathlib import Path

FIGURES = Path(__file__).resolve().parent.parent / "docs" / "figures"

# (clients, seconds, mean think time in seconds)
PROFILE: list[tuple[int, int, float]] = [
    (4, 90, 0.5),
    (8, 120, 0.5),
    (14, 150, 0.4),
    (24, 120, 0.25),
    (40, 60, 0.2),
    (12, 120, 0.5),
    (6, 120, 0.5),
]
BAD_REQUEST_FRACTION = 0.004
NUM_NEURONS = 256
NUM_TIME_BINS = 120

# peterajhgraham.com design tokens
BG, INK, ACCENT = "#dfe8df", "#0a0a0a", "#2d5c3e"
MUTE, RULE = "#6f776f", "#b8c9b8"

DASHBOARDS: dict[str, tuple[str, str, int]] = {
    # uid: (plain title word, italic accent word, viewport height)
    "cortex-traffic": ("Traffic", "& load", 940),
    "cortex-latency": ("Latency", "analysis", 940),
    "cortex-resources": ("Resources", "& memory", 860),
}


# ── traffic ──────────────────────────────────────────────────────────────────
@dataclass
class StageStats:
    latencies: list[float] = field(default_factory=list)
    codes: dict[str, int] = field(default_factory=dict)


def _payload(i: int, bad: bool) -> dict[str, object]:
    events = [
        {
            "neuron_id": random.randrange(NUM_NEURONS),
            "time_bin": random.randrange(NUM_TIME_BINS),
            "value": random.randint(1, 7),
        }
        for _ in range(random.randint(50, 150))
    ]
    if bad:
        events[0]["neuron_id"] = 100_000
    return {"request_id": f"r{i}", "session_id": f"s{i % 32}", "events": events}


async def _client(client: object, base: str, stop: float, think: float, stats: StageStats) -> None:
    import httpx

    assert isinstance(client, httpx.AsyncClient)
    i = 0
    while time.time() < stop:
        i += 1
        t0 = time.perf_counter()
        try:
            r = await client.post(
                f"{base}/decode", json=_payload(i, random.random() < BAD_REQUEST_FRACTION)
            )
            key = str(r.status_code)
            if r.status_code == 200:
                stats.latencies.append(time.perf_counter() - t0)
        except httpx.HTTPError as e:
            key = type(e).__name__
        stats.codes[key] = stats.codes.get(key, 0) + 1
        await asyncio.sleep(random.expovariate(1 / think))


async def _traffic(base: str) -> None:
    import httpx

    start = int(time.time())
    async with httpx.AsyncClient(timeout=5, limits=httpx.Limits(max_connections=256)) as client:
        for clients, seconds, think in PROFILE:
            stats = StageStats()
            stop = time.time() + seconds
            await asyncio.gather(
                *(_client(client, base, stop, think, stats) for _ in range(clients))
            )
            lat = sorted(stats.latencies) or [0.0]
            print(
                f"{clients:>3} clients  {sum(stats.codes.values()) / seconds:6.1f} req/s  "
                f"p50 {lat[len(lat) // 2] * 1e3:6.1f} ms  p99 {lat[int(len(lat) * 0.99)] * 1e3:7.1f} ms  "
                f"{stats.codes}",
                flush=True,
            )
    print(f"--start {start} --end {int(time.time())}")


# ── capture ──────────────────────────────────────────────────────────────────
FONT_CSS = (
    "https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500"
    "&family=Newsreader:ital,opsz,wght@0,6..72,400;1,6..72,400&display=block"
)
# Grafana draws axis labels on canvas with its theme font (Inter), which CSS
# cannot restyle, so the capture serves JetBrains Mono in place of Inter's files.
MONO_TTF = (
    "https://fonts.gstatic.com/s/jetbrainsmono/v24/"
    "tDbY2o-flEEny0FZhsfKu5WU4zr3E_BX0PnT8RD8yKxjPQ.ttf"
)
STYLE = f"""
html, body, .main-view, [class*="page-container"], [class*="page-wrapper"],
[class*="canvas-content"], [class*="scroll-container"] {{ background: {BG} !important; }}
body {{ color: {INK}; }}
section[data-testid*="Panel header"] {{
  background: transparent !important; border: 0 !important; box-shadow: none !important;
  border-top: 1px solid {RULE} !important; border-radius: 0 !important;
}}
section[data-testid*="Panel header"] h2 {{
  font-family: 'Newsreader', serif !important; font-size: 19px !important;
  font-weight: 400 !important; color: {INK} !important; letter-spacing: 0 !important;
}}
section[data-testid*="Panel header"] header {{ padding-left: 0 !important; }}
[class*="panel-content"] {{ padding-left: 0 !important; }}
[data-testid*="Panel header"] [class*="titleItem"] svg {{ color: {MUTE} !important; }}
[class*="LegendLabel"], [class*="legend"] button, [class*="legend"] div {{
  color: {INK} !important; font-size: 12px !important;
}}
.cortex-head {{ padding: 4px 0 10px 0; font-family: 'JetBrains Mono', monospace; color: {INK}; }}
.cortex-head .nav {{
  display: flex; justify-content: space-between; font-size: 12.5px; color: {ACCENT};
  padding-bottom: 14px; border-bottom: 1px solid {RULE};
}}
.cortex-head .nav span:last-child {{ color: {MUTE}; }}
.cortex-head h1 {{
  font-family: 'Newsreader', serif; font-weight: 400; font-size: 54px; line-height: 1;
  letter-spacing: -0.015em; margin: 30px 0 12px 0; color: {INK};
}}
.cortex-head h1 em {{ color: {ACCENT}; font-style: italic; }}
.cortex-head .sub {{ font-size: 12px; color: {MUTE}; letter-spacing: 0.02em; }}
"""


def _header_js(title: str, accent: str, subtitle: str) -> str:
    return f"""
    () => {{
      const host = document.querySelector('[class*="canvas-content"]');
      const head = document.createElement('div');
      head.className = 'cortex-head';
      head.innerHTML = `<div class="nav"><span>&#x2297; cortex-engine</span>
        <span>observability / grafana</span></div>
        <h1>{title} <em>{accent}</em></h1><div class="sub">{subtitle}</div>`;
      host.prepend(head);
    }}"""


async def _capture(
    grafana: str, auth: tuple[str, str], start: int, end: int, subtitle: str, uids: list[str]
) -> None:
    from playwright.async_api import async_playwright

    FIGURES.mkdir(parents=True, exist_ok=True)
    window = f"{time.strftime('%H:%M', time.gmtime(start))}–{time.strftime('%H:%M', time.gmtime(end))} UTC"
    async with async_playwright() as pw:
        browser = await pw.chromium.launch()
        # Grafana draws axes in the browser's timezone; the subtitle window is UTC.
        context = await browser.new_context(device_scale_factor=2, timezone_id="UTC")
        # Sets the session cookie without the first-login password prompt.
        resp = await context.request.post(
            f"{grafana}/login", data={"user": auth[0], "password": auth[1]}
        )
        if not resp.ok:
            raise SystemExit(f"Grafana login failed: HTTP {resp.status}")
        mono = await (await context.request.get(MONO_TTF)).body()
        await context.route(
            "**/public/fonts/inter/*",
            lambda route: route.fulfill(body=mono, content_type="font/ttf"),
        )
        for uid in uids:
            title, accent, height = DASHBOARDS[uid]
            page = await context.new_page()
            await page.set_viewport_size({"width": 1600, "height": height})
            url = f"{grafana}/d/{uid}?kiosk&theme=light&from={start * 1000}&to={end * 1000}"
            await page.goto(url, wait_until="networkidle")
            await page.wait_for_selector('[class*="canvas-content"] .react-grid-layout')
            await page.add_style_tag(url=FONT_CSS)
            await page.add_style_tag(content=STYLE)
            await page.evaluate(_header_js(title, accent, f"{subtitle} · {window}"))
            await page.evaluate(
                "Promise.all([document.fonts.load('12px Inter'),"
                " document.fonts.load('19px Newsreader'),"
                " document.fonts.load('italic 54px Newsreader'),"
                " document.fonts.load('12px \"JetBrains Mono\"')])"
            )
            # Redraw canvases with the swapped font.
            await page.set_viewport_size({"width": 1601, "height": height})
            await page.wait_for_timeout(500)
            await page.set_viewport_size({"width": 1600, "height": height})
            await page.wait_for_load_state("networkidle")
            await page.wait_for_timeout(1500)
            out = FIGURES / f"grafana_{uid.removeprefix('cortex-')}.png"
            # Crop to the panels: no empty canvas below the last row.
            bottom = await page.evaluate(
                "document.querySelector('.react-grid-layout').getBoundingClientRect().bottom"
            )
            await page.screenshot(
                path=str(out), clip={"x": 0, "y": 0, "width": 1600, "height": bottom + 16}
            )
            print(f"wrote {out}")
            await page.close()
        await browser.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("traffic")
    t.add_argument("--url", default="http://localhost:8080")
    c = sub.add_parser("capture")
    c.add_argument("--grafana", default="http://localhost:3000")
    c.add_argument("--user", default="admin")
    c.add_argument("--password", default="admin", help="compose default")
    c.add_argument("--start", type=int, required=True, help="Unix seconds")
    c.add_argument("--end", type=int, required=True, help="Unix seconds")
    c.add_argument("--subtitle", default="Cortex-S on CPU")
    c.add_argument("--dashboards", nargs="+", default=list(DASHBOARDS), choices=list(DASHBOARDS))
    args = parser.parse_args()
    if args.cmd == "traffic":
        asyncio.run(_traffic(args.url))
    else:
        asyncio.run(
            _capture(
                args.grafana,
                (args.user, args.password),
                args.start,
                args.end,
                args.subtitle,
                args.dashboards,
            )
        )


if __name__ == "__main__":
    main()
