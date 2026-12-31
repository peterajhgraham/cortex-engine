"""Fetch four more days of the MC_Maze monkey and task (DANDI 000070) as binned arrays.

The files are 14 GB, most of it field potentials. This reads only the spike times, the
hand position and the trials table over HTTP range requests, and keeps 5 ms spike counts,
hand velocity and trial spans, one .npz per day.

    python scripts/fetch_other_days.py            # -> data/000070/<date>.npz

The days are 2009-09-12, -16, -18 and -23. The NLB recordings are 2009-09-25 (MC_Maze),
-28 (Small), -29 (Medium) and 2009-10-06 (Large), so no trial appears in both. Units here
are threshold crossings of the 192 electrodes, not sorted neurons as in the NLB files.
"""

from __future__ import annotations

import argparse
import io
import json
import urllib.request
from pathlib import Path

import h5py
import numpy as np

from cortex.data.nlb import bin_spike_trains, velocity_on_bin_grid
from cortex.utils.logging import get_logger

log = get_logger(__name__)

API = "https://api.dandiarchive.org/api"
DANDISET, VERSION = "000070", "draft"
DAYS = ("20090912", "20090916", "20090918", "20090923")
NLB_DAYS = ("20090925", "20090928", "20090929", "20091006")
BIN_MS = 5
BLOCK = 1 << 20
RETRIES = 4


class RangeFile(io.RawIOBase):
    """Read-only HTTP file for h5py: small reads go through cached 1 MiB blocks."""

    def __init__(self, url: str, size: int) -> None:
        self.url, self.size, self.pos, self.fetched = url, size, 0, 0
        self.blocks: dict[int, bytes] = {}

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.size}[whence]
        self.pos = base + offset
        return self.pos

    def _fetch(self, lo: int, hi: int) -> bytes:
        request = urllib.request.Request(self.url, headers={"Range": f"bytes={lo}-{hi - 1}"})
        for attempt in range(RETRIES):
            try:
                data: bytes = urllib.request.urlopen(request, timeout=60).read()
                break
            except OSError:
                if attempt == RETRIES - 1:
                    raise
        self.fetched += len(data)
        return data

    def readinto(self, buffer: memoryview) -> int:  # type: ignore[override]
        n = min(len(buffer), self.size - self.pos)
        if n <= 0:
            return 0
        lo, hi = self.pos, self.pos + n
        if n > 4 * BLOCK:
            data = self._fetch(lo, hi)
        else:
            wanted = range(lo // BLOCK, (hi - 1) // BLOCK + 1)
            for i in wanted:
                if i not in self.blocks:
                    self.blocks[i] = self._fetch(i * BLOCK, min((i + 1) * BLOCK, self.size))
            data = b"".join(self.blocks[i] for i in wanted)[lo - wanted[0] * BLOCK :][:n]
        buffer[:n] = data
        self.pos += n
        return n


def open_day(day: str) -> RangeFile:
    listing = f"{API}/dandisets/{DANDISET}/versions/{VERSION}/assets/?page_size=100"
    assets = json.load(urllib.request.urlopen(listing))["results"]
    (asset,) = (a for a in assets if f"sub-Jenkins_ses-{day}_" in a["path"])
    head = urllib.request.Request(f"{API}/assets/{asset['asset_id']}/download/", method="HEAD")
    return RangeFile(urllib.request.urlopen(head).geturl(), asset["size"])


def hand_velocity(position: np.ndarray, times_s: np.ndarray) -> np.ndarray:
    """(M, 2) velocity of (M, 2) positions, NaN across gaps in the recording."""
    gaps = np.flatnonzero(np.diff(times_s) > 1.5 * np.median(np.diff(times_s))) + 1
    out = np.full(position.shape, np.nan, np.float32)
    for part in np.split(np.arange(len(times_s)), gaps):
        if len(part) > 2:
            out[part] = np.gradient(position[part], times_s[part], axis=0)
    return out


def fetch(day: str, out: Path) -> None:
    remote = open_day(day)
    with h5py.File(remote, "r") as f:
        started = f["session_start_time"][()].decode()[:10].replace("-", "")
        if started != day or started in NLB_DAYS:
            raise ValueError(f"{day}: the file says it was recorded on {started}")
        hand = f["processing/behavior/Position/Hand"]
        times = hand["timestamps"][()]
        velocity = hand_velocity(hand["data"][()], times)
        spikes = np.split(f["units/spike_times"][()], f["units/spike_times_index"][()][:-1])
        trials = f["intervals/trials"]
        spans_s = np.stack([trials["start_time"][()], trials["stop_time"][()]], axis=1)
        keep = (trials["task_success"][()] == 1) & (trials["discard_trial"][()] == 0)
    t0, size_s = float(times[0]), BIN_MS / 1000
    n_bins = int((times[-1] - t0) / size_s)
    counts = bin_spike_trains(spikes, n_bins, size_s, t0)
    np.savez_compressed(
        out,
        counts=np.minimum(counts, 255).astype(np.uint8),
        velocity=velocity_on_bin_grid(velocity, times, t0, n_bins, size_s),
        trial_spans=np.round((spans_s - t0) / size_s).astype(np.int64),
        trial_ok=keep,
    )
    log.info("day_written", day=day, mb_read=round(remote.fetched / 1e6), path=str(out))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--data-root", type=Path, default=Path("data"))
    p.add_argument("--days", nargs="+", choices=DAYS, default=list(DAYS))
    args = p.parse_args()
    root = args.data_root / DANDISET
    root.mkdir(parents=True, exist_ok=True)
    for day in args.days:
        if not (root / f"{day}.npz").exists():
            fetch(day, root / f"{day}.npz")


if __name__ == "__main__":
    main()
