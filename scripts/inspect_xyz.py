"""Task 0: structural inspection of a large .xyz/.csv point cloud export.

Stdlib only, seek-based sampling. Never reads the whole file.

Usage: python scripts/inspect_xyz.py test.xyz [--probes 24] [--probe-bytes 4000000]
"""

from __future__ import annotations

import argparse
import math
import os
from collections import Counter
from dataclasses import dataclass, field


@dataclass
class Stats:
    n: int = 0
    lo: float = math.inf
    hi: float = -math.inf
    total: float = 0.0
    nonfinite: int = 0

    def add(self, v: float) -> None:
        if not math.isfinite(v):
            self.nonfinite += 1
            return
        self.n += 1
        self.total += v
        if v < self.lo:
            self.lo = v
        if v > self.hi:
            self.hi = v

    @property
    def mean(self) -> float:
        return self.total / self.n if self.n else float("nan")


@dataclass
class Probe:
    offset: int
    frames: Counter = field(default_factory=Counter)
    lines: int = 0
    bytes_used: int = 0


def read_header(path: str) -> tuple[str, str]:
    with open(path, "rb") as fh:
        first = fh.readline().decode("utf-8", "replace").rstrip("\r\n")
        second = fh.readline().decode("utf-8", "replace").rstrip("\r\n")
    return first, second


def sniff_delimiter(line: str) -> str:
    for d in (",", "\t", ";", " "):
        if d in line:
            return d
    raise SystemExit(f"could not sniff delimiter from: {line!r}")


def probe(path: str, offset: int, nbytes: int, delim: str, ncols: int,
          stats: list[Stats]) -> Probe:
    """Read nbytes at offset, discard the partial first line, parse the rest."""
    p = Probe(offset=offset)
    with open(path, "rb") as fh:
        fh.seek(offset)
        if offset > 0:
            fh.readline()  # drop partial line
        buf = fh.read(nbytes)
    text = buf.decode("utf-8", "replace")
    # drop trailing partial line
    cut = text.rfind("\n")
    if cut < 0:
        return p
    text = text[:cut]
    p.bytes_used = len(text.encode("utf-8")) + 1

    for line in text.split("\n"):
        line = line.strip()
        if not line:
            continue
        parts = line.split(delim)
        if len(parts) != ncols:
            continue
        try:
            vals = [float(x) for x in parts]
        except ValueError:
            continue  # header repeat or garbage
        p.lines += 1
        p.frames[int(vals[0])] += 1
        for i in range(1, ncols):
            stats[i - 1].add(vals[i])
    return p


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--probes", type=int, default=24)
    ap.add_argument("--probe-bytes", type=int, default=4_000_000)
    args = ap.parse_args()

    size = os.path.getsize(args.path)
    header, first_row = read_header(args.path)
    delim = sniff_delimiter(header)
    cols = header.split(delim)
    ncols = len(cols)

    print("=" * 70)
    print(f"FILE      {args.path}")
    print(f"SIZE      {size:,} bytes  ({size / 1e9:.2f} GB)")
    print(f"HEADER    {header!r}")
    print(f"DELIM     {delim!r}   COLUMNS {ncols}: {cols}")
    print(f"ROW 1     {first_row!r}")
    print("=" * 70)

    has_frame = cols[0].strip().lower() in {"frame", "frame_id", "f"}
    value_cols = cols[1:] if has_frame else cols
    stats = [Stats() for _ in value_cols]

    # Uniformly spaced probes across the file.
    probes: list[Probe] = []
    span = max(size - args.probe_bytes, 1)
    for k in range(args.probes):
        off = int(span * k / max(args.probes - 1, 1))
        probes.append(probe(args.path, off, args.probe_bytes, delim, ncols, stats))

    total_lines = sum(p.lines for p in probes)
    total_bytes = sum(p.bytes_used for p in probes)
    bytes_per_line = total_bytes / total_lines if total_lines else float("nan")
    est_points = size / bytes_per_line

    print(f"\nSAMPLED   {total_lines:,} rows from {len(probes)} probes "
          f"({total_bytes / 1e6:.1f} MB, {100 * total_bytes / size:.3f}% of file)")
    print(f"BYTES/ROW {bytes_per_line:.2f}")
    print(f"EST TOTAL POINTS ~{est_points:,.0f}")

    print("\n--- PER-COLUMN (sampled) ---")
    print(f"{'col':<8}{'min':>16}{'max':>16}{'mean':>16}{'span':>14}{'bad':>8}")
    for name, s in zip(value_cols, stats):
        print(f"{name:<8}{s.lo:>16.3f}{s.hi:>16.3f}{s.mean:>16.3f}"
              f"{s.hi - s.lo:>14.3f}{s.nonfinite:>8}")

    if has_frame:
        seen = Counter()
        for p in probes:
            seen.update(p.frames)
        ids = sorted(seen)
        print("\n--- FRAME STRUCTURE ---")
        print(f"distinct frame ids in sample: {len(ids)}  "
              f"(min {ids[0]}, max {ids[-1]})")
        print("probe offset       %file  rows   frame ids present")
        for p in probes:
            fids = sorted(p.frames)
            shown = f"{fids[0]}..{fids[-1]}" if len(fids) > 2 else str(fids)
            print(f"{p.offset:>14,} {100 * p.offset / size:>7.2f}% "
                  f"{p.lines:>6} {shown}  (n_ids={len(fids)})")

        # Frame count from the last line of the file.
        with open(args.path, "rb") as fh:
            fh.seek(max(0, size - 4096))
            tail = fh.read().decode("utf-8", "replace").strip().split("\n")
        last_frame = int(tail[-1].split(delim)[0])
        n_frames = last_frame + 1
        print(f"\nlast frame id in file: {last_frame}  ->  ~{n_frames} frames")
        print(f"avg bytes/frame: {size / n_frames / 1e6:.1f} MB")
        print(f"avg points/frame: ~{est_points / n_frames:,.0f}")


if __name__ == "__main__":
    main()
