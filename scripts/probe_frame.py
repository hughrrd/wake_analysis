"""Task 0 (cont.): extract one complete frame by binary search and profile it.

The file is ordered by the Frame column, so a frame's byte range can be found
with a binary search over offsets — no full scan.

Usage: python scripts/probe_frame.py test.xyz --frame 200
"""

from __future__ import annotations

import argparse
import io
import os

import numpy as np

HEADER_LEN = 12  # len("Frame,X,Y,Z\n")


def frame_at(fh: io.BufferedReader, offset: int) -> int | None:
    """Frame id of the first complete line at or after `offset`."""
    fh.seek(offset)
    if offset > 0:
        fh.readline()
    line = fh.readline()
    if not line:
        return None
    try:
        return int(line.split(b",", 1)[0])
    except ValueError:
        return None


def find_start(fh: io.BufferedReader, target: int, size: int) -> int:
    """Byte offset of the first line whose frame id >= target."""
    lo, hi = HEADER_LEN, size
    while lo < hi:
        mid = (lo + hi) // 2
        f = frame_at(fh, mid)
        if f is None or f >= target:
            hi = mid
        else:
            lo = mid + 1
    # back up to a line boundary
    start = max(HEADER_LEN, lo - 200)
    fh.seek(start)
    if start > HEADER_LEN:
        fh.readline()
    while True:
        pos = fh.tell()
        line = fh.readline()
        if not line or int(line.split(b",", 1)[0]) >= target:
            return pos


def read_frame(path: str, frame: int) -> np.ndarray:
    size = os.path.getsize(path)
    with open(path, "rb") as fh:
        start = find_start(fh, frame, size)
        end = find_start(fh, frame + 1, size)
        fh.seek(start)
        raw = fh.read(end - start)
    arr = np.loadtxt(io.BytesIO(raw), delimiter=",", dtype=np.float64)
    return arr, start, end


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--frame", type=int, default=200)
    args = ap.parse_args()

    arr, start, end = read_frame(args.path, args.frame)
    fid, X, Y, Z = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]

    print(f"FRAME {args.frame}: bytes {start:,}..{end:,} "
          f"({(end - start) / 1e6:.1f} MB)")
    print(f"rows: {len(arr):,}   unique frame ids: {np.unique(fid)}")

    print(f"\n{'axis':<6}{'min':>13}{'max':>13}{'mean':>13}{'median':>13}"
          f"{'std':>13}{'nan':>7}")
    for name, v in (("X", X), ("Y", Y), ("Z", Z)):
        fin = np.isfinite(v)
        print(f"{name:<6}{np.nanmin(v):>13.1f}{np.nanmax(v):>13.1f}"
              f"{np.nanmean(v):>13.1f}{np.nanmedian(v):>13.1f}"
              f"{np.nanstd(v):>13.1f}{(~fin).sum():>7}")

    # Which axis looks like "up"? The vertical axis of a water surface has a
    # tight, unimodal distribution relative to its range once binned by depth.
    print("\n--- percentiles (mm) ---")
    qs = [0, 1, 5, 25, 50, 75, 95, 99, 100]
    print("q      " + "".join(f"{q:>10}" for q in qs))
    for name, v in (("X", X), ("Y", Y), ("Z", Z)):
        print(f"{name:<7}" + "".join(f"{np.percentile(v, q):>10.0f}" for q in qs))

    # Duplicate / quantization check
    print(f"\nunique X values: {len(np.unique(X)):,}")
    print(f"unique Y values: {len(np.unique(Y)):,}")
    print(f"unique Z values: {len(np.unique(Z)):,}")
    dup = len(arr) - len(np.unique(arr[:, 1:], axis=0))
    print(f"duplicate XYZ rows: {dup:,}")

    # Clipping check at the ZED far range
    for lim in (10_000, 15_000, 20_000):
        print(f"points with Z > {lim:>6} mm: {(Z > lim).sum():>10,} "
              f"({100 * (Z > lim).mean():5.1f}%)")

    # Density: how many points per m^2 projected onto the (X, Z) ground plane
    for zlo, zhi in ((1000, 3000), (3000, 6000), (6000, 10000), (10000, 20000)):
        m = (Z >= zlo) & (Z < zhi)
        if m.sum() < 100:
            continue
        area = (X[m].max() - X[m].min()) * (zhi - zlo) / 1e6  # m^2
        print(f"Z {zlo:>6}-{zhi:<6} mm: {m.sum():>9,} pts, "
              f"~{m.sum() / area:>8.0f} pts/m^2, "
              f"Y range {Y[m].min():>9.0f}..{Y[m].max():>9.0f}")


if __name__ == "__main__":
    main()
