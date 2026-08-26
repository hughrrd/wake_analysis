"""Task 1: on-disk store for converted frames.

Layout produced under `--out`:

    full/frame_000000.npz     xyz float32 (N,3) meters [+ rgb uint8 (N,3)]
    voxel/frame_000000.npz    voxel-downsampled copy (optional)
    manifest.parquet          one row per frame
    manifest.json             run-level summary (schema, units, throughput)

Frames are stored individually so every later stage can stream them.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .xyz_reader import Frame, XyzSchema, iter_frames, sniff_schema


def voxel_downsample(
    xyz: np.ndarray, rgb: np.ndarray | None, voxel: float
) -> tuple[np.ndarray, np.ndarray | None]:
    """Average points falling in the same `voxel`-sized cubic cell.

    Returns the cell-mean position (and mean colour), which is less biased than
    picking a representative point.
    """
    if voxel is None or voxel <= 0 or len(xyz) == 0:
        return xyz, rgb
    keys = np.floor(xyz / voxel).astype(np.int64)
    # Pack the 3 integer cell coords into one sortable key.
    keys -= keys.min(axis=0)
    dims = keys.max(axis=0) + 1
    flat = (keys[:, 0] * dims[1] + keys[:, 1]) * dims[2] + keys[:, 2]

    order = np.argsort(flat, kind="stable")
    flat_sorted = flat[order]
    starts = np.concatenate(([0], np.flatnonzero(np.diff(flat_sorted)) + 1))
    counts = np.diff(np.concatenate((starts, [len(flat_sorted)]))).astype(np.float32)

    xyz_sorted = xyz[order]
    sums = np.add.reduceat(xyz_sorted, starts, axis=0)
    out_xyz = (sums / counts[:, None]).astype(np.float32)

    out_rgb = None
    if rgb is not None:
        rgb_sums = np.add.reduceat(rgb[order].astype(np.float32), starts, axis=0)
        out_rgb = np.rint(rgb_sums / counts[:, None]).astype(np.uint8)
    return out_xyz, out_rgb


@dataclass
class FrameRecord:
    frame_id: int
    n_points: int
    n_points_voxel: int
    path: str
    voxel_path: str | None
    ok: bool
    reason: str


def frame_filename(frame_id: int) -> str:
    return f"frame_{frame_id:06d}.npz"


def mean_row_bytes(path: str | Path, sample_bytes: int = 1 << 20) -> float:
    """Mean bytes per data row, from a sample of the file's head."""
    with open(path, "rb") as fh:
        line = fh.readline()  # header
        while line.lstrip().startswith(b"#"):   # ZED SDK comment header
            line = fh.readline()
        buf = fh.read(sample_bytes)
    cut = buf.rfind(b"\n")
    if cut <= 0:
        return float("nan")
    buf = buf[:cut]
    rows = buf.count(b"\n") + 1
    return (len(buf) + 1) / rows


def write_frame(out_dir: Path, frame: Frame) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / frame_filename(frame.frame_id)
    arrays = {"xyz": frame.xyz}
    if frame.rgb is not None:
        arrays["rgb"] = frame.rgb
    np.savez(path, **arrays)
    return path


def load_frame(path: str | Path) -> Frame:
    """Load one stored frame. `frame_id` is recovered from the filename."""
    p = Path(path)
    with np.load(p) as z:
        xyz = z["xyz"]
        rgb = z["rgb"] if "rgb" in z.files else None
    fid = int(p.stem.split("_")[-1])
    return Frame(frame_id=fid, xyz=xyz, rgb=rgb)


class Manifest:
    """Frame index for a converted run."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.frames = pd.read_parquet(self.root / "manifest.parquet")
        with open(self.root / "manifest.json") as fh:
            self.meta = json.load(fh)

    @property
    def has_rgb(self) -> bool:
        return bool(self.meta.get("has_rgb", False))

    def ok_frames(self) -> pd.DataFrame:
        return self.frames[self.frames["ok"]].reset_index(drop=True)

    def paths(self, *, voxel: bool = False, ok_only: bool = True):
        """Absolute paths to stored frames, in frame order."""
        df = self.ok_frames() if ok_only else self.frames
        col = "voxel_path" if voxel else "path"
        for p in df[col]:
            if p:
                yield self.root / p

    def iter_frames(self, *, voxel: bool = False, ok_only: bool = True):
        for p in self.paths(voxel=voxel, ok_only=ok_only):
            yield load_frame(p)


def convert(
    src: str | Path,
    out: str | Path,
    *,
    unit_scale: float = 1e-3,
    voxel_size: float | None = 0.02,
    min_points_per_frame: int = 100_000,
    min_points_fraction: float = 0.6,
    block_size: int = 256 << 20,
    max_frames: int | None = None,
    progress=None,
) -> Manifest:
    """Stream `src` into a per-frame store under `out`.

    Never loads more than one frame plus one read block. Reports throughput so
    full-file processing time can be extrapolated from a partial run.
    """
    src, out = Path(src), Path(out)
    schema: XyzSchema = sniff_schema(src)
    full_dir, vox_dir = out / "full", out / "voxel"
    records: list[FrameRecord] = []

    src_bytes = src.stat().st_size
    t0 = time.perf_counter()
    total_points = 0

    for frame in iter_frames(src, unit_scale=unit_scale, block_size=block_size,
                             schema=schema):
        n = len(frame)
        ok = n >= min_points_per_frame
        reason = "" if ok else f"only {n} points (< {min_points_per_frame})"
        path = write_frame(full_dir, frame)

        vox_rel, n_vox = None, 0
        if voxel_size:
            vxyz, vrgb = voxel_downsample(frame.xyz, frame.rgb, voxel_size)
            vpath = write_frame(vox_dir, Frame(frame.frame_id, vxyz, vrgb))
            vox_rel, n_vox = str(vpath.relative_to(out)), len(vxyz)

        records.append(FrameRecord(
            frame_id=frame.frame_id, n_points=n, n_points_voxel=n_vox,
            path=str(path.relative_to(out)), voxel_path=vox_rel,
            ok=ok, reason=reason,
        ))
        total_points += n
        if progress:
            progress(records[-1], time.perf_counter() - t0)
        if max_frames is not None and len(records) >= max_frames:
            break

    elapsed = time.perf_counter() - t0
    df = pd.DataFrame([asdict(r) for r in records])

    # A frame truncated mid-write can still clear the absolute floor -- the real
    # capture's frame 396 holds 776k points against a ~1.58M norm. Flag frames
    # that are short *relative to the capture*, and record why.
    if len(df) > 2 and min_points_fraction:
        median_n = float(df["n_points"].median())
        cutoff = median_n * float(min_points_fraction)
        short = df["n_points"] < cutoff
        for i in df.index[short]:
            n = int(df.at[i, "n_points"])
            df.at[i, "ok"] = False
            note = (f"truncated: {n:,} points is "
                    f"{n / median_n:.0%} of the {median_n:,.0f} median")
            existing = df.at[i, "reason"]
            df.at[i, "reason"] = f"{existing}; {note}" if existing else note

    # Bytes consumed. For a truncated run this is estimated from the file's
    # mean row length, which is what makes a partial run extrapolate to a
    # full-file time.
    bytes_per_point = mean_row_bytes(src)
    bytes_read = (src_bytes if max_frames is None
                  else int(total_points * bytes_per_point))

    out.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out / "manifest.parquet", index=False)

    meta = {
        "source": str(src.resolve()),
        "source_bytes": src_bytes,
        "n_frames": int(len(df)),
        "n_frames_ok": int(df["ok"].sum()) if len(df) else 0,
        "total_points": int(total_points),
        "has_rgb": schema.has_rgb,
        "is_sequence": schema.is_sequence,
        "columns": schema.columns,
        "unit_scale": unit_scale,
        "voxel_size": voxel_size,
        "truncated_run": max_frames is not None,
        "elapsed_s": round(elapsed, 3),
        "points_per_s": round(total_points / elapsed, 1) if elapsed else None,
        "bytes_read": bytes_read,
        "throughput_MB_s": (round(bytes_read / 1e6 / elapsed, 1)
                            if elapsed else None),
        "projected_full_file_s": (round(src_bytes / (bytes_read / elapsed), 4)
                                  if elapsed and bytes_read else None),
    }
    with open(out / "manifest.json", "w") as fh:
        json.dump(meta, fh, indent=2)

    return Manifest(out)
