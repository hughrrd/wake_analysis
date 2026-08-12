"""Stage drivers: run the datum and heightmap stages over a converted store.

Each stage streams frames from the store, so memory stays flat regardless of
how many frames a run contains.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .config import Config
from .datum import PlaneFit, fit_datum, flag_outlier_tilts
from .raster import Heightmap, TemporalStack, rasterize, temporal_average
from .store import Manifest, load_frame


def run_datum(
    root: str | Path, cfg: Config, *, voxel: bool = True, log=print
) -> pd.DataFrame:
    """Fit the water plane for every ok frame; write datum.parquet."""
    root = Path(root)
    man = Manifest(root)
    paths = list(man.paths(voxel=voxel and bool(cfg.section("convert", "voxel_size"))))
    if not paths:
        raise RuntimeError(f"no usable frames in {root}")

    fits: list[PlaneFit] = []
    ids: list[int] = []
    t0 = time.perf_counter()
    for p in paths:
        frame = load_frame(p)
        fits.append(fit_datum(frame.xyz.astype(np.float64), cfg))
        ids.append(frame.frame_id)
    fits = flag_outlier_tilts(
        fits, cfg.section("datum", "quality")["max_tilt_deviation_deg"]
    )
    elapsed = time.perf_counter() - t0

    rows = []
    for fid, f in zip(ids, fits):
        row = {"frame_id": fid, **f.diagnostics()}
        row["normal"] = json.dumps(row["normal"])
        row["flags"] = ";".join(row["flags"])
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_parquet(root / "datum.parquet", index=False)

    log(f"[datum] {len(df)} frames in {elapsed:.1f}s "
        f"({elapsed / max(len(df), 1) * 1000:.0f} ms/frame)")
    log(f"[datum] residual RMS: median {df.residual_rms.median() * 1000:.1f} mm, "
        f"p95 {df.residual_rms.quantile(0.95) * 1000:.1f} mm")
    log(f"[datum] inlier fraction: median {df.inlier_fraction.median():.2f}")
    log(f"[datum] camera height: {df.camera_height.median():.3f} m "
        f"(spread {df.camera_height.std() * 1000:.0f} mm)")
    bad = df[~df.ok]
    log(f"[datum] flagged frames: {len(bad)}/{len(df)}")
    if len(bad):
        log("        " + ", ".join(f"{int(r.frame_id)}:{r.flags}"
                                   for r in bad.head(10).itertuples()))
    return df


def _frame_to_heightmap(xyz: np.ndarray, fit: PlaneFit, cfg: Config) -> Heightmap:
    return rasterize(fit.frame.project(xyz.astype(np.float64)), cfg)


def run_heightmap(
    root: str | Path, cfg: Config, *, voxel: bool = True, log=print
) -> TemporalStack:
    """Rasterise each frame and temporally average; write heightmap.npz."""
    root = Path(root)
    man = Manifest(root)
    if not (root / "datum.parquet").exists():
        raise RuntimeError("run `wakepipe datum` before `wakepipe heightmap`")
    datum = pd.read_parquet(root / "datum.parquet")
    ok = datum[datum.ok]
    if ok.empty:
        raise RuntimeError("no frames passed the datum quality gate")

    window = cfg.window_frames()
    use = ok.head(window)
    log(f"[heightmap] window {len(use)} frames "
        f"(requested {window}, {len(ok)} passed datum)")

    by_id = {int(r.frame_id): r for r in use.itertuples()}
    paths = {int(Path(p).stem.split('_')[-1]): p
             for p in man.paths(voxel=voxel and bool(cfg.section("convert",
                                                                "voxel_size")))}

    maps: list[Heightmap] = []
    t0 = time.perf_counter()
    for fid, row in by_id.items():
        if fid not in paths:
            continue
        frame = load_frame(paths[fid])
        fit = _rebuild_fit(row)
        maps.append(_frame_to_heightmap(frame.xyz, fit, cfg))
    elapsed = time.perf_counter() - t0

    stack = temporal_average(
        maps, min_frames_per_cell=cfg.section("temporal", "min_frames_per_cell")
    )
    np.savez_compressed(
        root / "heightmap.npz",
        mean=stack.mean.z, count=stack.mean.count, variance=stack.variance,
        n_frames=stack.n_frames, lat_edges=stack.mean.lat_edges,
        fwd_edges=stack.mean.fwd_edges, cell_size=stack.mean.cell_size,
        window=stack.window,
    )

    log(f"[heightmap] {len(maps)} frames in {elapsed:.1f}s; grid "
        f"{stack.mean.z.shape[0]}x{stack.mean.z.shape[1]} @ "
        f"{stack.mean.cell_size * 100:.0f} cm")
    log(f"[heightmap] per-frame fill: "
        f"{np.mean([m.fill_fraction for m in maps]) * 100:.1f}%  "
        f"mean-map fill: {stack.mean.fill_fraction * 100:.1f}%")
    finite = stack.mean.z[np.isfinite(stack.mean.z)]
    if finite.size:
        log(f"[heightmap] height range: {finite.min():+.3f} .. {finite.max():+.3f} m "
            f"(p1 {np.percentile(finite, 1):+.3f}, "
            f"p99 {np.percentile(finite, 99):+.3f})")
    v = stack.variance[np.isfinite(stack.variance)]
    if v.size:
        log(f"[heightmap] temporal std: median {np.sqrt(np.median(v)) * 1000:.1f} mm")
    return stack


def _rebuild_fit(row) -> PlaneFit:
    """Reconstruct the plane frame stored in datum.parquet."""
    from .datum import _build_frame

    n = np.array(json.loads(row.normal), dtype=np.float64)
    frame = _build_frame(n, float(row.camera_height), np.array([0.0, 0.0, 1.0]))
    return PlaneFit(
        frame=frame, inlier_fraction=float(row.inlier_fraction),
        residual_rms=float(row.residual_rms),
        camera_height=float(row.camera_height), tilt_deg=float(row.tilt_deg),
        n_fit_points=int(row.n_fit_points), ok=bool(row.ok),
    )


def load_heightmap(root: str | Path) -> TemporalStack:
    """Read back the stored heightmap stack."""
    root = Path(root)
    with np.load(root / "heightmap.npz") as z:
        mean = Heightmap(z["mean"], z["count"], z["lat_edges"], z["fwd_edges"],
                         float(z["cell_size"]))
        return TemporalStack(mean=mean, variance=z["variance"],
                             n_frames=z["n_frames"], window=int(z["window"]))
