"""2D visualisation of a processed run (Task 5, plotting half).

Open3D is an optional dependency and is imported lazily, so the 2D path works
without it.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .pipeline import load_heightmap  # noqa: E402
from .raster import TemporalStack  # noqa: E402


def _sym_limit(z: np.ndarray, q: float = 99.0) -> float:
    finite = z[np.isfinite(z)]
    if not finite.size:
        return 1.0
    return float(max(np.percentile(np.abs(finite), q), 1e-3))


def plot_run(
    root: str | Path,
    out: str | Path | None = None,
    *,
    n_sections: int = 5,
) -> Path:
    """Heightmap, variance map, cross-sections and datum diagnostics."""
    root = Path(root)
    stack: TemporalStack = load_heightmap(root)
    hm = stack.mean
    datum = pd.read_parquet(root / "datum.parquet")
    with open(root / "manifest.json") as fh:
        meta = json.load(fh)

    lim = _sym_limit(hm.z)
    fig = plt.figure(figsize=(16, 11))
    gs = fig.add_gridspec(3, 3, height_ratios=[1.35, 1.0, 0.75], hspace=0.35,
                          wspace=0.28)

    # --- mean heightmap -------------------------------------------------
    ax = fig.add_subplot(gs[0, :2])
    im = ax.imshow(hm.z, origin="lower", extent=hm.extent, aspect="equal",
                   cmap="RdBu_r", vmin=-lim, vmax=lim)
    finite = np.isfinite(hm.z)
    if finite.sum() > 50:
        levels = np.linspace(-lim, lim, 11)
        ax.contour(hm.lat_centers, hm.fwd_centers,
                   np.where(finite, hm.z, np.nan), levels=levels,
                   colors="k", linewidths=0.4, alpha=0.45)
    ax.set(xlabel="lateral (m)", ylabel="downrange (m)",
           title=f"Mean heightmap — {stack.window} frames @ "
                 f"{hm.cell_size * 100:.0f} cm  "
                 f"(fill {hm.fill_fraction * 100:.0f}%)")
    fig.colorbar(im, ax=ax, label="height above datum (m)", shrink=0.85)

    # section lines
    sec_fwd = np.linspace(hm.fwd_centers[0], hm.fwd_centers[-1], n_sections + 2)[1:-1]
    for f in sec_fwd:
        ax.axhline(f, color="k", lw=0.8, ls="--", alpha=0.6)

    # --- temporal variance ----------------------------------------------
    ax = fig.add_subplot(gs[0, 2])
    std_mm = stack.std * 1000.0
    vmax = float(np.nanpercentile(std_mm, 98)) if np.isfinite(std_mm).any() else 1.0
    im = ax.imshow(std_mm, origin="lower", extent=hm.extent, aspect="equal",
                   cmap="magma", vmin=0, vmax=vmax)
    ax.set(xlabel="lateral (m)", ylabel="downrange (m)",
           title="Temporal std (cleanliness)")
    fig.colorbar(im, ax=ax, label="mm", shrink=0.85)

    # --- lateral cross-sections -----------------------------------------
    ax = fig.add_subplot(gs[1, :2])
    for f in sec_fwd:
        i = int(np.argmin(np.abs(hm.fwd_centers - f)))
        ax.plot(hm.lat_centers, hm.z[i], lw=1.3, label=f"{hm.fwd_centers[i]:.1f} m")
    ax.axhline(0, color="k", lw=0.7)
    ax.set(xlabel="lateral (m)", ylabel="height (m)",
           title="Lateral cross-sections through the wave face")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, ncol=len(sec_fwd), title="downrange")

    # --- longitudinal centreline profile --------------------------------
    ax = fig.add_subplot(gs[1, 2])
    centre = np.abs(hm.lat_centers) < 1.0
    with np.errstate(invalid="ignore"):
        prof = np.nanmedian(np.where(np.isfinite(hm.z[:, centre]),
                                     hm.z[:, centre], np.nan), axis=1)
    ax.plot(hm.fwd_centers, prof, lw=1.6)
    ax.axhline(0, color="k", lw=0.7)
    ax.set(xlabel="downrange (m)", ylabel="height (m)",
           title="Centreline profile (|lat| < 1 m)")
    ax.grid(alpha=0.3)

    # --- datum diagnostics ----------------------------------------------
    ax = fig.add_subplot(gs[2, 0])
    ax.plot(datum.frame_id, datum.residual_rms * 1000, lw=1.2)
    ax.set(xlabel="frame", ylabel="RMS (mm)", title="Plane-fit residual")
    ax.grid(alpha=0.3)

    ax = fig.add_subplot(gs[2, 1])
    ax.plot(datum.frame_id, datum.inlier_fraction, lw=1.2)
    ax.set(xlabel="frame", ylabel="fraction", title="Inlier fraction", ylim=(0, 1))
    ax.grid(alpha=0.3)

    ax = fig.add_subplot(gs[2, 2])
    ax.plot(datum.frame_id, datum.camera_height, lw=1.2)
    ax.set(xlabel="frame", ylabel="m", title="Camera height above datum")
    ax.grid(alpha=0.3)

    flagged = int((~datum.ok).sum())
    fig.suptitle(
        f"{root.name} — {meta['n_frames']} frames, "
        f"{meta['total_points']:,} pts, rgb={meta['has_rgb']}   |   "
        f"datum residual median {datum.residual_rms.median() * 1000:.1f} mm, "
        f"{flagged} frame(s) flagged",
        fontsize=12,
    )

    out = Path(out) if out else Path("reports") / f"{root.name}_overview.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110, bbox_inches="tight")
    plt.close(fig)
    return out


def view_open3d(
    root: str | Path, frame_id: int | None = None, *, mode: str = "datum",
) -> None:
    """Interactive Open3D view of one frame.

    mode: 'raw' (source cloud), 'inliers' (plane-fit inliers highlighted),
    or 'datum' (datum-corrected, coloured by height).
    """
    try:
        import open3d as o3d
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise RuntimeError(
            "Open3D is not installed. Install it with: pip install 'wakepipe[viz]'"
        ) from exc

    import matplotlib.cm as cm

    from .config import load_config
    from .datum import fit_datum
    from .store import Manifest, load_frame

    root = Path(root)
    man = Manifest(root)
    paths = list(man.paths(voxel=True)) or list(man.paths(voxel=False))
    if not paths:
        raise RuntimeError(f"no frames in {root}")
    path = paths[0] if frame_id is None else next(
        p for p in paths if int(Path(p).stem.split("_")[-1]) == frame_id
    )

    frame = load_frame(path)
    cfg = load_config(root / "config.yaml") if (root / "config.yaml").exists() \
        else load_config()
    xyz = frame.xyz.astype(np.float64)

    pcd = o3d.geometry.PointCloud()
    if mode == "raw":
        pcd.points = o3d.utility.Vector3dVector(xyz)
        pcd.paint_uniform_color([0.55, 0.6, 0.65])
    else:
        fit = fit_datum(xyz, cfg)
        if mode == "inliers":
            resid = np.abs(fit.frame.height(xyz))
            inl = resid < cfg.section("datum", "ransac")["threshold"]
            colours = np.tile([0.75, 0.2, 0.2], (len(xyz), 1))
            colours[inl] = [0.15, 0.7, 0.35]
            pcd.points = o3d.utility.Vector3dVector(xyz)
            pcd.colors = o3d.utility.Vector3dVector(colours)
        else:
            proj = fit.frame.project(xyz)
            lim = _sym_limit(proj[:, 2])
            norm = np.clip((proj[:, 2] + lim) / (2 * lim), 0, 1)
            pcd.points = o3d.utility.Vector3dVector(proj[:, [0, 1, 2]])
            pcd.colors = o3d.utility.Vector3dVector(cm.RdBu_r(norm)[:, :3])

    o3d.visualization.draw_geometries(
        [pcd, o3d.geometry.TriangleMesh.create_coordinate_frame(size=1.0)],
        window_name=f"wakepipe — {root.name} frame {frame.frame_id} [{mode}]",
    )
