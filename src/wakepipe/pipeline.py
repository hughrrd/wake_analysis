"""Stage drivers: run the datum and heightmap stages over a converted store.

Each stage streams frames from the store, so memory stays flat regardless of
how many frames a run contains.
"""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from .config import Config
from .datum import PlaneFit, fit_datum, flag_outlier_tilts
from .flatten import FlattenModel, camera_azimuth, fit_flatten, flatten_enabled
from .metrics import compute_metrics, foam_from_rgb
from .raster import (
    Heightmap, TemporalStack, rasterize, rasterize_scalar, temporal_average,
)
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
        row["forward"] = json.dumps(row["forward"])
        row["lateral"] = json.dumps(row["lateral"])
        row["flags"] = ";".join(row["flags"])
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_parquet(root / "datum.parquet", index=False)

    log(f"[datum] {len(df)} frames in {elapsed:.1f}s "
        f"({elapsed / max(len(df), 1) * 1000:.0f} ms/frame)")
    log(f"[datum] fit region: {df.fit_region.mode().iat[0]}")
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


def run_flatten(
    root: str | Path, cfg: Config, *, voxel: bool = True, log=print
) -> FlattenModel | None:
    """Fit the per-image-column calibration correction; write flatten.json.

    Opt-in via flatten.enabled -- returns None (and writes nothing) when off,
    so existing runs are untouched. The fit pools every frame that passed the
    datum gate, projected through its own stored plane fit.
    """
    root = Path(root)
    if not flatten_enabled(cfg):
        log("[flatten] disabled in config -- skipped")
        return None
    if not (root / "datum.parquet").exists():
        raise RuntimeError("run `wakepipe datum` before `wakepipe flatten`")
    datum = pd.read_parquet(root / "datum.parquet")
    ok = datum[datum.ok]
    if ok.empty:
        raise RuntimeError("no frames passed the datum quality gate")

    man = Manifest(root)
    paths = {int(Path(p).stem.split("_")[-1]): p
             for p in man.paths(voxel=voxel and bool(cfg.section("convert",
                                                                 "voxel_size")))}
    t0 = time.perf_counter()
    xyz_all, proj_all = [], []
    for row in ok.itertuples():
        fid = int(row.frame_id)
        if fid not in paths:
            continue
        frame = load_frame(paths[fid])
        xyz = frame.xyz.astype(np.float64)
        xyz_all.append(xyz)
        proj_all.append(_rebuild_fit(row).frame.project(xyz))
    xyz_cat, proj_cat = np.concatenate(xyz_all), np.concatenate(proj_all)

    cap = int(cfg.section("flatten", "subsample") or 0)
    if cap and len(xyz_cat) > cap:
        keep = np.random.default_rng(0).choice(len(xyz_cat), cap, replace=False)
        xyz_cat, proj_cat = xyz_cat[keep], proj_cat[keep]

    model = fit_flatten(xyz_cat, proj_cat, cfg)
    model.save(root)
    elapsed = time.perf_counter() - t0

    d = model.diagnostics
    log(f"[flatten] fit on {d['n_fit_points']:,} flat-water points "
        f"({len(xyz_all)} frame(s)) in {elapsed:.1f}s")
    log(f"[flatten] fit region: {d['fit_region']}")
    log(f"[flatten] theta(u) coeffs {np.round(model.coeffs, 5).tolist()} "
        f"(u_scale {model.u_scale:.3f} rad)")
    log(f"[flatten] flat-water residual RMS: {d['pre_rms_m'] * 1000:.0f} mm "
        f"-> {d['post_rms_m'] * 1000:.0f} mm")
    log("[flatten] far-field band medians (cm), fwd 8-18 m, pre -> post:")
    pre, post = d["band_medians_pre"], d["band_medians_post"]
    worst = 0.0
    for k in pre:
        a, b = pre[k], post[k]
        if a is None or b is None:
            continue
        worst = max(worst, abs(b))
        log(f"          lat {k:>3} m: {a * 100:+6.1f} -> {b * 100:+6.1f}")
    verdict = "OK" if worst <= 0.05 else "EXCEEDS +/-5 cm"
    log(f"[flatten] worst corrected band median: {worst * 100:.1f} cm ({verdict})")
    box = d["correction_in_wake_box"]
    if box["median_m"] is not None:
        log(f"[flatten] correction inside wake box: "
            f"{box['min_m'] * 100:+.1f} .. {box['max_m'] * 100:+.1f} cm "
            f"(median {box['median_m'] * 100:+.1f})")
    return model


def _load_flatten(root: Path, cfg: Config) -> FlattenModel | None:
    """The correction to apply during rasterisation, or None when off."""
    return FlattenModel.load(root) if flatten_enabled(cfg) else None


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
    start, end = cfg.frame_bounds()
    bounded = ok
    if start is not None:
        bounded = bounded[bounded.frame_id >= start]
    if end is not None:
        bounded = bounded[bounded.frame_id <= end]
    if bounded.empty:
        raise RuntimeError(
            f"no frames passed the datum gate inside the selected window "
            f"[{start}, {end}]"
        )
    use = bounded.head(window)
    bounds_note = (f", bounded to ids [{start if start is not None else '…'}"
                   f"..{end if end is not None else '…'}]"
                   if (start is not None or end is not None) else "")
    log(f"[heightmap] window {len(use)} frames "
        f"(requested {window}, {len(ok)} passed datum{bounds_note})")

    by_id = {int(r.frame_id): r for r in use.itertuples()}
    paths = {int(Path(p).stem.split('_')[-1]): p
             for p in man.paths(voxel=voxel and bool(cfg.section("convert",
                                                                "voxel_size")))}

    flatten_model = _load_flatten(root, cfg)
    if flatten_model is not None:
        u = np.linspace(-flatten_model.u_scale, flatten_model.u_scale, 101)
        peak = float(np.max(np.abs(flatten_model.theta(u))))
        log(f"[heightmap] applying flatten calibration correction "
            f"(|theta| up to {peak * 1000:.0f} mrad)")

    maps: list[Heightmap] = []
    foams: list[np.ndarray] = []
    used_ids: list[int] = []
    t0 = time.perf_counter()
    for fid, row in by_id.items():
        if fid not in paths:
            continue
        frame = load_frame(paths[fid])
        fit = _rebuild_fit(row)
        xyz = frame.xyz.astype(np.float64)
        proj = fit.frame.project(xyz)
        if flatten_model is not None:
            proj[:, 2] -= flatten_model.correction(
                camera_azimuth(xyz, cfg), np.linalg.norm(xyz, axis=1))
        maps.append(rasterize(proj, cfg))
        used_ids.append(fid)
        if frame.rgb is not None:
            foams.append(rasterize_scalar(proj, foam_from_rgb(frame.rgb, cfg), cfg))
    elapsed = time.perf_counter() - t0

    stack = temporal_average(
        maps, min_frames_per_cell=cfg.section("temporal", "min_frames_per_cell")
    )
    stack.frame_ids = np.asarray(sorted(used_ids), dtype=np.int64)
    if foams:
        # All-NaN cells are expected wherever every frame dropped out.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            stack.foam = np.nanmean(np.stack(foams), axis=0).astype(np.float32)

    arrays = dict(
        mean=stack.mean.z, count=stack.mean.count, variance=stack.variance,
        n_frames=stack.n_frames, lat_edges=stack.mean.lat_edges,
        fwd_edges=stack.mean.fwd_edges, cell_size=stack.mean.cell_size,
        window=stack.window, frame_ids=stack.frame_ids,
    )
    if stack.foam is not None:
        arrays["foam"] = stack.foam
    np.savez_compressed(root / "heightmap.npz", **arrays)

    if foams:
        log(f"[heightmap] foam map built from RGB ({len(foams)} frames)")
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
    from .datum import PlaneFrame, _build_frame

    n = np.array(json.loads(row.normal), dtype=np.float64)
    # The stored fitted forward vector, so the rebuild matches the original fit
    # for any export convention. Runs from before it was stored were all
    # +z-forward (ZED image convention), hence the fallback.
    stored = getattr(row, "forward", None)
    fwd_hint = (np.array(json.loads(stored), dtype=np.float64)
                if stored is not None else np.array([0.0, 0.0, 1.0]))
    stored_lat = getattr(row, "lateral", None)
    if stored_lat is not None:
        # Exact stored basis: the lateral sign encodes capture.camera_facing,
        # which the rebuild must not re-derive without the config.
        frame = PlaneFrame(
            normal=n, d=float(row.camera_height), forward=fwd_hint,
            lateral=np.array(json.loads(stored_lat), dtype=np.float64))
    else:
        # Pre-camera_facing runs stored no lateral; they were camera-right
        # positive, which _build_frame's 'forward' facing reproduces.
        frame = _build_frame(n, float(row.camera_height), fwd_hint)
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
        return TemporalStack(
            mean=mean, variance=z["variance"], n_frames=z["n_frames"],
            window=int(z["window"]),
            foam=z["foam"] if "foam" in z.files else None,
            frame_ids=(z["frame_ids"] if "frame_ids" in z.files else None),
        )


def window_points_provider(root: Path, cfg: Config, stack):
    """Lazy loader of the window's voxel points in the corrected level frame.

    Handed to compute_metrics for the curl indicator; only called when a wave
    was certified, so calm-water runs never pay for it.
    """
    def provide() -> np.ndarray | None:
        datum = pd.read_parquet(root / "datum.parquet")
        wanted = (set(int(i) for i in stack.frame_ids)
                  if stack.frame_ids is not None else None)
        man = Manifest(root)
        paths = {int(Path(p).stem.split("_")[-1]): p
                 for p in man.paths(voxel=bool(cfg.section("convert",
                                                           "voxel_size")))}
        model = _load_flatten(root, cfg)
        chunks = []
        for row in datum[datum.ok].itertuples():
            fid = int(row.frame_id)
            if fid not in paths or (wanted is not None and fid not in wanted):
                continue
            xyz = load_frame(paths[fid]).xyz.astype(np.float64)
            proj = _rebuild_fit(row).frame.project(xyz)
            if model is not None:
                from .flatten import camera_azimuth
                proj[:, 2] -= model.correction(
                    camera_azimuth(xyz, cfg), np.linalg.norm(xyz, axis=1))
            chunks.append(proj)
        return np.concatenate(chunks) if chunks else None
    return provide


def run_metrics(root: str | Path, cfg: Config, *, log=print):
    """Task 4 over a processed run; writes metrics.csv and metrics.json."""
    root = Path(root)
    stack = load_heightmap(root)
    summary, table = compute_metrics(
        stack.mean, cfg, variance=stack.variance, foam=stack.foam,
        window_frames=int(stack.window),
        calibration_corrected=flatten_enabled(cfg),
        points_provider=window_points_provider(root, cfg, stack),
    )
    table.to_csv(root / "metrics.csv", index=False)
    payload = summary.to_dict()
    payload["run"] = root.name
    with open(root / "metrics.json", "w") as fh:
        json.dump(payload, fh, indent=2, default=float)

    log(f"[metrics] wave detected: {summary.has_wave} "
        f"(measurement confidence {summary.measurement_confidence} — "
        f"{summary.measurement_confidence_reason})")
    if summary.gates:
        log("[metrics] gates:")
        for g in summary.gates:
            log(f"          {'PASS' if g['passed'] else 'FAIL'}  "
                f"{g['gate']:<26} {g['value']:8.3f} {g['op']} "
                f"{g['threshold']:<6g} [{g['affects']}]  {g['config_key']}")
    if summary.flags:
        log(f"[metrics] flags: {', '.join(summary.flags)}")
    log(f"[metrics] sections detected: {summary.n_detected}/{summary.n_sections}")
    if summary.crest_fit_kind:
        log(f"[metrics] crest model: {summary.crest_fit_kind} "
            f"(fit rms {summary.crest_fit_rms:.3f} m, "
            f"sign run {summary.crest_sign_run}, "
            f"step median {summary.crest_step_median:.2f} m)")
    if summary.has_wave:
        transom = cfg.data.get("capture", {}).get("transom_offset_m")
        aft = (f" (~{summary.crest_forward_at_peak - float(transom):.1f} m "
               f"aft of transom)" if transom is not None else "")
        log(f"[metrics] crest angle    {summary.crest_angle_deg:.1f} deg "
            f"(half-angle of the V from the track)")
        log(f"[metrics] crest height   {summary.crest_height:.3f} m "
            f"(median {summary.crest_height_median:.3f})")
        log(f"[metrics] crest peak     {summary.crest_forward_at_peak:.2f} m "
            f"from camera{aft}")
        log(f"[metrics] face height    {summary.face_height_median:.3f} m "
            f"median; trough depth {summary.trough_depth_median:.3f} m")
        log(f"[metrics] face steepness {summary.face_steepness:.3f} "
            f"(gradient measure {summary.steepness_datum:.3f})")
        log(f"[metrics] wavelength     {summary.wavelength:.2f} m")
        log(f"[metrics] usable width   {summary.usable_width:.2f} m")
        log(f"[metrics] crest curvature {summary.crest_curvature:+.4f} 1/m")
        log(f"[metrics] V vertex at lateral {summary.crest_vertex_lateral:+.2f} m")
        log(f"[metrics] pocket length  {summary.pocket_length:.2f} m")
        log(f"[metrics] foam on face   {summary.foam_fraction_on_face:.3f}")
        if summary.per_side:
            for side in ("starboard", "port"):
                st = summary.per_side.get(side, {})
                if st.get("n_sections"):
                    tag = (" (surf side)" if summary.surf_side == side else "")
                    log(f"[metrics] {side:<9}{tag}: peak "
                        f"{st['peak_crest_height']:.3f} m @ fwd "
                        f"{st['crest_forward_at_peak']:.2f} m, face "
                        f"{st['median_face_height']:.3f} m, trough "
                        f"{st['median_trough_depth']:+.3f} m, max slope "
                        f"{st['max_face_slope']:.2f}")
            bf = summary.curl.get("bimodal_fraction", {})
            log(f"[metrics] curl indicators: bimodal fraction "
                f"stbd {bf.get('starboard', float('nan')):.2f} / "
                f"port {bf.get('port', float('nan')):.2f}")
    if np.isfinite(summary.cleanliness_std):
        log(f"[metrics] cleanliness    {summary.cleanliness_std * 1000:.1f} mm "
            f"temporal std")
    return summary, table
