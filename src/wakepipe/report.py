"""Task 5: single-page run report.

Combines the heightmap, cross-sections, crest line, variance map, metric table
with confidence flags, and plane-fit diagnostics.

Cells that dropped out are drawn as holes, not filled. Where inpainting is used
for legibility it is hatched, so a reader can never mistake an interpolated
region for measured surface.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.gridspec import GridSpec  # noqa: E402

from .config import Config, load_config  # noqa: E402
from .flatten import FlattenModel, flatten_enabled  # noqa: E402
from .metrics import compute_metrics  # noqa: E402
from .pipeline import load_heightmap  # noqa: E402

_ABSENT = "--"
_DROPOUT = "#b0b0b0"   # colour for cells with no returns, on every map panel


def _fmt(v, unit="", digits=3):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return _ABSENT
    return f"{v:.{digits}f}{unit}"


def _sym_limit(z: np.ndarray, q: float = 99.0) -> float:
    finite = z[np.isfinite(z)]
    if not finite.size:
        return 1.0
    return float(max(np.percentile(np.abs(finite), q), 1e-3))


def window_label(stack) -> str:
    """Human-readable record of the frames the average consumed.

    The report must state its window: two reports over different hand-picked
    stretches of the same run are otherwise indistinguishable.
    """
    ids = stack.frame_ids
    if ids is None or len(ids) == 0:
        return f"{stack.window} frames"
    lo, hi = int(ids.min()), int(ids.max())
    n = len(ids)
    span = hi - lo + 1
    gaps = f", {span - n} gap(s)" if span != n else ""
    return f"{n} frames (ids {lo}–{hi}{gaps})"


def scorecard_rows(summary: dict, cfg: Config) -> list[dict]:
    """Resolve each scorecard metric to (label, value, band, status).

    The value is the SURF-SIDE one where a per-side statistic exists, else
    the combined summary value. Absent metrics are 'not measured' -- never a
    failure. Shared by the report panel and the GUI Runs view.
    """
    sc = cfg.data.get("scorecard") or {}
    side = (summary.get("per_side") or {}).get(summary.get("surf_side"), {})
    per_side_key = {
        "face_height": "median_face_height",
        "trough_depth": "median_trough_depth",
        "crest_height": "peak_crest_height",
        "face_steepness": "median_face_steepness",
    }
    rows = []
    for key, spec in sc.items():
        val = side.get(per_side_key.get(key, "")) if side else None
        if val is None or not np.isfinite(val):
            val = summary.get(key)
        finite = isinstance(val, (int, float)) and np.isfinite(val)
        lo, hi = (float(spec["range"][0]), float(spec["range"][1]))
        status = ("not measured" if not finite
                  else "in band" if lo <= val <= hi
                  else "below" if val < lo else "above")
        rows.append({"key": key, "label": spec.get("label", key),
                     "value": (float(val) if finite else None),
                     "lo": lo, "hi": hi, "status": status})
    return rows


def _sections_figure(hm, summary, transom_offset, out: Path) -> Path:
    """Standalone port/starboard cross-section comparison figure."""
    fig, ax = plt.subplots(figsize=(10.5, 6.5))
    for lat in (-3, -2, -1, 0, 1, 2, 3):
        j = int(np.argmin(np.abs(hm.lat_centers - lat)))
        style = "-" if lat > 0 else ("--" if lat < 0 else "-")
        colour = ("k" if lat == 0
                  else plt.get_cmap("viridis")((abs(lat)) / 3.5))
        ax.plot(hm.fwd_centers, hm.z[:, j], style, color=colour, lw=1.6,
                label=f"{lat:+d} m" if lat else "0 (centre)")
    ax.axhline(0, color="k", lw=0.7)
    if transom_offset is not None:
        ax.axvline(float(transom_offset), color="#37474f", lw=1.2, ls=":")
        ax.text(float(transom_offset) + 0.05, ax.get_ylim()[1] * 0.9,
                "transom (est.)", fontsize=8, color="#37474f")
    surf = summary.surf_side
    ax.set(xlabel="downrange (m)", ylabel="height above datum (m)",
           title="Cross-sections by side — starboard solid"
                 + (" (surf side)" if surf == "starboard" else "")
                 + ", port dashed"
                 + (" (surf side)" if surf == "port" else ""))
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, title="lateral (starboard +)", ncol=2)
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return out


def build_report(
    root: str | Path, cfg: Config | None = None, out: str | Path | None = None,
    *, n_sections: int = 5,
) -> Path:
    """Render the run report to `reports/<run>_report.png`."""
    root = Path(root)
    cfg = cfg or load_config()
    transom_offset = cfg.data.get("capture", {}).get("transom_offset_m")
    stack = load_heightmap(root)
    hm = stack.mean
    # The stored heightmap already contains the flatten correction; the report
    # must say so everywhere a height could be read as a raw measurement.
    flat_model = FlattenModel.load(root) if flatten_enabled(cfg) else None
    summary, table = compute_metrics(hm, cfg, variance=stack.variance,
                                     foam=stack.foam,
                                     window_frames=int(stack.window),
                                     calibration_corrected=flat_model is not None)
    datum = pd.read_parquet(root / "datum.parquet")
    with open(root / "manifest.json") as fh:
        meta = json.load(fh)

    detected = table[table["detected"]] if len(table) else table
    lim = _sym_limit(hm.z)

    # Rows: main three, then the gate-audit table, then (optionally) flatten.
    n_rows = 6 if flat_model is not None else 5
    ratios = ([1.5, 1.0, 0.95, 0.40, 0.85]
              + ([0.75] if flat_model is not None else []))
    fig = plt.figure(figsize=(17.5, 18.4 + (3.4 if flat_model is not None else 0)))
    gs = GridSpec(n_rows, 3, figure=fig, height_ratios=ratios,
                  hspace=0.42, wspace=0.30)
    flat_row = 5

    # ---- 1. mean heightmap with crest line ----------------------------
    ax = fig.add_subplot(gs[0, :2])
    ax.set_facecolor(_DROPOUT)
    im = ax.imshow(hm.z, origin="lower", extent=hm.extent, aspect="equal",
                   cmap="RdBu_r", vmin=-lim, vmax=lim, interpolation="nearest")
    finite = np.isfinite(hm.z)
    if finite.sum() > 50:
        ax.contour(hm.lat_centers, hm.fwd_centers, np.where(finite, hm.z, np.nan),
                   levels=np.linspace(-lim, lim, 11), colors="k",
                   linewidths=0.4, alpha=0.4)
    # Only draw a crest line for a run that actually has a wave. Rejected
    # detections are noise, and drawing them as a "crest" invites the reader to
    # see a wave the pipeline explicitly declined to report.
    show_crest = summary.has_wave and len(detected) > 0
    if show_crest:
        ax.plot(detected["lateral"], detected["crest_forward"], color="#00c853",
                lw=2.2, label="crest line")
        ax.plot(detected["lateral"], detected["trough_forward"], color="#ff6d00",
                lw=1.4, ls="--", label="trough")
        ax.legend(loc="upper right", fontsize=8)
    sec_lat = (np.linspace(detected["lateral"].min(), detected["lateral"].max(),
                           n_sections)
               if show_crest and len(detected) >= n_sections
               else np.linspace(hm.lat_centers[0], hm.lat_centers[-1], n_sections))
    for s in sec_lat:
        ax.axvline(s, color="k", lw=0.7, ls=":", alpha=0.55)
    if transom_offset is not None and \
            hm.fwd_edges[0] <= float(transom_offset) <= hm.fwd_edges[-1]:
        ax.axhline(float(transom_offset), color="#37474f", lw=1.3, ls="--")
        ax.text(hm.lat_edges[0] + 0.15, float(transom_offset) + 0.08,
                "transom (est.)", fontsize=7.5, color="#37474f")
    ax.set(xlabel="lateral (m, starboard +)", ylabel="downrange (m)",
           title=f"Mean heightmap — {window_label(stack)} @ "
                 f"{hm.cell_size * 100:.0f} cm  (fill {hm.fill_fraction * 100:.0f}%)")
    fig.colorbar(im, ax=ax, label="height above datum (m)", shrink=0.86)

    # ---- 2. metric table ----------------------------------------------
    ax = fig.add_subplot(gs[0, 2])
    ax.axis("off")
    conf_colour = {"high": "#1b5e20", "medium": "#9e9d24", "low": "#e65100",
                   "none": "#b71c1c"}
    fit_text = (f"{summary.crest_fit_kind} "
                f"rms {_fmt(summary.crest_fit_rms, 'm', 2)}"
                if summary.crest_fit_kind else _ABSENT)
    peak_text = _fmt(summary.crest_forward_at_peak, " m", 2)
    if transom_offset is not None and \
            np.isfinite(summary.crest_forward_at_peak):
        peak_text += (f" (~{summary.crest_forward_at_peak - float(transom_offset):.1f}"
                      f" m aft of transom)")
    rows = [
        ("wave detected", "yes" if summary.has_wave else "NO"),
        ("meas. confidence", summary.measurement_confidence),
        ("crest height", _fmt(summary.crest_height, " m")),
        ("  median / section", _fmt(summary.crest_height_median, " m")),
        ("face height (median)", _fmt(summary.face_height_median, " m")),
        ("trough depth (median)", _fmt(summary.trough_depth_median, " m")),
        ("face steepness", _fmt(summary.face_steepness, "", 3)),
        ("  gradient (datum)", _fmt(summary.steepness_datum, "", 3)),
        ("wavelength", _fmt(summary.wavelength, " m", 2)),
        ("usable width", _fmt(summary.usable_width, " m", 2)),
        ("crest angle", _fmt(summary.crest_angle_deg, " deg", 1)),
        ("V vertex lateral", _fmt(summary.crest_vertex_lateral, " m", 2)),
        ("crest model", fit_text),
        ("crest fwd @ peak", peak_text),
        ("pocket length", _fmt(summary.pocket_length, " m", 2)),
        ("foam on face", _fmt(summary.foam_fraction_on_face, "", 3)),
        ("cleanliness (std)", _fmt(
            summary.cleanliness_std * 1000 if np.isfinite(summary.cleanliness_std)
            else np.nan, " mm", 1)),
        ("sections detected", f"{summary.n_detected}/{summary.n_sections}"),
        ("face fill", _fmt(summary.face_fill_fraction * 100
                           if np.isfinite(summary.face_fill_fraction) else np.nan,
                           " %", 0)),
    ]
    y = 0.99
    ax.text(0.0, y, "METRICS", fontsize=11, weight="bold", va="top")
    y -= 0.05
    for key, val in rows:
        colour = "k"
        weight = "normal"
        if key == "meas. confidence":
            colour = conf_colour.get(summary.measurement_confidence, "k")
            weight = "bold"
        if key == "wave detected" and val == "NO":
            colour, weight = conf_colour["none"], "bold"
        ax.text(0.0, y, key, fontsize=8.5, va="top")
        ax.text(1.0, y, val, fontsize=8.5, va="top", ha="right",
                color=colour, weight=weight)
        y -= 0.044
        if key == "meas. confidence":
            ax.text(0.03, y, f"{summary.measurement_confidence_reason}",
                    fontsize=6.5, va="top", color=colour, style="italic")
            y -= 0.028
            ax.text(0.03, y, "how much to trust the numbers,",
                    fontsize=6.5, va="top", color="#555555", style="italic")
            y -= 0.026
            ax.text(0.03, y, "not how good the wave is", fontsize=6.5,
                    va="top", color="#555555", style="italic")
            y -= 0.032
    y -= 0.015
    ax.text(0.0, y, "FLAGS", fontsize=10, weight="bold", va="top")
    y -= 0.05
    if summary.flags:
        for f in summary.flags:
            ax.text(0.0, y, f"• {f}", fontsize=8, va="top", color="#e65100",
                    wrap=True)
            y -= 0.045
    else:
        ax.text(0.0, y, "• none", fontsize=8, va="top", color="#1b5e20")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    # ---- 3. lateral cross-sections ------------------------------------
    ax = fig.add_subplot(gs[1, 0])
    for s in sec_lat:
        j = int(np.argmin(np.abs(hm.lat_centers - s)))
        ax.plot(hm.fwd_centers, hm.z[:, j], lw=1.2, label=f"{hm.lat_centers[j]:+.1f}")
    ax.axhline(0, color="k", lw=0.7)
    ax.set(xlabel="downrange (m)", ylabel="height (m)",
           title="Cross-sections through the wave face")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, title="lateral (m)", ncol=2)

    # ---- 4. crest line profile ----------------------------------------
    ax = fig.add_subplot(gs[1, 1])
    if show_crest:
        ax.plot(detected["lateral"], detected["crest_height"], lw=1.8,
                color="#00695c", label="crest height")
        ax.set_ylabel("crest height (m)", color="#00695c")
        ax2 = ax.twinx()
        ax2.plot(detected["lateral"], detected["crest_forward"], lw=1.4,
                 color="#6a1b9a", ls="--", label="crest position")
        if summary.crest_fit_kind:
            xs = np.linspace(detected["lateral"].min(),
                             detected["lateral"].max(), 100)
            if summary.crest_fit_kind == "v":
                slope, lat0, off = summary.crest_fit_params
                model = off + slope * np.abs(xs - lat0)
            else:
                model = np.polyval(summary.crest_fit_params, xs)
            ax2.plot(xs, model, lw=1.0, color="#6a1b9a", alpha=0.45,
                     label=f"{summary.crest_fit_kind} fit")
        ax2.set_ylabel("crest downrange (m)", color="#6a1b9a")
        ax.set_title(
            f"Crest line  ({summary.crest_fit_kind} fit, "
            f"rms {summary.crest_fit_rms:.2f} m, "
            f"angle {summary.crest_angle_deg:.0f} deg)")
    else:
        msg = ("no coherent crest line\n"
               f"({summary.n_detected}/{summary.n_sections} sections detected, "
               f"fit rms {summary.crest_fit_rms:.2f} m, "
               f"step median {summary.crest_step_median:.2f} m)"
               if summary.n_detected else "no crest detected")
        ax.text(0.5, 0.5, msg, ha="center", va="center", fontsize=11,
                color="#b71c1c", transform=ax.transAxes)
        ax.set_title("Crest line")
    ax.set_xlabel("lateral (m)")
    ax.grid(alpha=0.3)

    # ---- 5. variance / cleanliness ------------------------------------
    ax = fig.add_subplot(gs[1, 2])
    ax.set_facecolor(_DROPOUT)
    std_mm = stack.std * 1000.0
    vmax = float(np.nanpercentile(std_mm, 98)) if np.isfinite(std_mm).any() else 1.0
    im = ax.imshow(std_mm, origin="lower", extent=hm.extent, aspect="equal",
                   cmap="magma", vmin=0, vmax=vmax, interpolation="nearest")
    ax.set(xlabel="lateral (m)", ylabel="downrange (m)",
           title="Temporal std (cleanliness)")
    fig.colorbar(im, ax=ax, label="mm", shrink=0.86)

    # ---- 6. foam map or dropout map -----------------------------------
    ax = fig.add_subplot(gs[2, 0])
    ax.set_facecolor(_DROPOUT)
    if stack.foam is not None:
        # cividis, not a white-topped map: foam=1 must not look like an empty cell.
        im = ax.imshow(stack.foam, origin="lower", extent=hm.extent,
                       aspect="equal", cmap="cividis", vmin=0, vmax=1,
                       interpolation="nearest")
        ax.set_title("Foam fraction (from RGB)  — grey = no data")
        fig.colorbar(im, ax=ax, shrink=0.86)
    else:
        n = stack.n_frames.astype(float)
        n[n == 0] = np.nan
        im = ax.imshow(n, origin="lower", extent=hm.extent, aspect="equal",
                       cmap="viridis", vmin=0, vmax=stack.window,
                       interpolation="nearest")
        ax.set_title(f"Frames contributing per cell (of {stack.window})\n"
                     "no RGB: foam unavailable")
        fig.colorbar(im, ax=ax, shrink=0.86)
    ax.set(xlabel="lateral (m)", ylabel="downrange (m)")

    # ---- 7-8. datum diagnostics ---------------------------------------
    ax = fig.add_subplot(gs[2, 1])
    ax.plot(datum.frame_id, datum.residual_rms * 1000, lw=1.1, label="residual RMS")
    ax.axhline(20, color="#b71c1c", lw=0.8, ls="--", label="2 cm expectation")
    # The datum is only as good as the water it was fit to; say which water.
    region = (str(datum.fit_region.mode().iat[0])
              if "fit_region" in datum.columns and datum.fit_region.any() else "")
    title = "Plane-fit residual"
    if region:
        title += f"\nfit region: {region}"
    ax.set(xlabel="frame", ylabel="mm", title=title)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)

    ax = fig.add_subplot(gs[2, 2])
    ax.plot(datum.frame_id, datum.inlier_fraction, lw=1.1, color="#1565c0")
    ax.set_ylabel("inlier fraction", color="#1565c0")
    ax.set_ylim(0, 1)
    ax2 = ax.twinx()
    ax2.plot(datum.frame_id, datum.camera_height, lw=1.1, color="#2e7d32")
    ax2.set_ylabel("camera height (m)", color="#2e7d32")
    ax.set(xlabel="frame", title="Datum quality")
    ax.grid(alpha=0.3)

    # ---- 8b. gate audit table ------------------------------------------
    ax = fig.add_subplot(gs[3, :])
    ax.axis("off")
    ax.text(0.0, 1.0, "GATES — every check that can flip has_wave or degrade "
            "confidence", fontsize=10, weight="bold", va="top")
    cols = [(0.00, "result"), (0.06, "gate"), (0.30, "measured"),
            (0.40, "threshold"), (0.52, "affects"), (0.62, "config key")]
    y = 0.80
    for x, label in cols:
        ax.text(x, y, label, fontsize=8, va="top", weight="bold",
                color="#555555")
    y -= 0.14
    for g in summary.gates:
        colour = "#1b5e20" if g["passed"] else "#b71c1c"
        vals = [("PASS" if g["passed"] else "FAIL"), g["gate"],
                (f"{g['value']:.3f}" if np.isfinite(g["value"]) else _ABSENT),
                f"{g['op']} {g['threshold']:g}", g["affects"], g["config_key"]]
        for (x, _), v in zip(cols, vals):
            ax.text(x, y, str(v), fontsize=8, va="top",
                    color=colour if v in ("PASS", "FAIL") else "k",
                    weight="bold" if v == "FAIL" else "normal")
        y -= 0.13
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    # ---- 8c. per-side table --------------------------------------------
    ax = fig.add_subplot(gs[4, 0])
    ax.axis("off")
    ax.text(0.0, 1.0, "PER SIDE — surf vs non-surf", fontsize=10,
            weight="bold", va="top")
    ps = summary.per_side or {}
    surf = summary.surf_side
    if ps.get("starboard", {}).get("n_sections") or \
            ps.get("port", {}).get("n_sections"):
        cols = [(0.00, ""), (0.46, "stbd"), (0.68, "port"), (0.88, "s/p")]
        for x, lab in cols[1:]:
            tag = " *" if surf == {"stbd": "starboard", "port": "port",
                                   "s/p": ""}.get(lab, "") else ""
            ax.text(x, 0.90, lab + tag, fontsize=8, weight="bold", va="top")
        rows_ps = [
            ("peak crest (m)", "peak_crest_height", 3),
            ("crest fwd @ peak (m)", "crest_forward_at_peak", 2),
            ("median face height (m)", "median_face_height", 3),
            ("median trough depth (m)", "median_trough_depth", 3),
            ("median steepness", "median_face_steepness", 3),
            ("max face slope", "max_face_slope", 2),
        ]
        ratios_d = ps.get("surf_over_nonsurf", {})
        y = 0.80
        for label, key, dig in rows_ps:
            s_v = ps.get("starboard", {}).get(key)
            p_v = ps.get("port", {}).get(key)
            r = ratios_d.get(key)
            if surf == "port" and r is not None and np.isfinite(r) and r != 0:
                r = 1.0 / r   # displayed column ratio is always stbd/port
            ax.text(0.00, y, label, fontsize=8, va="top")
            for x, v in ((0.46, s_v), (0.68, p_v), (0.88, r)):
                ax.text(x, y, _fmt(v, "", dig) if v is not None else _ABSENT,
                        fontsize=8, va="top")
            y -= 0.085
        bf = (summary.curl or {}).get("bimodal_fraction", {})
        ax.text(0.00, y, "curl: bimodal fraction", fontsize=8, va="top")
        ax.text(0.46, y, _fmt(bf.get("starboard"), "", 2), fontsize=8, va="top")
        ax.text(0.68, y, _fmt(bf.get("port"), "", 2), fontsize=8, va="top")
        y -= 0.085
        ax.text(0.00, y, f"* surf side: {surf}. Cleanliness and foam need "
                         "multi-frame / RGB — not measurable on this frame.",
                fontsize=6.6, va="top", color="#555555", style="italic")
    else:
        ax.text(0.0, 0.8, "no per-side data (no wave certified)", fontsize=9,
                va="top", color="#777777")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    # ---- 8d. scorecard -------------------------------------------------
    ax = fig.add_subplot(gs[4, 1:])
    ax.axis("off")
    ax.text(0.0, 1.0, "SCORECARD — surf-side values vs target bands "
            "(anchor: 2026-08-26 reference wave)", fontsize=10,
            weight="bold", va="top")
    rows_sc = scorecard_rows(summary.to_dict(), cfg)
    y = 0.88
    band_x0, band_x1 = 0.42, 0.72       # target band in panel coordinates
    status_colour = {"in band": "#1b5e20", "below": "#e65100",
                     "above": "#e65100", "not measured": "#9e9e9e"}
    for r in rows_sc:
        ax.text(0.0, y, r["label"], fontsize=8, va="top")
        ax.add_patch(plt.Rectangle((band_x0, y - 0.052), band_x1 - band_x0,
                                   0.045, color="#1b5e20", alpha=0.15))
        ax.text(band_x0, y - 0.066, f"{r['lo']:g}", fontsize=6, va="top",
                color="#777777")
        ax.text(band_x1, y - 0.066, f"{r['hi']:g}", fontsize=6, va="top",
                ha="right", color="#777777")
        if r["value"] is not None:
            span = max(r["hi"] - r["lo"], 1e-9)
            x = band_x0 + (band_x1 - band_x0) * (r["value"] - r["lo"]) / span
            x = min(max(x, 0.30), 0.86)
            ax.plot([x], [y - 0.030], marker="v", ms=7,
                    color=status_colour[r["status"]], clip_on=False)
            ax.text(0.90, y, f"{r['value']:.3g} — {r['status']}", fontsize=8,
                    va="top", color=status_colour[r["status"]])
        else:
            ax.text(0.90, y, "not measured", fontsize=8, va="top",
                    color=status_colour["not measured"])
        y -= 0.092
    ax.text(0.0, y - 0.01, "no overall grade yet — comes from the "
            "rider-rating matrix", fontsize=7, va="top", color="#555555",
            style="italic")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    # ---- 9. flatten calibration panels (only when the stage ran) -------
    if flat_model is not None:
        d = flat_model.diagnostics
        us = flat_model.u_scale

        ax = fig.add_subplot(gs[flat_row, 0])
        u = np.linspace(-us, us, 200)
        ax.plot(np.degrees(u), flat_model.theta(u) * 1000, lw=1.8,
                color="#b71c1c")
        ax.axhline(0, color="k", lw=0.7)
        ax.set(xlabel="image azimuth (deg, camera-right +)",
               ylabel="theta (mrad)",
               title="Fitted calibration error theta(u)\n"
                     "correction = theta × range, SUBTRACTED from all heights")
        ax2 = ax.twinx()
        ax2.set_ylim(np.array(ax.get_ylim()) / 1000 * 10 * 100)
        ax2.set_ylabel("correction at 10 m range (cm)")
        ax.grid(alpha=0.3)

        ax = fig.add_subplot(gs[flat_row, 1])
        pre, post = d.get("band_medians_pre", {}), d.get("band_medians_post", {})
        lats = sorted(int(k) for k in pre)
        pv = [pre[f"{c:+d}"] for c in lats]
        qv = [post[f"{c:+d}"] for c in lats]
        ax.axhspan(-5, 5, color="#1b5e20", alpha=0.10, label="±5 cm target")
        ax.plot(lats, [v * 100 if v is not None else np.nan for v in pv],
                "o-", lw=1.6, color="#e65100", label="before")
        ax.plot(lats, [v * 100 if v is not None else np.nan for v in qv],
                "o-", lw=1.6, color="#1b5e20", label="after")
        ax.axhline(0, color="k", lw=0.7)
        ax.set(xlabel="lateral band centre (m)", ylabel="median height (cm)",
               title="Far-field band medians (fwd 8–18 m)\nbefore / after correction")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)

        ax = fig.add_subplot(gs[flat_row, 2])
        ax.axis("off")
        box = d.get("correction_in_wake_box", {})
        ca = d.get("correction_at", {})
        lines = [
            ("fit region", d.get("fit_region", "?")),
            ("fit points", f"{d.get('n_fit_points', 0):,}"),
            ("flat-water RMS", f"{d.get('pre_rms_m', np.nan) * 1000:.0f} → "
                               f"{d.get('post_rms_m', np.nan) * 1000:.0f} mm"),
        ] + [(f"corr @ {k}", _fmt(v * 100 if v is not None else np.nan,
                                  " cm", 1)) for k, v in ca.items()] + [
            ("corr in wake box", f"{box.get('min_m', np.nan) * 100:+.0f} … "
                                 f"{box.get('max_m', np.nan) * 100:+.0f} cm"),
        ]
        y = 0.95
        ax.text(0.0, y, "CALIBRATION CORRECTION (flatten)", fontsize=10,
                weight="bold", va="top", color="#b71c1c")
        y -= 0.11
        for key, val in lines:
            ax.text(0.0, y, key, fontsize=8.5, va="top")
            ax.text(1.0, y, str(val), fontsize=8.5, va="top", ha="right")
            y -= 0.085
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)

    flagged = int((~datum.ok).sum())
    short = meta.get("n_frames", 0) - meta.get("n_frames_ok", 0)
    banner = ("*** CALIBRATION CORRECTED — a fitted stereo-error model was "
              "subtracted from every height; not a raw measurement ***\n"
              if flat_model is not None else "")
    fig.suptitle(
        f"{banner}wakepipe run report — {root.name}\n"
        f"{meta['n_frames']} frames ({short} excluded at ingest), "
        f"{meta['total_points']:,} points, rgb={meta['has_rgb']}   |   "
        f"averaging window: {window_label(stack)}   |   "
        f"datum residual median {datum.residual_rms.median() * 1000:.1f} mm, "
        f"{flagged} frame(s) flagged   |   measurement confidence: "
        f"{summary.measurement_confidence} "
        f"({summary.measurement_confidence_reason})",
        fontsize=12.5,
    )

    out = Path(out) if out else Path("reports") / f"{root.name}_report.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=105, bbox_inches="tight")
    plt.close(fig)
    # Companion figure: port/starboard cross-section comparison.
    _sections_figure(hm, summary, transom_offset,
                     out.with_name(f"{root.name}_sections.png"))
    return out
