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


def build_report(
    root: str | Path, cfg: Config | None = None, out: str | Path | None = None,
    *, n_sections: int = 5,
) -> Path:
    """Render the run report to `reports/<run>_report.png`."""
    root = Path(root)
    cfg = cfg or load_config()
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
    n_rows = 5 if flat_model is not None else 4
    ratios = [1.5, 1.0, 0.95, 0.40] + ([0.75] if flat_model is not None else [])
    fig = plt.figure(figsize=(17.5, 15.3 + (3.4 if flat_model is not None else 0)))
    gs = GridSpec(n_rows, 3, figure=fig, height_ratios=ratios,
                  hspace=0.42, wspace=0.30)
    flat_row = 4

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
    ax.set(xlabel="lateral (m, starboard +)", ylabel="downrange (m)",
           title=f"Mean heightmap — {window_label(stack)} @ "
                 f"{hm.cell_size * 100:.0f} cm  (fill {hm.fill_fraction * 100:.0f}%)")
    fig.colorbar(im, ax=ax, label="height above datum (m)", shrink=0.86)

    # ---- 2. metric table ----------------------------------------------
    ax = fig.add_subplot(gs[0, 2])
    ax.axis("off")
    conf_colour = {"high": "#1b5e20", "medium": "#9e9d24", "low": "#e65100",
                   "none": "#b71c1c"}
    conf_text = summary.confidence + (
        f" (cap: {summary.confidence_cap})" if summary.confidence_cap else "")
    fit_text = (f"{summary.crest_fit_kind} "
                f"rms {_fmt(summary.crest_fit_rms, 'm', 2)}"
                if summary.crest_fit_kind else _ABSENT)
    rows = [
        ("wave detected", "yes" if summary.has_wave else "NO"),
        ("confidence", conf_text),
        ("crest height", _fmt(summary.crest_height, " m")),
        ("  median / section", _fmt(summary.crest_height_median, " m")),
        ("face steepness", _fmt(summary.face_steepness, "", 3)),
        ("wavelength", _fmt(summary.wavelength, " m", 2)),
        ("usable width", _fmt(summary.usable_width, " m", 2)),
        ("crest curvature", _fmt(summary.crest_curvature, " 1/m", 4)),
        ("crest angle", _fmt(summary.crest_angle_deg, " deg", 1)),
        ("crest model", fit_text),
        ("crest fwd @ peak", _fmt(summary.crest_forward_at_peak, " m", 2)),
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
    y = 0.98
    ax.text(0.0, y, "METRICS", fontsize=11, weight="bold", va="top")
    y -= 0.06
    for key, val in rows:
        colour = "k"
        weight = "normal"
        if key == "confidence":
            colour = conf_colour.get(summary.confidence, "k")
            weight = "bold"
        if key == "wave detected" and val == "NO":
            colour, weight = conf_colour["none"], "bold"
        ax.text(0.0, y, key, fontsize=9, va="top")
        ax.text(1.0, y, val, fontsize=9, va="top", ha="right",
                color=colour, weight=weight)
        y -= 0.052
        if key == "confidence":
            # The structural caps, stated where the value is read.
            ax.text(0.03, y, "1-frame window caps at low;", fontsize=6.5,
                    va="top", color="#555555", style="italic")
            y -= 0.032
            ax.text(0.03, y, "calibration-corrected caps at medium",
                    fontsize=6.5, va="top", color="#555555", style="italic")
            y -= 0.038
    y -= 0.02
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

    # ---- 9. flatten calibration panels (only when the stage ran) -------
    if flat_model is not None:
        d = flat_model.diagnostics
        us = flat_model.u_scale

        ax = fig.add_subplot(gs[flat_row, 0])
        u = np.linspace(-us, us, 200)
        ax.plot(np.degrees(u), flat_model.theta(u) * 1000, lw=1.8,
                color="#b71c1c")
        ax.axhline(0, color="k", lw=0.7)
        ax.set(xlabel="image azimuth (deg, starboard +)",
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
        f"{flagged} frame(s) flagged   |   confidence: {summary.confidence}",
        fontsize=12.5,
    )

    out = Path(out) if out else Path("reports") / f"{root.name}_report.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=105, bbox_inches="tight")
    plt.close(fig)
    return out
