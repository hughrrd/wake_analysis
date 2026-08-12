"""Streamlit GUI for wakepipe.

A thin orchestration layer: every computation lives in the package, the app only
collects parameters, launches `wakepipe.runner` as a separate process, and
displays what the run wrote to disk.

Launch with `wakepipe gui`, or `streamlit run app.py`.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import streamlit as st
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Absolute imports, not relative: Streamlit executes this file as a top-level
# script, where a relative import has no parent package.
from wakepipe.config import DEFAULT_CONFIG_PATH, load_config  # noqa: E402
from wakepipe.pipeline import load_heightmap  # noqa: E402
from wakepipe.runner import (  # noqa: E402
    LOG_FILE, start_background, tail, write_config_snapshot,
)
from wakepipe.runstate import (  # noqa: E402
    COMPLETE, FAILED, RunState, discover_runs, is_converted, load_or_infer,
)

PROCESSED = Path("data/processed")
CONFIGS = Path("configs")
REPORTS = Path("reports")

_STATUS_ICON = {
    "pending": "⬜", "running": "🔄", "complete": "✅",
    "failed": "❌", "skipped": "⏭️", "partial": "🟨",
}


# ----------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------

def _icon(status: str) -> str:
    return _STATUS_ICON.get(status, "❔")


def _human_size(path: Path) -> str:
    try:
        n = path.stat().st_size
    except OSError:
        return "?"
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} PB"


def _config_choices() -> list[Path]:
    return sorted(CONFIGS.glob("*.yaml")) if CONFIGS.is_dir() else []


def _deep_set(d: dict, path: tuple[str, ...], value) -> None:
    node = d
    for k in path[:-1]:
        node = node.setdefault(k, {})
    node[path[-1]] = value


def _report_path(run_name: str) -> Path:
    return REPORTS / f"{run_name}_report.png"


def _metrics(run_dir: Path) -> dict:
    p = run_dir / "metrics.json"
    if not p.exists():
        return {}
    try:
        with open(p) as fh:
            return json.load(fh)
    except (OSError, json.JSONDecodeError):
        return {}


def _num(v) -> float:
    """Numeric cell value, or NaN so the table shows a blank instead of 'None'."""
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return float(v)
    return float("nan")


def _wave_badge(m: dict) -> str:
    if not m:
        return "—"
    if not m.get("has_wave"):
        return "⚠️ no wave"
    return {"high": "✅ wave (high)", "low": "🟨 wave (low)"}.get(
        m.get("confidence"), "wave")


# ----------------------------------------------------------------------
# Tab 1 -- New Run
# ----------------------------------------------------------------------

def tab_new_run() -> None:
    st.subheader("New run")

    source = st.text_input(
        "Source point cloud (.xyz)",
        value=st.session_state.get("last_source", ""),
        placeholder="data/raw/capture.xyz",
        help="Path on this machine. These files are tens of GB, so there is no "
             "upload widget -- the pipeline streams the file in place.",
    )
    src_path = Path(source) if source else None
    if source:
        if src_path.exists():
            st.caption(f"✅ found — {_human_size(src_path)}")
        else:
            st.error(f"Not found: {source}")

    col1, col2 = st.columns(2)
    with col1:
        default_name = src_path.stem if src_path else "run01"
        run_name = st.text_input("Run name", value=default_name)
    with col2:
        choices = _config_choices()
        labels = [str(p) for p in choices] + ["(packaged defaults)"]
        picked = st.selectbox("Base config", labels,
                              index=min(len(labels) - 1, 0) if choices else 0)

    base_path = None if picked == "(packaged defaults)" else Path(picked)
    try:
        cfg = load_config(base_path)
    except Exception as exc:  # noqa: BLE001
        st.error(f"Could not load config: {exc}")
        return
    overrides = json.loads(json.dumps(cfg.data))  # deep copy

    st.markdown("**Key parameters** — edit before running; the effective config "
                "is saved with the run.")
    c1, c2, c3 = st.columns(3)
    with c1:
        fps_known = st.checkbox(
            "Frame rate known", value=cfg.fps is not None,
            help="The ZED .xyz export carries no timestamps. Without fps, "
                 "averaging windows must be expressed in frames.")
        fps = st.number_input("fps", 1.0, 240.0, float(cfg.fps or 30.0), 1.0,
                              disabled=not fps_known)
        _deep_set(overrides, ("capture", "fps"), fps if fps_known else None)

        window = st.number_input(
            "Temporal window (frames)", 1, 100_000,
            int(cfg.section("temporal", "window_frames") or 150), 10)
        _deep_set(overrides, ("temporal", "window_frames"), int(window))
        _deep_set(overrides, ("temporal", "window_seconds"), None)

    with c2:
        cell = st.number_input(
            "Grid cell size (m)", 0.01, 0.50,
            float(cfg.section("raster", "cell_size")), 0.01, format="%.3f")
        _deep_set(overrides, ("raster", "cell_size"), float(cell))

        voxel = st.number_input(
            "Convert voxel size (m, 0 = off)", 0.0, 0.50,
            float(cfg.section("convert", "voxel_size") or 0.0), 0.005,
            format="%.3f")
        _deep_set(overrides, ("convert", "voxel_size"),
                  float(voxel) if voxel > 0 else None)

        max_frames = st.number_input(
            "Max frames (0 = all)", 0, 1_000_000, 0, 10,
            help="Convert only the first N frames, for a quick slice.")

    roi = cfg.section("datum", "roi")
    with c3:
        st.caption("Datum ROI — the plane is fit to undisturbed water only")
        lat_ex = st.number_input("lateral_exclude (m)", 0.0, 30.0,
                                 float(roi["lateral_exclude"]), 0.5,
                                 help="Mask out |lateral| below this: the wake.")
        lat_max = st.number_input("lateral_max (m)", 0.5, 40.0,
                                  float(roi["lateral_max"]), 0.5)
        fwd_min = st.number_input("forward_min (m)", 0.0, 40.0,
                                  float(roi["forward_min"]), 0.5)
        fwd_max = st.number_input("forward_max (m)", 0.5, 60.0,
                                  float(roi["forward_max"]), 0.5)
    for key, val in (("lateral_exclude", lat_ex), ("lateral_max", lat_max),
                     ("forward_min", fwd_min), ("forward_max", fwd_max)):
        _deep_set(overrides, ("datum", "roi", key), float(val))

    if lat_ex >= lat_max:
        st.warning("lateral_exclude must be below lateral_max, or the datum ROI "
                   "is empty and the fit falls back to the whole cloud.")
    if fwd_min >= fwd_max:
        st.warning("forward_min must be below forward_max.")

    with st.expander("Effective config"):
        st.code(yaml.safe_dump(overrides, sort_keys=False), language="yaml")

    run_dir = PROCESSED / run_name if run_name else None
    skip_convert = False
    if run_dir and is_converted(run_dir):
        st.info(f"`{run_dir}` already holds a converted frame store.")
        skip_convert = st.checkbox("Skip convert and reuse it", value=True)

    active = st.session_state.get("active_run")
    disabled = bool(active) or not run_name or (
        not skip_convert and (not source or not (src_path and src_path.exists())))

    if st.button("▶ Run pipeline", type="primary", disabled=disabled):
        run_dir.mkdir(parents=True, exist_ok=True)
        write_config_snapshot(run_dir, overrides)
        state = RunState(name=run_name, source=str(src_path or ""),
                         config_path=str(base_path or DEFAULT_CONFIG_PATH),
                         config=overrides)
        state.save(run_dir)
        (run_dir / LOG_FILE).write_text("")   # fresh log per launch
        start_background(run_dir, source=str(src_path or ""),
                         skip_convert=skip_convert,
                         max_frames=int(max_frames) or None)
        st.session_state["active_run"] = run_name
        st.session_state["last_source"] = source
        st.rerun()

    if active:
        _render_progress(PROCESSED / active, active)


@st.fragment(run_every=2.0)
def _render_progress(run_dir: Path, run_name: str) -> None:
    """Poll the run's state file and log. Runs on a timer, off the main thread."""
    st.divider()
    st.markdown(f"### Run `{run_name}`")
    try:
        state = load_or_infer(run_dir)
    except Exception as exc:  # noqa: BLE001
        st.error(f"Could not read run state: {exc}")
        return

    st.progress(state.progress, text=f"{state.done_stages}/{len(state.stages)} stages")

    cols = st.columns(len(state.stages))
    for col, stage in zip(cols, state.stages):
        with col:
            took = f"{stage.elapsed_s:.1f}s" if stage.elapsed_s else ""
            st.metric(f"{_icon(stage.status)} {stage.name}", stage.status, took)

    if state.status == FAILED:
        st.error(f"Run failed — {state.error}")
        failed = next((s for s in state.stages if s.status == FAILED), None)
        if failed and failed.error:
            st.caption("The run is marked failed; later stages did not execute.")
    elif state.status == COMPLETE:
        st.success(f"Run complete in "
                   f"{sum(s.elapsed_s or 0 for s in state.stages):.1f}s total")
        m = _metrics(run_dir)
        if m:
            st.markdown(f"**Result:** {_wave_badge(m)}")

    log = tail(run_dir / LOG_FILE)
    st.text_area("Log", value=log or "(waiting for output…)", height=320,
                 key=f"log_{run_name}")

    if state.status in (COMPLETE, FAILED):
        if st.button("Clear", key=f"clear_{run_name}"):
            st.session_state.pop("active_run", None)
            st.rerun()


# ----------------------------------------------------------------------
# Tab 2 -- Runs
# ----------------------------------------------------------------------

def tab_runs() -> None:
    st.subheader("Runs")
    runs = discover_runs(PROCESSED)
    if not runs:
        st.info(f"No runs found under `{PROCESSED}`. Create one in **New Run**.")
        return

    rows = []
    for r in runs:
        h = r.headline
        rows.append({
            "run": r.name,
            "status": f"{_icon(r.status)} {r.status}",
            "wave": _wave_badge(h),
            "crest height (m)": _num(h.get("crest_height")),
            "steepness": _num(h.get("face_steepness")),
            "pocket (m)": _num(h.get("pocket_length")),
            "cleanliness (mm)": _num(h.get("cleanliness_std")) * 1000,
            "updated": r.updated_at,
        })
    table = pd.DataFrame(rows)
    event = st.dataframe(
        table, hide_index=True, width="stretch",
        on_select="rerun", selection_mode="single-row",
        column_config={
            "crest height (m)": st.column_config.NumberColumn(format="%.3f"),
            "steepness": st.column_config.NumberColumn(format="%.3f"),
            "pocket (m)": st.column_config.NumberColumn(format="%.2f"),
            "cleanliness (mm)": st.column_config.NumberColumn(format="%.1f"),
        },
    )

    picked = event.selection.rows if event and event.selection else []
    name = table.iloc[picked[0]]["run"] if picked else st.selectbox(
        "Or choose a run", [r.name for r in runs])
    _render_run_detail(PROCESSED / name, name)


def _render_run_detail(run_dir: Path, name: str) -> None:
    st.divider()
    st.markdown(f"### `{name}`")
    state = load_or_infer(run_dir)
    m = _metrics(run_dir)

    if m and not m.get("has_wave"):
        st.warning(f"**No wave detected** — confidence `{m.get('confidence')}`. "
                   "Geometric metrics are absent by design, not zero.")
    for flag in (m.get("flags") or []):
        st.caption(f"⚑ {flag}")

    report = _report_path(name)
    if report.exists():
        st.image(str(report), caption=str(report), width="stretch")
    else:
        st.info("No report figure yet — run the report stage.")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Metrics**")
        if m:
            show = {k: v for k, v in m.items()
                    if k not in ("flags", "run") and not isinstance(v, list)}
            # Values mix str, bool, float and None; render them as text so
            # Arrow gets a single homogeneous column.
            st.dataframe(
                pd.DataFrame({"metric": list(show),
                              "value": [_show(v) for v in show.values()]}),
                hide_index=True, width="stretch", height=430)
        else:
            st.caption("metrics.json not present.")
    with c2:
        st.markdown("**Stages**")
        st.dataframe(pd.DataFrame([
            {"stage": s.name, "status": f"{_icon(s.status)} {s.status}",
             "elapsed (s)": s.elapsed_s, "error": s.error}
            for s in state.stages]), hide_index=True, width="stretch")
        if state.inferred:
            st.caption("State inferred from files on disk (run predates the GUI).")

    dat = run_dir / "datum.parquet"
    if dat.exists():
        with st.expander("Datum diagnostics"):
            d = pd.read_parquet(dat)
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("residual RMS (median)",
                      f"{d.residual_rms.median() * 1000:.1f} mm")
            k2.metric("inlier fraction", f"{d.inlier_fraction.median():.2f}")
            k3.metric("camera height", f"{d.camera_height.median():.3f} m")
            k4.metric("frames flagged", f"{int((~d.ok).sum())}/{len(d)}")
            st.line_chart(d.set_index("frame_id")[["residual_rms",
                                                   "inlier_fraction"]])
            st.dataframe(d.head(200), hide_index=True, width="stretch")

    sections = run_dir / "metrics.csv"
    if sections.exists():
        with st.expander("Per-section metrics"):
            st.dataframe(pd.read_csv(sections), hide_index=True,
                         width="stretch")

    cfg_file = run_dir / "config.yaml"
    with st.expander("Config that produced this run"):
        if cfg_file.exists():
            st.code(cfg_file.read_text(), language="yaml")
        else:
            st.caption("No config snapshot (run predates the GUI).")

    log = run_dir / LOG_FILE
    if log.exists():
        with st.expander("Run log"):
            st.text(tail(log, 600))


# ----------------------------------------------------------------------
# Tab 3 -- Compare
# ----------------------------------------------------------------------

def tab_compare() -> None:
    st.subheader("Compare runs")
    runs = [r for r in discover_runs(PROCESSED)
            if (PROCESSED / r.name / "heightmap.npz").exists()]
    if len(runs) < 2:
        st.info("Two runs with heightmaps are needed to compare. "
                f"Found {len(runs)}.")
        return

    names = [r.name for r in runs]
    c1, c2 = st.columns(2)
    a = c1.selectbox("Run A", names, index=0)
    b = c2.selectbox("Run B", names, index=min(1, len(names) - 1))
    if a == b:
        st.warning("Pick two different runs.")
        return

    ma, mb = _metrics(PROCESSED / a), _metrics(PROCESSED / b)
    for name, m in ((a, ma), (b, mb)):
        if m and not m.get("has_wave"):
            st.warning(f"**{name}** reports no wave — shown for reference, but "
                       "its geometric metrics are absent.")

    try:
        sa = load_heightmap(PROCESSED / a)
        sb = load_heightmap(PROCESSED / b)
    except Exception as exc:  # noqa: BLE001
        st.error(f"Could not load heightmaps: {exc}")
        return

    both = np.concatenate([sa.mean.z[np.isfinite(sa.mean.z)].ravel(),
                           sb.mean.z[np.isfinite(sb.mean.z)].ravel()])
    lim = float(max(np.percentile(np.abs(both), 99), 1e-3)) if both.size else 1.0

    st.markdown("#### Heightmaps — shared colour scale")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    for ax, stack, name in ((axes[0], sa, a), (axes[1], sb, b)):
        ax.set_facecolor("#b0b0b0")
        im = ax.imshow(stack.mean.z, origin="lower", extent=stack.mean.extent,
                       aspect="equal", cmap="RdBu_r", vmin=-lim, vmax=lim,
                       interpolation="nearest")
        ax.set(title=name, xlabel="lateral (m)", ylabel="downrange (m)")
        fig.colorbar(im, ax=ax, shrink=0.85, label="height (m)")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.markdown("#### Centreline and face cross-sections")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))
    for stack, name, colour in ((sa, a, "#1565c0"), (sb, b, "#c62828")):
        hm = stack.mean
        centre = np.abs(hm.lat_centers) <= 1.0
        block = hm.z[:, centre]
        prof = np.nanmedian(np.where(np.isfinite(block), block, np.nan), axis=1) \
            if block.size else np.array([])
        axes[0].plot(hm.fwd_centers, prof, lw=1.6, color=colour, label=name)

        for offset, style in ((-2.0, "--"), (0.0, "-"), (2.0, ":")):
            j = int(np.argmin(np.abs(hm.lat_centers - offset)))
            axes[1].plot(hm.fwd_centers, hm.z[:, j], lw=1.1, color=colour,
                         ls=style, alpha=0.85,
                         label=f"{name} @ {hm.lat_centers[j]:+.0f} m")
    axes[0].set(title="Centreline profile (|lat| < 1 m)",
                xlabel="downrange (m)", ylabel="height (m)")
    axes[1].set(title="Face cross-sections", xlabel="downrange (m)",
                ylabel="height (m)")
    for ax in axes:
        ax.axhline(0, color="k", lw=0.7)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.markdown("#### Metric deltas")
    st.dataframe(_delta_table(ma, mb, a, b), hide_index=True,
                 width="stretch")


def _delta_table(ma: dict, mb: dict, a: str, b: str) -> pd.DataFrame:
    keys = ["has_wave", "confidence", "crest_height", "crest_height_median",
            "face_steepness", "wavelength", "usable_width", "crest_curvature",
            "pocket_length", "foam_fraction_on_face", "cleanliness_std",
            "n_detected", "face_fill_fraction"]
    rows = []
    for k in keys:
        va, vb = ma.get(k), mb.get(k)
        delta = ""
        if isinstance(va, (int, float)) and isinstance(vb, (int, float)) \
                and not isinstance(va, bool) and not isinstance(vb, bool):
            if np.isfinite(va) and np.isfinite(vb):
                delta = f"{vb - va:+.4g}"
        rows.append({"metric": k, a: _show(va), b: _show(vb),
                     "B - A": str(delta)})
    return pd.DataFrame(rows)


def _show(v):
    if v is None:
        return "—"
    if isinstance(v, float) and not np.isfinite(v):
        return "—"
    if isinstance(v, float):
        return f"{v:.4g}"
    return str(v)


# ----------------------------------------------------------------------

def main() -> None:
    st.set_page_config(page_title="wakepipe", page_icon="🌊", layout="wide")
    st.title("🌊 wakepipe")
    st.caption("Stereo-vision wake measurement — convert, datum, heightmap, "
               "metrics, report.")

    with st.sidebar:
        st.markdown("### Paths")
        st.code(f"runs:    {PROCESSED}\nconfigs: {CONFIGS}\nreports: {REPORTS}")
        runs = discover_runs(PROCESSED)
        st.metric("Runs", len(runs))
        waves = sum(1 for r in runs if r.headline.get("has_wave"))
        st.metric("With a wave", waves)
        if st.button("↻ Refresh"):
            st.rerun()
        st.caption("Long stages run in a separate process; closing this page "
                   "does not stop them.")

    new_run, runs_tab, compare = st.tabs(["New Run", "Runs", "Compare"])
    with new_run:
        tab_new_run()
    with runs_tab:
        tab_runs()
    with compare:
        tab_compare()


if __name__ == "__main__":
    main()
