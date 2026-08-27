"""Streamlit GUI for wakepipe.

A thin orchestration layer: every computation lives in the package, the app only
collects parameters, launches `wakepipe.runner` as a separate process, and
displays what the run wrote to disk. Presentation (theme, pills, cards, styled
tables) lives in `gui_theme`; nothing in this file computes pipeline results.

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
from wakepipe import gui_filepick as fp  # noqa: E402
from wakepipe import gui_theme as ui  # noqa: E402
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


# ----------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------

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
            m = json.load(fh)
    except (OSError, json.JSONDecodeError):
        return {}
    # Runs written before the rename carry the old key.
    if "measurement_confidence" not in m and "confidence" in m:
        m["measurement_confidence"] = m["confidence"]
    return m


def _is_dev_run(r) -> bool:
    """Synthetic (dev) runs: unit-test scaffolding, not references."""
    src = str(getattr(r, "source", "") or "")
    return "synth" in r.name.lower() or "synth" in Path(src).name.lower()


def _visible_runs(runs):
    """Hide dev/synthetic runs unless the sidebar toggle shows them."""
    if st.session_state.get("show_dev_runs"):
        return list(runs)
    return [r for r in runs if not _is_dev_run(r)]


def _num(v) -> float:
    """Numeric cell value, or NaN so the grid shows a blank instead of 'None'."""
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return float(v)
    return float("nan")


def _fmt(v, digits: int = 3, scale: float = 1.0) -> str:
    """Monospace-table/card formatting; '—' for absent values."""
    if isinstance(v, (int, float)) and not isinstance(v, bool) \
            and np.isfinite(v):
        return f"{v * scale:.{digits}f}"
    return "—"


def _wave_pill_or_dash(m: dict) -> str:
    """Wave verdict pill for the runs table; a quiet dash when no metrics."""
    return ui.wave_pill(m) if m else "—"


# ----------------------------------------------------------------------
# Tab 1 -- New Run
# ----------------------------------------------------------------------

_SRC_KEY = "src_input"


def _browse_source() -> None:
    """Browse button on_click. Callbacks run before the rerun instantiates
    widgets, which is the only moment the text input's state may be written."""
    initial = st.session_state.get("wp_last_dir") or fp.load_last_dir()
    if initial is None:
        info = fp.validate_source(st.session_state.get(_SRC_KEY, ""))
        if info and info.exists:
            initial = info.path.parent
    path, err = fp.choose_file(initial_dir=initial)
    if path:
        st.session_state[_SRC_KEY] = path
        st.session_state["wp_last_dir"] = Path(path).parent
        fp.save_last_dir(Path(path).parent)
    if err:
        st.session_state["_browse_err"] = err


def _source_input() -> fp.SourceInfo | None:
    """Path text input plus a native-dialog Browse button. The dialog only
    ever returns a path -- the file itself never crosses the websocket."""
    # Seed once from the previously launched run; after instantiation the
    # keyed widget owns its own state.
    st.session_state.setdefault(_SRC_KEY, st.session_state.get("last_source", ""))
    with st.container(horizontal=True, vertical_alignment="bottom"):
        source = st.text_input(
            "Source point cloud (.xyz)",
            key=_SRC_KEY,
            placeholder="data/raw/capture.xyz",
            help="Path on this machine. These files are tens of GB, so there "
                 "is no upload widget -- the pipeline streams the file in "
                 "place.",
            width="stretch",
        )
        st.button(
            "Browse…", key="browse_src", on_click=_browse_source,
            help="Native chooser on the machine running the GUI, filtered to "
                 ".xyz. For other extensions, type or paste the path.",
        )
    err = st.session_state.pop("_browse_err", None)
    if err:
        # Cancel is silent; only a dialog that could not run (headless
        # server, remote session, timeout) surfaces this hint.
        st.caption(f"Browse unavailable — {err}. Enter the path manually.")

    info = fp.validate_source(source)
    if info:
        shown = fp.middle_truncate(str(info.path))
        if info.ok:
            st.markdown(
                f'{ui.pill("found", "ok")} <span class="wp-mono wp-dim">'
                f'{fp.human_size(info.size or 0)} · {shown}</span>',
                unsafe_allow_html=True)
        elif info.is_file:
            ui.alert(st, f"Not readable: {shown}", "bad")
        elif info.exists:
            ui.alert(st, f"Not a file: {shown}", "bad")
        else:
            ui.alert(st, f"Not found: {shown}", "bad")
        if info.warn_ext:
            st.warning(f"Extension is not `{fp.SOURCE_EXT}` — the pipeline "
                       "expects a ZED point-cloud export. Proceed only if "
                       "this really is one.")
    return info


def tab_new_run() -> None:
    ui.section(st, "Source")
    info = _source_input()
    source = str(info.path) if info else ""
    src_path = info.path if info else None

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
        ui.alert(st, f"Could not load config: {exc}", "bad")
        return
    overrides = json.loads(json.dumps(cfg.data))  # deep copy

    ui.section(st, "Parameters — saved with the run")
    left, right = st.columns(2)
    with left:
        st.caption("Capture & processing")
        fps_known = st.checkbox(
            "Frame rate known", value=cfg.fps is not None,
            help="The ZED .xyz export carries no timestamps. Without fps, "
                 "averaging windows must be expressed in frames.")
        fps = st.number_input("Frame rate (fps)", 1.0, 240.0,
                              float(cfg.fps or 30.0), 1.0,
                              disabled=not fps_known)
        _deep_set(overrides, ("capture", "fps"), fps if fps_known else None)

        window = st.number_input(
            "Temporal window (frames)", 1, 100_000,
            int(cfg.section("temporal", "window_frames") or 150), 10)
        _deep_set(overrides, ("temporal", "window_frames"), int(window))
        _deep_set(overrides, ("temporal", "window_seconds"), None)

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
    with right:
        st.caption("Datum ROI — the plane is fit to undisturbed water only")
        lat_ex = st.number_input("Lateral exclude (m)", 0.0, 30.0,
                                 float(roi["lateral_exclude"]), 0.5,
                                 help="Mask out |lateral| below this: the wake.")
        lat_max = st.number_input("Lateral max (m)", 0.5, 40.0,
                                  float(roi["lateral_max"]), 0.5)
        fwd_min = st.number_input("Forward min (m)", 0.0, 40.0,
                                  float(roi["forward_min"]), 0.5)
        fwd_max = st.number_input("Forward max (m)", 0.5, 60.0,
                                  float(roi["forward_max"]), 0.5)
    for key, val in (("lateral_exclude", lat_ex), ("lateral_max", lat_max),
                     ("forward_min", fwd_min), ("forward_max", fwd_max)):
        _deep_set(overrides, ("datum", "roi", key), float(val))

    if lat_ex >= lat_max:
        st.warning("Lateral exclude must be below lateral max, or the datum ROI "
                   "is empty and the fit falls back to the whole cloud.")
    if fwd_min >= fwd_max:
        st.warning("Forward min must be below forward max.")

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

    if st.button("Run pipeline", type="primary", disabled=disabled):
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
    try:
        state = load_or_infer(run_dir)
    except Exception as exc:  # noqa: BLE001
        ui.alert(st, f"Could not read run state: {exc}", "bad")
        return

    st.markdown(
        f'<h3 style="margin-bottom:0">Run <span class="wp-mono">{run_name}'
        f'</span> &nbsp;{ui.pill(state.status)}</h3>', unsafe_allow_html=True)

    ui.stage_tracker(st, state.stages)

    if state.status == FAILED:
        ui.alert(st, f"Run failed — {state.error}. Later stages did not "
                     "execute.", "bad")
    elif state.status == COMPLETE:
        total = sum(s.elapsed_s or 0 for s in state.stages)
        ui.alert(st, f"Run complete in {total:.1f}s total.", "ok")
        m = _metrics(run_dir)
        if m:
            st.markdown(f"**Result:** {ui.wave_pill(m)}",
                        unsafe_allow_html=True)

    with st.expander("Log", expanded=False):
        st.code(tail(run_dir / LOG_FILE) or "(waiting for output…)",
                language=None)

    if state.status in (COMPLETE, FAILED):
        if st.button("Clear", key=f"clear_{run_name}"):
            st.session_state.pop("active_run", None)
            st.rerun()


# ----------------------------------------------------------------------
# Tab 2 -- Runs
# ----------------------------------------------------------------------

def tab_runs() -> None:
    runs = _visible_runs(discover_runs(PROCESSED))
    if not runs:
        st.info(f"No runs found under `{PROCESSED}`. Create one in **New Run**.")
        return

    # Styled HTML table, not st.dataframe: the canvas grid renders absent
    # numerics as a literal "None" and cannot show status pills.
    ui.table(
        st,
        ["run", "status", "wave", "crest height (m)", "steepness",
         "pocket (m)", "cleanliness (mm)", "updated"],
        [[r.name, ui.pill(r.status), _wave_pill_or_dash(r.headline),
          _fmt(r.headline.get("crest_height")),
          _fmt(r.headline.get("face_steepness")),
          _fmt(r.headline.get("pocket_length"), 2),
          _fmt(r.headline.get("cleanliness_std"), 1, 1000.0),
          r.updated_at]
         for r in runs],
        num_cols={3, 4, 5, 6},
    )

    name = st.selectbox("Select a run", [r.name for r in runs])
    _render_run_detail(PROCESSED / name, name)


def _render_run_detail(run_dir: Path, name: str) -> None:
    st.divider()
    state = load_or_infer(run_dir)
    m = _metrics(run_dir)

    st.markdown(
        f'<h3><span class="wp-mono">{name}</span> &nbsp;{ui.pill(state.status)}'
        f' {ui.wave_pill(m) if m else ""}</h3>', unsafe_allow_html=True)

    if m and not m.get("has_wave"):
        st.warning("**No wave detected** — geometric metrics are absent by "
                   "design, not zero.")
    if m.get("flags"):
        st.markdown(" ".join(ui.pill(f, "warn") for f in m["flags"]),
                    unsafe_allow_html=True)

    # Headline metric cards.
    if m:
        ui.cards(st, [
            ui.card("Crest height", _fmt(m.get("crest_height")), "m",
                    sub=ui.pill(m.get("measurement_confidence", "—"))),
            ui.card("Face steepness", _fmt(m.get("face_steepness"))),
            ui.card("Wavelength", _fmt(m.get("wavelength"), 2), "m"),
            ui.card("Usable width", _fmt(m.get("usable_width"), 2), "m"),
            ui.card("Pocket length", _fmt(m.get("pocket_length"), 2), "m"),
            ui.card("Cleanliness", _fmt(m.get("cleanliness_std"), 1, 1000.0),
                    "mm"),
        ])

    report = _report_path(name)
    if report.exists():
        st.image(str(report), caption=str(report), width="stretch")
    else:
        st.info("No report figure yet — run the report stage.")

    c1, c2 = st.columns(2)
    with c1:
        ui.section(st, "Metrics")
        if m:
            show = {k: v for k, v in m.items()
                    if k not in ("flags", "run")
                    and not isinstance(v, (list, dict))}
            ui.table(st, ["metric", "value"],
                     [[k, _show(v)] for k, v in show.items()], num_cols={1})
            if m.get("measurement_confidence"):
                st.caption(
                    f"measurement confidence: {m['measurement_confidence']} — "
                    f"{m.get('measurement_confidence_reason', '')} (how much "
                    "to trust the numbers, not how good the wave is)")
        else:
            st.caption("metrics.json not present.")
    with c2:
        ui.section(st, "Stages")
        ui.table(
            st, ["stage", "status", "elapsed (s)", "error"],
            [[s.name, ui.pill(s.status),
              f"{s.elapsed_s:.2f}" if s.elapsed_s is not None else "—",
              s.error or "—"] for s in state.stages],
            num_cols={2},
        )
        if state.inferred:
            st.caption("State inferred from files on disk (run predates the GUI).")

    dat = run_dir / "datum.parquet"
    if dat.exists():
        with st.expander("Datum diagnostics"):
            d = pd.read_parquet(dat)
            ui.cards(st, [
                ui.card("Residual RMS", f"{d.residual_rms.median() * 1000:.1f}",
                        "mm"),
                ui.card("Inlier fraction", f"{d.inlier_fraction.median():.2f}"),
                ui.card("Camera height", f"{d.camera_height.median():.3f}", "m"),
                ui.card("Frames flagged", f"{int((~d.ok).sum())}/{len(d)}"),
            ])
            st.line_chart(d.set_index("frame_id")[["residual_rms",
                                                   "inlier_fraction"]])
            st.dataframe(d.head(200), hide_index=True, width="stretch")

    if m:
        with st.expander("Scorecard and per-side split",
                         expanded=bool(m.get("has_wave"))):
            from wakepipe.config import load_config as _lc
            from wakepipe.report import scorecard_rows as _sc_rows
            cfg_file_ = run_dir / "config.yaml"
            run_cfg = _lc(cfg_file_ if cfg_file_.exists() else None)
            side_col, score_col = st.columns([1, 1.3])
            with side_col:
                ui.section(st, "Per side — surf vs non-surf")
                ps = m.get("per_side") or {}
                surf = m.get("surf_side", "none")
                if ps.get("starboard", {}).get("n_sections") or \
                        ps.get("port", {}).get("n_sections"):
                    # Same rows as the report's per-side table.
                    rows_ps = [
                        ("peak crest (m)", "peak_crest_height"),
                        ("crest fwd @ peak (m)", "crest_forward_at_peak"),
                        ("median face height (m)", "median_face_height"),
                        ("median trough depth (m)", "median_trough_depth"),
                        ("median steepness", "median_face_steepness"),
                        ("max face slope", "max_face_slope"),
                    ]
                    ratios = ps.get("surf_over_nonsurf", {})
                    hdr = ["", "stbd" + (" *" if surf == "starboard" else ""),
                           "port" + (" *" if surf == "port" else ""), "s/p"]
                    body = []
                    for label, key in rows_ps:
                        r = ratios.get(key)
                        if surf == "port" and isinstance(r, float) \
                                and np.isfinite(r) and r != 0:
                            r = 1.0 / r
                        body.append([label,
                                     _show(ps.get("starboard", {}).get(key)),
                                     _show(ps.get("port", {}).get(key)),
                                     _show(r)])
                    bf = (m.get("curl") or {}).get("bimodal_fraction", {})
                    body.append(["curl: bimodal fraction",
                                 _show(bf.get("starboard")),
                                 _show(bf.get("port")), "—"])
                    ui.table(st, hdr, body, num_cols={1, 2, 3})
                    st.caption(f"* surf side: {surf}. Cleanliness and foam "
                               "need multi-frame / RGB.")
                else:
                    st.caption("no per-side data (no wave certified)")
            with score_col:
                ui.section(st, "Scorecard — surf-side values vs target bands")
                rows_sc = _sc_rows(m, run_cfg)
                ui.table(st, ["metric", "value", "target band", "status"],
                         [[r["label"],
                           _show(r["value"]) if r["value"] is not None else "—",
                           f"{r['lo']:g} – {r['hi']:g}", r["status"]]
                          for r in rows_sc], num_cols={1})
                st.caption("anchor: 2026-08-26 reference wave; no overall "
                           "grade yet — comes from the rider-rating matrix")

    sections = run_dir / "metrics.csv"
    if sections.exists():
        with st.expander("Per-section metrics"):
            # All-string cells: the grid renders NaN as a literal "None".
            df = pd.read_csv(sections)
            st.dataframe(df.map(_show), hide_index=True, width="stretch")

    cfg_file = run_dir / "config.yaml"
    with st.expander("Config that produced this run"):
        if cfg_file.exists():
            st.code(cfg_file.read_text(), language="yaml")
        else:
            st.caption("No config snapshot (run predates the GUI).")

    log = run_dir / LOG_FILE
    if log.exists():
        with st.expander("Run log"):
            st.code(tail(log, 600), language=None)

    _delete_run_controls(run_dir, name, state)


def _delete_run_controls(run_dir: Path, name: str, state) -> None:
    """Two-step deletion: the run name must be typed back before the button
    arms. Runs whose pipeline is executing are refused outright."""
    from wakepipe.runstate import RUNNING, RunActiveError, UnsafeRunPathError, \
        delete_run

    with st.expander("Delete this run"):
        if state.status == RUNNING:
            ui.alert(st, f"{name} is currently executing — it cannot be "
                         "deleted until it finishes or fails.", "bad")
            return
        st.caption(f"Removes `{run_dir}` permanently — the frame store, "
                   "datum, heightmap and metrics. The report figure under "
                   "`reports/` is not touched. Type the run name to arm the "
                   "button.")
        typed = st.text_input("Run name", key=f"del_confirm_{name}",
                              placeholder=name,
                              label_visibility="collapsed")
        if st.button("Delete run", key=f"del_btn_{name}", type="primary",
                     disabled=(typed != name)):
            try:
                delete_run(name, PROCESSED)
            except (RunActiveError, UnsafeRunPathError) as exc:
                ui.alert(st, f"Not deleted: {exc}", "bad")
                return
            # Widget keys (the confirm field, Inspect's run selectbox) are left
            # alone: they cannot be written after instantiation, and both
            # recompute cleanly on the rerun once the run is gone.
            st.cache_data.clear()   # cached frames/strips may reference it
            st.toast(f"Deleted run {name}")
            st.rerun()


# ----------------------------------------------------------------------
# Tab 3 -- Inspect
# ----------------------------------------------------------------------

def tab_inspect() -> None:
    runs = [r for r in _visible_runs(discover_runs(PROCESSED))
            if (PROCESSED / r.name / "datum.parquet").exists()]
    if not runs:
        st.info("No run with a datum fit yet — the Inspect view needs "
                "converted frames and their fitted water planes.")
        return
    name = st.selectbox("Run", [r.name for r in runs], key="insp_run")
    from wakepipe.gui_inspect import render_inspect
    render_inspect(PROCESSED / name, name)


# ----------------------------------------------------------------------
# Tab 4 -- Compare
# ----------------------------------------------------------------------

# (label, metrics key, decimals, unit, scale)
_DELTA_STRIP = [
    ("Crest height", "crest_height", 3, " m", 1.0),
    ("Steepness", "face_steepness", 3, "", 1.0),
    ("Wavelength", "wavelength", 2, " m", 1.0),
    ("Usable width", "usable_width", 2, " m", 1.0),
    ("Pocket", "pocket_length", 2, " m", 1.0),
    ("Cleanliness", "cleanliness_std", 1, " mm", 1000.0),
]


def tab_compare() -> None:
    runs = [r for r in _visible_runs(discover_runs(PROCESSED))
            if (PROCESSED / r.name / "heightmap.npz").exists()]
    if len(runs) < 2:
        st.info("Two runs with heightmaps are needed to compare. "
                f"Found {len(runs)}.")
        return

    # discover_runs is newest-first, so the defaults are the two most
    # recently updated (real) runs. The old index-based defaults re-applied
    # whenever any stage touched a run and reordered the list, silently
    # resetting Run B. Widget keys alone are not enough either: Streamlit
    # garbage-collects widget state when a rerun aborts before the widget is
    # instantiated (e.g. the sidebar Refresh calls st.rerun()), so the chosen
    # names are mirrored into plain session keys and re-seeded from there.
    names = [r.name for r in runs]
    for key, default in (("cmp_a", names[0]), ("cmp_b", names[1])):
        if st.session_state.get(key) not in names:
            keep = st.session_state.get(f"{key}_keep")
            st.session_state[key] = keep if keep in names else default
    c1, c2 = st.columns(2)
    a = c1.selectbox("Run A", names, key="cmp_a")
    b = c2.selectbox("Run B", names, key="cmp_b")
    st.session_state["cmp_a_keep"], st.session_state["cmp_b_keep"] = a, b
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
        ui.alert(st, f"Could not load heightmaps: {exc}", "bad")
        return

    # Metric delta strip, coloured by direction.
    strip = []
    for label, key, digits, unit, scale in _DELTA_STRIP:
        va, vb = ma.get(key), mb.get(key)
        delta = None
        if all(isinstance(v, (int, float)) and not isinstance(v, bool)
               and np.isfinite(v) for v in (va, vb)):
            delta = (vb - va) * scale
        strip.append(ui.delta_card(
            label, _fmt(va, digits, scale), _fmt(vb, digits, scale),
            delta, unit))
    ui.cards(st, strip)

    both = np.concatenate([sa.mean.z[np.isfinite(sa.mean.z)].ravel(),
                           sb.mean.z[np.isfinite(sb.mean.z)].ravel()])
    lim = float(max(np.percentile(np.abs(both), 99), 1e-3)) if both.size else 1.0

    ui.section(st, "Heightmaps — shared colour scale")
    with plt.rc_context(ui.DARK_RC):
        fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
        for ax, stack, name in ((axes[0], sa, a), (axes[1], sb, b)):
            ax.set_facecolor(ui.DARK_DROPOUT)
            im = ax.imshow(stack.mean.z, origin="lower",
                           extent=stack.mean.extent, aspect="equal",
                           cmap="RdBu_r", vmin=-lim, vmax=lim,
                           interpolation="nearest")
            ax.set(title=name, xlabel="lateral (m)", ylabel="downrange (m)")
            fig.colorbar(im, ax=ax, shrink=0.85, label="height (m)")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    ui.section(st, "Centreline and face cross-sections")
    with plt.rc_context(ui.DARK_RC):
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))
        for stack, name, colour in ((sa, a, ui.ACCENT_A), (sb, b, ui.ACCENT_B)):
            hm = stack.mean
            centre = np.abs(hm.lat_centers) <= 1.0
            block = hm.z[:, centre]
            prof = np.nanmedian(np.where(np.isfinite(block), block, np.nan),
                                axis=1) if block.size else np.array([])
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
            ax.axhline(0, color="#8b93a1", lw=0.7)
            ax.grid(alpha=0.35)
            ax.legend(fontsize=7)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    ui.section(st, "All metric deltas")
    ui.table(st, ["metric", a, b, "B − A"],
             _delta_rows(ma, mb), num_cols={1, 2, 3})


def _delta_rows(ma: dict, mb: dict) -> list[list[str]]:
    keys = ["has_wave", "measurement_confidence", "crest_height",
            "crest_height_median", "face_height_median", "trough_depth_median",
            "face_steepness", "wavelength", "usable_width", "crest_curvature",
            "pocket_length", "foam_fraction_on_face", "cleanliness_std",
            "n_detected", "face_fill_fraction"]
    rows = []
    for k in keys:
        va, vb = ma.get(k), mb.get(k)
        delta = "—"
        if isinstance(va, (int, float)) and isinstance(vb, (int, float)) \
                and not isinstance(va, bool) and not isinstance(vb, bool):
            if np.isfinite(va) and np.isfinite(vb):
                d = vb - va
                if d > 0:
                    delta = f'<span class="d-up">{d:+.4g}</span>'
                elif d < 0:
                    delta = f'<span class="d-down">{d:+.4g}</span>'
                else:
                    delta = f"{d:+.4g}"
        rows.append([k, _show(va), _show(vb), delta])
    return rows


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
    ui.inject(st)

    with st.sidebar:
        ui.section(st, "Paths")
        st.code(f"runs:    {PROCESSED}\nconfigs: {CONFIGS}\nreports: {REPORTS}",
                language=None)
        runs = _visible_runs(discover_runs(PROCESSED))
        ui.sidebar_stat(st, "Runs", len(runs))
        waves = sum(1 for r in runs if r.headline.get("has_wave"))
        ui.sidebar_stat(st, "With a wave", waves)
        st.toggle("Show dev (synthetic) runs", key="show_dev_runs",
                  help="Synthetic runs are unit-test scaffolding, not "
                       "references; the real captures are the controls.")
        if st.button("Refresh"):
            st.rerun()
        st.caption("Long stages run in a separate process; closing this page "
                   "does not stop them.")

    new_run, runs_tab, inspect_tab, compare = st.tabs(
        ["New Run", "Runs", "Inspect", "Compare"])
    with new_run:
        tab_new_run()
    with runs_tab:
        tab_runs()
    with inspect_tab:
        tab_inspect()
    with compare:
        tab_compare()


if __name__ == "__main__":
    main()
