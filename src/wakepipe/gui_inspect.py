"""Inspect tab: 3D frame viewer, frame player, diagnostics strip, window pick.

Presentation and orchestration only. Data comes from the run's stored
artefacts (voxel store, datum.parquet, heightmap.npz); the only computation
here is projecting a stored frame into its stored datum — the same transform
every stage applies. Full-resolution frames are never loaded.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from wakepipe import gui_theme as ui
from wakepipe.config import load_config
from wakepipe.pipeline import _rebuild_fit, load_heightmap
from wakepipe.raster import rasterize
from wakepipe.runner import start_background, write_config_snapshot
from wakepipe.runstate import COMPLETE, FAILED, load_or_infer
from wakepipe.store import load_frame

POINT_CAP = 150_000
PLAY_INTERVAL = 0.45          # s between player ticks (~2 fps)

_SCENE_DARK = dict(
    bgcolor="#12151b",
    xaxis=dict(title="lateral (m)", color="#8b93a1", gridcolor="#262b35",
               zerolinecolor="#3a4150", backgroundcolor="#12151b"),
    yaxis=dict(title="downrange (m)", color="#8b93a1", gridcolor="#262b35",
               zerolinecolor="#3a4150", backgroundcolor="#12151b"),
    zaxis=dict(title="height (m)", color="#8b93a1", gridcolor="#262b35",
               zerolinecolor="#3a4150", backgroundcolor="#12151b"),
)


def _dark_layout(fig: go.Figure, *, height: int, scene: bool = False) -> None:
    fig.update_layout(
        height=height,
        margin=dict(l=10, r=10, t=28, b=10),
        paper_bgcolor="#161920",
        plot_bgcolor="#12151b",
        font=dict(family="Inter, sans-serif", color="#c3c9d4", size=11),
        # A constant uirevision keeps the user's camera/zoom across data
        # updates, so scrubbing frames does not reset the view.
        uirevision="wakepipe-inspect",
        showlegend=False,
    )
    if scene:
        fig.update_layout(scene={**_SCENE_DARK, "uirevision": "wakepipe-inspect"})


def _mtime(path: Path) -> float:
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0


def _persist_camera_js() -> None:
    """Keep the 3D camera across frame scrubs.

    Workaround for streamlit#8882: since Streamlit 1.35 `st.plotly_chart`
    remounts the chart's DOM node on every (fragment) rerun, so Plotly's
    `uirevision` never sees the previous state and the camera snaps back to
    the default on every frame step. This same-origin helper iframe watches
    the parent page: it saves the camera on every user rotation and re-applies
    it whenever a fresh 3D chart mounts. Delete once the upstream fix ships.
    """
    import streamlit.components.v1 as components

    components.html(
        """
        <script>
        (function() {
          const P = window.parent;
          const KEY = 'wakepipe-inspect-camera';
          function tick() {
            try {
              const gds = P.document.querySelectorAll('.js-plotly-plot');
              for (const gd of gds) {
                if (!gd._fullLayout || !gd._fullLayout.scene) continue;
                if (gd.__wpCam) continue;
                gd.__wpCam = true;
                const saved = P.sessionStorage.getItem(KEY);
                if (saved)
                  P.Plotly.relayout(gd, {'scene.camera': JSON.parse(saved)});
                gd.on('plotly_relayout', (e) => {
                  if (e && e['scene.camera'])
                    P.sessionStorage.setItem(KEY,
                                             JSON.stringify(e['scene.camera']));
                });
              }
            } catch (err) { /* parent not ready yet */ }
          }
          tick();
          setInterval(tick, 400);
        })();
        </script>
        """,
        height=0,
    )


@st.cache_data(max_entries=8)
def _datum_table(run_dir: str, _m: float) -> pd.DataFrame:
    return pd.read_parquet(Path(run_dir) / "datum.parquet")


@st.cache_data(max_entries=8)
def _voxel_paths(run_dir: str, _m: float) -> dict[int, str]:
    """frame_id -> voxel .npz path, ok frames only."""
    df = pd.read_parquet(Path(run_dir) / "manifest.parquet")
    out = {}
    for r in df[df["ok"]].itertuples():
        if getattr(r, "voxel_path", None):
            out[int(r.frame_id)] = str(Path(run_dir) / r.voxel_path)
    return out


@st.cache_data(max_entries=32)
def _project_frame(run_dir: str, frame_id: int, _m: float) -> np.ndarray:
    """One full voxel frame projected into its stored datum: (N, 3) float32
    columns (lateral, forward, height). Never touches the full-res store."""
    paths = _voxel_paths(run_dir, _mtime(Path(run_dir) / "manifest.parquet"))
    frame = load_frame(paths[frame_id])
    datum = _datum_table(run_dir, _mtime(Path(run_dir) / "datum.parquet"))
    row = datum[datum.frame_id == frame_id].iloc[0]
    fit = _rebuild_fit(row)
    return fit.frame.project(frame.xyz.astype(np.float64)).astype(np.float32)


@st.cache_data(max_entries=48)
def _frame_arrays(run_dir: str, frame_id: int, _m: float) -> dict:
    """Display view of one frame: capped point count, inlier mask, totals."""
    proj = _project_frame(run_dir, frame_id, _m)
    total = len(proj)
    if total > POINT_CAP:
        keep = np.random.default_rng(0).choice(total, POINT_CAP, replace=False)
        proj = proj[keep]

    cfg = _run_config(run_dir)
    thresh = float(cfg.section("datum", "ransac")["threshold"])
    return {
        "lat": proj[:, 0], "fwd": proj[:, 1], "h": proj[:, 2],
        "inlier": np.abs(proj[:, 2]) < thresh,
        "total": total, "shown": len(proj),
    }


@st.cache_data(max_entries=48)
def _frame_surface(run_dir: str, frame_id: int, _m: float) -> dict:
    """One frame rasterised on the run's grid (NaN where no returns).

    Uses the FULL voxel frame, not the display-capped points: a hole in this
    surface must mean the stereo match dropped out, never that the viewer
    decimated for speed.
    """
    proj = _project_frame(run_dir, frame_id, _m)
    hm = rasterize(proj.astype(np.float64), _run_config(run_dir))
    return {"z": hm.z, "lat": hm.lat_centers, "fwd": hm.fwd_centers}


def _run_config(run_dir: str):
    p = Path(run_dir) / "config.yaml"
    return load_config(p if p.exists() else None)


@st.cache_data(max_entries=8)
def _height_limit(run_dir: str, _m: float) -> float:
    """Symmetric colour limit shared by every frame of a run."""
    hm_path = Path(run_dir) / "heightmap.npz"
    if hm_path.exists():
        z = load_heightmap(run_dir).mean.z
        finite = z[np.isfinite(z)]
        if finite.size:
            return float(max(np.percentile(np.abs(finite), 99), 0.05))
    return 0.3


def _consumed_ids(run_dir: Path) -> np.ndarray | None:
    if not (run_dir / "heightmap.npz").exists():
        return None
    return load_heightmap(run_dir).frame_ids


# ----------------------------------------------------------------------
# figure builders
# ----------------------------------------------------------------------

def _water_plane(lat_range, fwd_range) -> go.Surface:
    la = np.array(lat_range, dtype=float)
    fw = np.array(fwd_range, dtype=float)
    return go.Surface(
        x=la, y=fw, z=np.zeros((2, 2)),
        showscale=False, opacity=0.22,
        colorscale=[[0, "#4da3ff"], [1, "#4da3ff"]],
        hoverinfo="skip", name="datum",
    )


def _cloud_figure(a: dict, lim: float, *, show_plane: bool,
                  show_inliers: bool) -> go.Figure:
    fig = go.Figure()
    marker = dict(size=1.5, color=a["h"], colorscale="RdBu_r",
                  cmin=-lim, cmax=lim,
                  colorbar=dict(title="h (m)", thickness=12, len=0.6,
                                tickfont=dict(color="#8b93a1")))
    if show_inliers:
        out = ~a["inlier"]
        fig.add_trace(go.Scatter3d(
            x=a["lat"][out], y=a["fwd"][out], z=a["h"][out],
            mode="markers", marker=marker, name="points"))
        fig.add_trace(go.Scatter3d(
            x=a["lat"][a["inlier"]], y=a["fwd"][a["inlier"]],
            z=a["h"][a["inlier"]], mode="markers",
            marker=dict(size=1.5, color="#3fb97f"), name="datum inliers"))
    else:
        fig.add_trace(go.Scatter3d(
            x=a["lat"], y=a["fwd"], z=a["h"], mode="markers", marker=marker))

    if show_plane and len(a["lat"]):
        fig.add_trace(_water_plane(
            (float(a["lat"].min()), float(a["lat"].max())),
            (float(a["fwd"].min()), float(a["fwd"].max()))))

    _dark_layout(fig, height=520, scene=True)
    fig.update_layout(scene_aspectmode="manual",
                      scene_aspectratio=dict(x=1.0, y=1.4, z=0.28))
    return fig


def _surface_figure(s: dict, lim: float, *, show_plane: bool) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Surface(
        x=s["lat"], y=s["fwd"], z=s["z"],
        colorscale="RdBu_r", cmin=-lim, cmax=lim,
        colorbar=dict(title="h (m)", thickness=12, len=0.6,
                      tickfont=dict(color="#8b93a1")),
        connectgaps=False,   # dropout cells stay holes, never interpolated
    ))
    if show_plane:
        fig.add_trace(_water_plane((float(s["lat"][0]), float(s["lat"][-1])),
                                   (float(s["fwd"][0]), float(s["fwd"][-1]))))
    _dark_layout(fig, height=520, scene=True)
    fig.update_layout(scene_aspectmode="manual",
                      scene_aspectratio=dict(x=1.0, y=1.4, z=0.28))
    return fig


@st.cache_data(max_entries=8)
def _strip_base(run_dir: str, _datum_m: float, _hm_m: float):
    """Diagnostics strip minus the current-frame marker (added per render)."""
    d = _datum_table(run_dir, _datum_m).sort_values("frame_id")
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True,
                        vertical_spacing=0.08,
                        row_titles=["residual (mm)", "inliers", "cam h (m)"])
    x = d.frame_id
    series = [(d.residual_rms * 1000, 1), (d.inlier_fraction, 2),
              (d.camera_height, 3)]
    for vals, row in series:
        fig.add_trace(go.Scatter(
            x=x, y=vals, mode="lines+markers",
            line=dict(color="#4da3ff", width=1.2), marker=dict(size=4),
            hovertemplate="frame %{x}: %{y:.3f}<extra></extra>"), row=row, col=1)
    bad = d[~d.ok]
    if len(bad):
        for vals, row in [(bad.residual_rms * 1000, 1), (bad.inlier_fraction, 2),
                          (bad.camera_height, 3)]:
            fig.add_trace(go.Scatter(
                x=bad.frame_id, y=vals, mode="markers",
                marker=dict(size=7, color="#e5534b", symbol="x"),
                hovertemplate="frame %{x}: FLAGGED<extra></extra>"),
                row=row, col=1)

    consumed = _consumed_ids(Path(run_dir))
    if consumed is not None and len(consumed):
        fig.add_vrect(x0=float(consumed.min()) - 0.5,
                      x1=float(consumed.max()) + 0.5,
                      fillcolor="#3fb97f", opacity=0.10, line_width=0)

    fig.update_layout(height=250, hovermode="x unified", clickmode="event+select")
    _dark_layout(fig, height=250)
    fig.update_xaxes(gridcolor="#262b35", color="#8b93a1")
    fig.update_yaxes(gridcolor="#262b35", color="#8b93a1")
    for ann in fig.layout.annotations:
        ann.font = dict(size=10, color="#8b93a1")
    return fig, [int(v) for v in bad.frame_id]


# ----------------------------------------------------------------------
# tab body
# ----------------------------------------------------------------------

def render_inspect(run_dir: Path, name: str) -> None:
    datum_path = run_dir / "datum.parquet"
    if not datum_path.exists():
        st.info("Run the datum stage first — the 3D view projects frames into "
                "their fitted water plane.")
        return
    paths = _voxel_paths(str(run_dir), _mtime(run_dir / "manifest.parquet"))
    if not paths:
        st.info("This run has no voxel store (convert ran with voxel_size "
                "off). The Inspect view only reads the voxel store — "
                "re-convert with a voxel size to use it.")
        return

    datum = _datum_table(str(run_dir), _mtime(datum_path))
    ids = sorted(set(paths) & set(int(i) for i in datum.frame_id))
    if not ids:
        st.info("No frame has both a voxel store entry and a datum fit.")
        return

    playing = bool(st.session_state.get("insp_playing", False))

    @st.fragment(run_every=PLAY_INTERVAL if playing else None)
    def _body(armed: bool = playing) -> None:
        # Re-arm the timer when play state changed inside the fragment.
        now_playing = bool(st.session_state.get("insp_playing", False))
        if now_playing != armed:
            st.rerun(scope="app")
        # A strip click stores its target here; apply it before the slider
        # exists (a widget's key cannot be written after instantiation).
        jump = st.session_state.pop("insp_jump", None)
        if jump is not None and jump in ids:
            st.session_state["insp_fid"] = jump
        elif now_playing:
            cur = st.session_state.get("insp_fid", ids[0])
            nxt = ids[(ids.index(cur) + 1) % len(ids)] if cur in ids else ids[0]
            st.session_state["insp_fid"] = nxt
        st.session_state.setdefault("insp_fid", ids[0])

        # ---- player controls ----------------------------------------
        c_prev, c_play, c_next, c_slider = st.columns([1, 1, 1, 12])

        def _step(delta: int) -> None:
            cur = st.session_state.get("insp_fid", ids[0])
            i = ids.index(cur) if cur in ids else 0
            st.session_state["insp_fid"] = ids[(i + delta) % len(ids)]
            st.session_state["insp_playing"] = False

        def _toggle_play() -> None:
            st.session_state["insp_playing"] = \
                not st.session_state.get("insp_playing", False)

        c_prev.button(":material/skip_previous:", key="insp_prev",
                      on_click=_step, args=(-1,), help="Previous frame")
        c_play.button(":material/pause:" if now_playing
                      else ":material/play_arrow:", key="insp_play",
                      on_click=_toggle_play,
                      help="Play / pause (~2 fps)")
        c_next.button(":material/skip_next:", key="insp_next",
                      on_click=_step, args=(1,), help="Next frame")
        fid = c_slider.select_slider(
            "Frame", options=ids, key="insp_fid",
            label_visibility="collapsed")

        mode_c, opt_c = st.columns([2, 3])
        mode = mode_c.segmented_control(
            "View", ["Point cloud", "Surface"], key="insp_mode",
            default="Point cloud", label_visibility="collapsed")
        with opt_c:
            with st.container(horizontal=True):
                show_plane = st.toggle("Water plane", value=True,
                                       key="insp_plane")
                show_inliers = st.toggle("Datum inliers", value=False,
                                         key="insp_inl",
                                         help="Colour the points the RANSAC "
                                              "fit locked onto")
                surf_mean = st.toggle("Mean map", value=False, key="insp_mean",
                                      help="Surface mode: show the temporally "
                                           "averaged heightmap instead of "
                                           "this frame",
                                      disabled=(mode != "Surface"))

        # ---- 3D view -------------------------------------------------
        m = _mtime(datum_path)
        lim = _height_limit(str(run_dir), _mtime(run_dir / "heightmap.npz"))
        if mode == "Surface":
            if surf_mean and (run_dir / "heightmap.npz").exists():
                stack = load_heightmap(run_dir)
                s = {"z": stack.mean.z, "lat": stack.mean.lat_centers,
                     "fwd": stack.mean.fwd_centers}
                caption = (f"mean heightmap — "
                           f"{len(stack.frame_ids) if stack.frame_ids is not None else stack.window} frames")
            else:
                s = _frame_surface(str(run_dir), int(fid), m)
                caption = f"frame {fid} heightmap (dropouts are holes)"
            fig = _surface_figure(s, lim, show_plane=show_plane)
        else:
            a = _frame_arrays(str(run_dir), int(fid), m)
            caption = (f"frame {fid} — {a['shown']:,} of {a['total']:,} voxel "
                       f"points shown")
            fig = _cloud_figure(a, lim, show_plane=show_plane,
                                show_inliers=show_inliers)
        st.plotly_chart(fig, key=f"insp3d_{mode}", width="stretch",
                        config={"displaylogo": False})
        _persist_camera_js()
        st.caption(caption)

        # ---- diagnostics strip --------------------------------------
        base, _flagged = _strip_base(str(run_dir), m,
                                     _mtime(run_dir / "heightmap.npz"))
        strip = go.Figure(base)
        strip.add_vline(x=int(fid), line_color="#e8ebf0", line_width=1.4,
                        line_dash="dot")
        event = st.plotly_chart(
            strip, key="insp_strip", width="stretch",
            on_select="rerun", selection_mode="points",
            config={"displaylogo": False})
        st.caption("Blue: per-frame datum diagnostics · red ✕: flagged frames "
                   "· green band: frames consumed by the current mean "
                   "heightmap · dotted line: current frame. Click a point to "
                   "jump there.")
        sel = getattr(event, "selection", None)
        if sel and sel.get("points"):
            picked = int(round(sel["points"][0]["x"]))
            if picked in ids and picked != fid:
                st.session_state["insp_jump"] = picked
                st.session_state["insp_playing"] = False
                st.rerun(scope="fragment")

    _body()

    _window_controls(run_dir, name, ids)
    _rerun_status(run_dir, name)


def _window_controls(run_dir: Path, name: str, ids: list[int]) -> None:
    ui.section(st, "Averaging window")
    consumed = _consumed_ids(run_dir)
    cur = ((int(consumed.min()), int(consumed.max()))
           if consumed is not None and len(consumed) else (ids[0], ids[-1]))

    c1, c2 = st.columns([4, 1], vertical_alignment="bottom")
    lo, hi = c1.select_slider(
        "Frames the mean heightmap may consume (inclusive)",
        options=ids, value=(max(cur[0], ids[0]), min(cur[1], ids[-1])),
        key="insp_win")
    launch = c2.button("Re-run averaging", key="insp_rerun",
                       type="primary",
                       disabled=bool(st.session_state.get("insp_rerun_run")))
    st.caption("Writes temporal.frame_start / frame_end into the run's config "
               "and re-runs heightmap → metrics → report on that window. The "
               "report records the window used.")

    if launch:
        from wakepipe.runner import load_run_config
        cfg = load_run_config(run_dir) or {}
        if not cfg:
            # Without a snapshot the re-run would silently execute on packaged
            # defaults -- different grid, bounds and window than the run was
            # built with. Refuse rather than produce a plausible wrong answer.
            ui.alert(st, "This run has no config snapshot (config.yaml), so a "
                         "re-run would silently use packaged defaults. Re-run "
                         "any CLI stage with its -c config to record one, then "
                         "retry.", "bad")
            return
        cfg.setdefault("temporal", {})
        cfg["temporal"]["frame_start"] = int(lo)
        cfg["temporal"]["frame_end"] = int(hi)
        write_config_snapshot(run_dir, cfg)
        start_background(run_dir, skip_convert=True,
                         stages=("heightmap", "metrics", "report"))
        st.session_state["insp_rerun_run"] = name
        st.rerun()


@st.fragment(run_every=2.0)
def _rerun_status(run_dir: Path, name: str) -> None:
    """Progress of a window re-run launched from this tab."""
    active = st.session_state.get("insp_rerun_run")
    if active != name:
        return
    state = load_or_infer(run_dir)
    stages = [s for s in state.stages
              if s.name in ("heightmap", "metrics", "report")]
    ui.stage_tracker(st, stages)
    if state.status == FAILED:
        ui.alert(st, f"Window re-run failed — {state.error}", "bad")
    if state.status in (COMPLETE, FAILED):
        if st.button("Dismiss", key="insp_dismiss"):
            st.session_state.pop("insp_rerun_run", None)
            for fn in (_strip_base, _height_limit):
                fn.clear()
            st.rerun()
