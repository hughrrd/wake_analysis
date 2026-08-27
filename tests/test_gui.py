"""Runner behaviour and a GUI smoke test.

The GUI is exercised through Streamlit's AppTest, which runs the script without
a browser. It checks that the app renders and that a failed run surfaces as an
error rather than silently looking complete.
"""

from pathlib import Path

import numpy as np
import pytest
import yaml

import wakepipe.gui_app

from wakepipe.runner import Logger, execute, tail, write_config_snapshot
from wakepipe.runstate import COMPLETE, FAILED, RunState

st_testing = pytest.importorskip("streamlit.testing.v1")
AppTest = st_testing.AppTest

# Tests chdir into tmp_path, so the app path must be absolute.
APP_ABS = Path(wakepipe.gui_app.__file__).resolve()


# ----------------------------------------------------------------------
# runner
# ----------------------------------------------------------------------

def test_logger_appends_and_tails(tmp_path):
    log = Logger(tmp_path / "run.log")
    for i in range(5):
        log(f"line {i}")
    out = tail(tmp_path / "run.log")
    assert "line 0" in out and "line 4" in out
    assert tail(tmp_path / "missing.log") == ""


def test_tail_limits_lines(tmp_path):
    log = Logger(tmp_path / "run.log")
    for i in range(50):
        log(f"line {i}")
    assert tail(tmp_path / "run.log", max_lines=5).count("\n") == 5


def test_write_config_snapshot_round_trips(tmp_path):
    cfg = {"raster": {"cell_size": 0.07}, "capture": {"fps": None}}
    path = write_config_snapshot(tmp_path, cfg)
    assert yaml.safe_load(path.read_text()) == cfg


def test_execute_records_failure_and_stops(tmp_path):
    """A run with a missing source must fail at convert and go no further."""
    run_dir = tmp_path / "bad_run"
    run_dir.mkdir()
    RunState(name="bad_run", source=str(tmp_path / "nope.xyz")).save(run_dir)

    state = execute(run_dir, source=str(tmp_path / "nope.xyz"))

    assert state.status == FAILED
    assert state.stage("convert").status == FAILED
    assert "convert" in state.error
    # Later stages must never have run.
    for later in ("datum", "heightmap", "metrics", "report"):
        assert state.stage(later).status == "pending"
    # And the failure is on disk, not just in memory.
    assert RunState.load(run_dir).status == FAILED
    assert "FAILED" in tail(run_dir / "run.log")


def test_execute_runs_a_real_pipeline_end_to_end(tmp_path, monkeypatch):
    """Small synthetic capture through convert -> ... -> report."""
    from wakepipe.synth_wake import WakeParams, wake_sequence

    monkeypatch.chdir(tmp_path)
    src = tmp_path / "tiny.xyz"
    with open(src, "w") as fh:
        fh.write("Frame,X,Y,Z\n")
        for fid, (xyz, _, _) in enumerate(
                wake_sequence(3, WakeParams(n_points=40_000, seed=2), rgb=False)):
            for row in np.asarray(xyz, dtype=np.float64) * 1000.0:
                fh.write(f"{fid},{row[0]:.3f},{row[1]:.3f},{row[2]:.3f}\n")

    run_dir = tmp_path / "runs" / "tiny"
    run_dir.mkdir(parents=True)
    write_config_snapshot(run_dir, {
        "capture": {"units": "mm", "up_axis": "-y", "forward_axis": "z"},
        "convert": {"voxel_size": None, "min_points_per_frame": 100},
        "datum": {"ransac": {"iterations": 120, "subsample": 20_000},
                  "roi": {"lateral_exclude": 6.5, "lateral_max": 9.0,
                          "forward_min": 2.0, "forward_max": 13.0}},
        "raster": {"cell_size": 0.10,
                   "bounds": {"forward": [2.0, 13.0], "lateral": [-9.0, 9.0]}},
        "temporal": {"window_frames": 3, "min_frames_per_cell": 2},
        "metrics": {"face_region": {"forward": [2.5, 12.5],
                                    "lateral": [-6.0, 6.0]}},
    })
    RunState(name="tiny", source=str(src)).save(run_dir)

    state = execute(run_dir, source=str(src))

    assert state.status == COMPLETE, state.error
    assert all(s.status in (COMPLETE, "skipped") for s in state.stages)
    for artefact in ("manifest.json", "datum.parquet", "heightmap.npz",
                     "metrics.json", "metrics.csv"):
        assert (run_dir / artefact).exists(), artefact
    assert (tmp_path / "reports" / "tiny_report.png").exists()
    assert state.headline.get("has_wave") is True


def test_execute_skips_convert_when_store_exists(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    run_dir = tmp_path / "r"
    run_dir.mkdir()
    (run_dir / "manifest.parquet").write_text("x")
    (run_dir / "manifest.json").write_text("{}")
    RunState(name="r").save(run_dir)

    state = execute(run_dir, skip_convert=True)
    assert state.stage("convert").status == "skipped"
    # It then fails at datum on the stub manifest -- but convert was not re-run.
    assert state.status == FAILED
    assert state.stage("datum").status == FAILED


# ----------------------------------------------------------------------
# GUI smoke tests
# ----------------------------------------------------------------------

def _app(tmp_path, monkeypatch):
    """Render the app against an empty workspace rooted at tmp_path."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data" / "processed").mkdir(parents=True, exist_ok=True)
    (tmp_path / "configs").mkdir(exist_ok=True)
    return AppTest.from_file(str(APP_ABS), default_timeout=60).run()


def test_app_renders_with_no_runs(tmp_path, monkeypatch):
    at = _app(tmp_path, monkeypatch)
    assert not at.exception
    # The product header is CSS-injected markdown, not st.title.
    assert any("WAKEPIPE" in m.value for m in at.markdown)
    assert len(at.tabs) == 4


def test_app_lists_an_existing_run(tmp_path, monkeypatch):
    processed = tmp_path / "data" / "processed" / "demo"
    processed.mkdir(parents=True)
    (processed / "manifest.json").write_text("{}")
    (processed / "metrics.json").write_text(
        '{"has_wave": false, "measurement_confidence": "none", "crest_height": null}')
    (tmp_path / "configs").mkdir(exist_ok=True)
    monkeypatch.chdir(tmp_path)

    at = AppTest.from_file(str(APP_ABS), default_timeout=60).run()
    assert not at.exception
    # The runs list is a styled HTML table in markdown, and the run is also
    # offered in the detail selectbox.
    assert any("demo" in m.value for m in at.markdown)
    assert any("demo" in sb.options for sb in at.selectbox)


def test_app_reports_a_failed_run_as_failed(tmp_path, monkeypatch):
    """A half-finished run must never present as complete in the GUI."""
    processed = tmp_path / "data" / "processed" / "broken"
    processed.mkdir(parents=True)
    (processed / "manifest.json").write_text("{}")
    state = RunState(name="broken")
    state.finish_stage("convert", 1.0)
    state.fail_stage("datum", "RuntimeError: no usable frames")
    state.save(processed)
    (tmp_path / "configs").mkdir(exist_ok=True)
    monkeypatch.chdir(tmp_path)

    at = AppTest.from_file(str(APP_ABS), default_timeout=60).run()
    assert not at.exception
    # The failed status must be visible in the runs table as a red pill.
    rendered = " ".join(m.value for m in at.markdown)
    assert 'wp-bad">failed</span>' in rendered
