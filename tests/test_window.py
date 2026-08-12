"""Window-bounded temporal averaging (Inspect tab's frame selection)."""

import numpy as np
import pytest
import yaml

from wakepipe.config import ConfigError, load_config
from wakepipe.pipeline import load_heightmap, run_heightmap
from wakepipe.report import window_label
from wakepipe.runner import execute, write_config_snapshot
from wakepipe.runstate import COMPLETE, RunState
from wakepipe.raster import TemporalStack

N_FRAMES = 5

BASE_CONFIG = {
    "capture": {"units": "mm", "up_axis": "-y", "forward_axis": "z"},
    "convert": {"voxel_size": 0.05, "min_points_per_frame": 100},
    "datum": {"ransac": {"iterations": 120, "subsample": 20_000},
              "roi": {"lateral_exclude": 6.5, "lateral_max": 9.0,
                      "forward_min": 2.0, "forward_max": 13.0}},
    "raster": {"cell_size": 0.10,
               "bounds": {"forward": [2.0, 13.0], "lateral": [-9.0, 9.0]}},
    "temporal": {"window_frames": N_FRAMES, "min_frames_per_cell": 2},
    "metrics": {"face_region": {"forward": [2.5, 12.5], "lateral": [-6.0, 6.0]}},
}


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory):
    """One fully-processed 5-frame run, shared by the tests in this module."""
    from wakepipe.synth_wake import WakeParams, wake_sequence

    tmp = tmp_path_factory.mktemp("windowed")
    src = tmp / "tiny.xyz"
    with open(src, "w") as fh:
        fh.write("Frame,X,Y,Z\n")
        for fid, (xyz, _, _) in enumerate(
                wake_sequence(N_FRAMES, WakeParams(n_points=25_000, seed=3),
                              rgb=False)):
            for row in np.asarray(xyz, dtype=np.float64) * 1000.0:
                fh.write(f"{fid},{row[0]:.3f},{row[1]:.3f},{row[2]:.3f}\n")

    rd = tmp / "runs" / "tiny"
    rd.mkdir(parents=True)
    write_config_snapshot(rd, BASE_CONFIG)
    RunState(name="tiny", source=str(src)).save(rd)

    import os
    old = os.getcwd()
    os.chdir(tmp)  # report writes to ./reports
    try:
        state = execute(rd, source=str(src))
    finally:
        os.chdir(old)
    assert state.status == COMPLETE, state.error
    return rd


def _cfg_with_bounds(run_dir, start, end):
    data = {**BASE_CONFIG,
            "temporal": {**BASE_CONFIG["temporal"],
                         "frame_start": start, "frame_end": end}}
    p = run_dir / "config.yaml"
    with open(p, "w") as fh:
        yaml.safe_dump(data, fh)
    return load_config(p)


def test_unbounded_average_records_all_frame_ids(run_dir):
    stack = load_heightmap(run_dir)
    assert stack.frame_ids is not None
    np.testing.assert_array_equal(stack.frame_ids, np.arange(N_FRAMES))


def test_bounded_average_consumes_only_the_window(run_dir):
    cfg = _cfg_with_bounds(run_dir, 1, 3)
    stack = run_heightmap(run_dir, cfg, log=lambda *_: None)
    np.testing.assert_array_equal(stack.frame_ids, [1, 2, 3])
    # And the bound is persisted with the artefact.
    np.testing.assert_array_equal(load_heightmap(run_dir).frame_ids, [1, 2, 3])


def test_half_open_bounds(run_dir):
    stack = run_heightmap(run_dir, _cfg_with_bounds(run_dir, 3, None),
                          log=lambda *_: None)
    np.testing.assert_array_equal(stack.frame_ids, [3, 4])

    stack = run_heightmap(run_dir, _cfg_with_bounds(run_dir, None, 1),
                          log=lambda *_: None)
    np.testing.assert_array_equal(stack.frame_ids, [0, 1])


def test_empty_window_fails_loudly(run_dir):
    cfg = _cfg_with_bounds(run_dir, 40, 50)
    with pytest.raises(RuntimeError, match="selected window"):
        run_heightmap(run_dir, cfg, log=lambda *_: None)


def test_inverted_bounds_rejected(run_dir):
    cfg = _cfg_with_bounds(run_dir, 4, 2)
    with pytest.raises(ConfigError, match="must not exceed"):
        cfg.frame_bounds()


def test_stage_subset_reruns_only_selected_stages(run_dir, monkeypatch):
    """The Inspect tab's re-run: heightmap+metrics+report on a new window."""
    monkeypatch.chdir(run_dir.parents[1])
    _cfg_with_bounds(run_dir, 0, 2)
    before = RunState.load(run_dir)
    convert_finished = before.stage("convert").finished_at

    state = execute(run_dir, stages=("heightmap", "metrics", "report"))

    assert state.status == COMPLETE, state.error
    # Untouched stages keep their previous record.
    assert state.stage("convert").finished_at == convert_finished
    assert state.stage("datum").status == COMPLETE
    # The re-averaged artefact reflects the new window.
    np.testing.assert_array_equal(load_heightmap(run_dir).frame_ids, [0, 1, 2])


def test_execute_rejects_unknown_stage(run_dir):
    with pytest.raises(ValueError, match="unknown stage"):
        execute(run_dir, stages=("heightmap", "frobnicate"))


def test_stage_subset_works_without_state_file(run_dir, monkeypatch):
    """CLI-created runs have no run_state.json; the Inspect tab re-runs stage
    subsets on exactly those runs. This used to crash the runner before any
    stage executed -- silently, with the GUI then inferring 'complete' from
    the stale artefacts left by the original run."""
    monkeypatch.chdir(run_dir.parents[1])
    state_file = run_dir / "run_state.json"
    state_file.unlink()
    _cfg_with_bounds(run_dir, 1, 2)

    state = execute(run_dir, stages=("heightmap", "metrics", "report"))

    assert state.status == COMPLETE, state.error
    assert state_file.exists()          # the re-run leaves a real state behind
    assert not state.inferred
    np.testing.assert_array_equal(load_heightmap(run_dir).frame_ids, [1, 2])


def test_window_label_states_ids_and_gaps():
    def stack_with(ids):
        return TemporalStack(mean=None, variance=None, n_frames=None,
                             window=len(ids) if ids is not None else 7,
                             frame_ids=None if ids is None
                             else np.asarray(ids, dtype=np.int64))

    assert window_label(stack_with(None)) == "7 frames"
    assert window_label(stack_with([0, 1, 2])) == "3 frames (ids 0–2)"
    assert window_label(stack_with([2, 4, 5])) == "3 frames (ids 2–5, 1 gap(s))"


def test_inspect_tab_renders_player_and_strip(run_dir, monkeypatch):
    """GUI smoke: the Inspect tab builds its 3D view and diagnostics strip."""
    from pathlib import Path
    from streamlit.testing.v1 import AppTest

    workspace = run_dir.parents[1]
    (workspace / "data").mkdir(exist_ok=True)
    link = workspace / "data" / "processed"
    if not link.exists():
        link.symlink_to(run_dir.parent)
    monkeypatch.chdir(workspace)

    app = Path(__file__).resolve().parents[1] / "src" / "wakepipe" / "gui_app.py"
    at = AppTest.from_file(str(app), default_timeout=90).run()
    assert not at.exception
    labels = [t.label for t in at.tabs]
    assert "Inspect" in labels
    # The player slider and the window slider both exist, offering frame ids.
    sliders = at.select_slider
    assert any(sl.key == "insp_fid" for sl in sliders)
    assert any(sl.key == "insp_win" for sl in sliders)
