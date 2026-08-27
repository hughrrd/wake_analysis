"""Run-state persistence, discovery, and runner behaviour."""

import json

import pytest

from wakepipe.runstate import (
    COMPLETE, FAILED, PENDING, RUNNING, SKIPPED, STAGES, RunState,
    discover_runs, infer_state, is_converted, load_or_infer, read_headline,
)


def test_new_state_has_all_stages_pending():
    s = RunState(name="r1")
    assert [x.name for x in s.stages] == list(STAGES)
    assert all(x.status == PENDING for x in s.stages)
    assert s.status == PENDING
    assert s.progress == 0.0


def test_stage_transitions_and_progress():
    s = RunState(name="r1")
    s.start_stage("convert")
    assert s.stage("convert").status == RUNNING
    assert s.status == RUNNING

    s.finish_stage("convert", 12.34)
    assert s.stage("convert").status == COMPLETE
    assert s.stage("convert").elapsed_s == 12.34
    assert s.progress == pytest.approx(1 / len(STAGES))

    s.skip_stage("datum")
    assert s.stage("datum").status == SKIPPED
    assert s.done_stages == 2


def test_failure_never_leaves_the_run_looking_complete():
    """A run that fails mid-way must not report success."""
    s = RunState(name="r1")
    s.finish_stage("convert", 1.0)
    s.fail_stage("datum", "RuntimeError: no usable frames")

    assert s.stage("datum").status == FAILED
    assert s.status == FAILED
    assert "datum" in s.error

    # Even an explicit finish() keeps it failed.
    s.finish()
    assert s.status == FAILED


def test_save_and_load_round_trip(tmp_path):
    s = RunState(name="r1", source="/data/x.xyz",
                 config={"raster": {"cell_size": 0.05}})
    s.finish_stage("convert", 2.0)
    s.save(tmp_path)

    back = RunState.load(tmp_path)
    assert back.name == "r1"
    assert back.source == "/data/x.xyz"
    assert back.config["raster"]["cell_size"] == 0.05
    assert back.stage("convert").status == COMPLETE
    assert back.stage("convert").elapsed_s == 2.0


def test_save_is_atomic(tmp_path):
    """The GUI polls this file while a run writes it; no partial file may remain."""
    s = RunState(name="r1")
    s.save(tmp_path)
    assert (tmp_path / "run_state.json").exists()
    assert not list(tmp_path.glob("*.tmp"))
    json.loads((tmp_path / "run_state.json").read_text())  # parses


def test_unknown_stage_rejected():
    with pytest.raises(KeyError):
        RunState(name="r1").stage("nope")


# ----------------------------------------------------------------------
# inference for CLI-created runs
# ----------------------------------------------------------------------

def _make_run(dirpath, *, artefacts=(), metrics=None):
    dirpath.mkdir(parents=True, exist_ok=True)
    for a in artefacts:
        (dirpath / a).write_text("{}" if a.endswith(".json") else "x")
    if metrics is not None:
        (dirpath / "metrics.json").write_text(json.dumps(metrics))
    return dirpath


def test_infer_state_from_artefacts(tmp_path):
    run = _make_run(tmp_path / "cli_run",
                    artefacts=["manifest.json", "datum.parquet", "heightmap.npz"])
    s = infer_state(run)
    assert s.inferred
    assert s.stage("convert").status == COMPLETE
    assert s.stage("datum").status == COMPLETE
    assert s.stage("heightmap").status == COMPLETE
    assert s.stage("metrics").status == PENDING
    assert s.status == "partial"


def test_infer_state_complete_run(tmp_path, monkeypatch):
    run = _make_run(tmp_path / "done",
                    artefacts=["manifest.json", "datum.parquet", "heightmap.npz"],
                    metrics={"has_wave": True, "measurement_confidence": "high"})
    reports = tmp_path / "reports"
    reports.mkdir()
    (reports / "done_report.png").write_text("x")
    monkeypatch.chdir(tmp_path)

    s = infer_state(run)
    assert s.status == COMPLETE
    assert s.headline["has_wave"] is True


def test_load_or_infer_prefers_the_written_state(tmp_path):
    run = tmp_path / "r"
    _make_run(run, artefacts=["manifest.json"])
    written = RunState(name="r", source="/from/state.xyz")
    written.save(run)

    s = load_or_infer(run)
    assert not s.inferred
    assert s.source == "/from/state.xyz"


def test_load_or_infer_falls_back_on_corrupt_state(tmp_path):
    """A truncated state file must not break the Runs tab."""
    run = _make_run(tmp_path / "r", artefacts=["manifest.json"])
    (run / "run_state.json").write_text("{not json")

    s = load_or_infer(run)
    assert s.inferred
    assert s.stage("convert").status == COMPLETE


def test_discover_runs_orders_newest_first(tmp_path):
    a = _make_run(tmp_path / "a", artefacts=["manifest.json"])
    b = _make_run(tmp_path / "b", artefacts=["manifest.json"])
    RunState(name="a", updated_at="2024-01-01T00:00:00").save(a)
    RunState(name="b", updated_at="2025-01-01T00:00:00").save(b)

    found = discover_runs(tmp_path)
    assert [r.name for r in found] == ["b", "a"]


def test_discover_runs_ignores_non_run_directories(tmp_path):
    _make_run(tmp_path / "real", artefacts=["manifest.json"])
    (tmp_path / "junk").mkdir()
    (tmp_path / "loose.txt").write_text("x")

    assert [r.name for r in discover_runs(tmp_path)] == ["real"]


def test_discover_runs_on_missing_root(tmp_path):
    assert discover_runs(tmp_path / "nope") == []


def test_is_converted_requires_both_manifests(tmp_path):
    run = tmp_path / "r"
    run.mkdir()
    assert not is_converted(run)
    (run / "manifest.parquet").write_text("x")
    assert not is_converted(run)
    (run / "manifest.json").write_text("{}")
    assert is_converted(run)


def test_read_headline_tolerates_missing_and_corrupt(tmp_path):
    assert read_headline(tmp_path) == {}
    (tmp_path / "metrics.json").write_text("{oops")
    assert read_headline(tmp_path) == {}


def test_read_headline_extracts_only_known_keys(tmp_path):
    (tmp_path / "metrics.json").write_text(json.dumps(
        {"has_wave": False, "measurement_confidence": "none", "crest_height": None,
         "some_internal_field": 1}))
    h = read_headline(tmp_path)
    assert h["has_wave"] is False
    assert "some_internal_field" not in h
