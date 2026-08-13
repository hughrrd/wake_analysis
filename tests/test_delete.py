"""Run deletion: path safety and the running-run guard."""

import pytest

from wakepipe.runstate import (
    RUNNING, RunActiveError, RunState, UnsafeRunPathError, delete_run,
)


@pytest.fixture
def root(tmp_path):
    r = tmp_path / "data" / "processed"
    r.mkdir(parents=True)
    return r


def _make_run(root, name, status="complete"):
    d = root / name
    d.mkdir()
    (d / "manifest.json").write_text("{}")
    state = RunState(name=name)
    state.status = status
    state.save(d)
    return d


def test_deletes_a_completed_run(root):
    d = _make_run(root, "old_run")
    (d / "voxel").mkdir()
    (d / "voxel" / "frame_000000.npz").write_bytes(b"x")

    deleted = delete_run("old_run", root)

    assert deleted == d
    assert not d.exists()


def test_refuses_a_running_run(root):
    d = _make_run(root, "busy", status=RUNNING)
    with pytest.raises(RunActiveError, match="currently executing"):
        delete_run("busy", root)
    assert d.exists()


@pytest.mark.parametrize("name", [
    "", ".", "..", "../outside", "sub/dir", "/etc", "a/../../b",
])
def test_refuses_path_traversal_names(root, name):
    victim = root.parent / "outside"
    victim.mkdir(exist_ok=True)
    with pytest.raises(UnsafeRunPathError):
        delete_run(name, root)
    assert victim.exists()


def test_refuses_missing_run(root):
    with pytest.raises(UnsafeRunPathError, match="no such run"):
        delete_run("ghost", root)


def test_refuses_symlink_escaping_the_root(root, tmp_path):
    """A run dir symlinked to the outside must never delete its target."""
    victim = tmp_path / "victim"
    victim.mkdir()
    (victim / "manifest.json").write_text("{}")
    (root / "sneaky").symlink_to(victim)

    with pytest.raises(UnsafeRunPathError):
        delete_run("sneaky", root)
    assert victim.exists()
    assert (victim / "manifest.json").exists()


def test_refuses_non_run_directories(root):
    """A directory without run artefacts is not deletable through this path."""
    (root / "not_a_run").mkdir()
    with pytest.raises(UnsafeRunPathError, match="does not look like a run"):
        delete_run("not_a_run", root)
    assert (root / "not_a_run").exists()


def test_inferred_state_runs_are_deletable(root):
    """CLI-created runs (no state file) infer a non-running state and delete."""
    d = root / "cli_run"
    d.mkdir()
    (d / "manifest.json").write_text("{}")

    delete_run("cli_run", root)
    assert not d.exists()
