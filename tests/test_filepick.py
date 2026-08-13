"""Native file-picker logic.

The dialog itself cannot run headless, so `gui_filepick` is factored to keep
every decision unit-testable: validation, display truncation, last-directory
persistence, and the subprocess wrapper with `run` and `platform` injected.
The AppTest cases at the bottom exercise the Browse wiring with the dialog
mocked out.
"""

import subprocess
import sys
from pathlib import Path

import pytest

from wakepipe import gui_filepick as fp


# ----------------------------------------------------------------------
# formatting
# ----------------------------------------------------------------------

def test_human_size_boundaries():
    assert fp.human_size(0) == "0.0 B"
    assert fp.human_size(1023) == "1023.0 B"
    assert fp.human_size(1024) == "1.0 KB"
    assert fp.human_size(35.9 * 1024**3) == "35.9 GB"


def test_middle_truncate_short_path_unchanged():
    assert fp.middle_truncate("/tmp/a.xyz", 64) == "/tmp/a.xyz"


def test_middle_truncate_keeps_both_ends():
    path = "/Users/hughd/very/long/nested/capture/directory/tree/test.xyz"
    out = fp.middle_truncate(path, 30)
    assert len(out) == 30
    assert "…" in out
    assert out.startswith("/Users/hughd")
    assert out.endswith("test.xyz")


# ----------------------------------------------------------------------
# validation
# ----------------------------------------------------------------------

def test_validate_source_blank_is_none():
    assert fp.validate_source("") is None
    assert fp.validate_source("   ") is None


def test_validate_source_existing_xyz(tmp_path):
    p = tmp_path / "capture.xyz"
    p.write_bytes(b"x" * 2048)
    info = fp.validate_source(str(p))
    assert info.ok
    assert info.size == 2048
    assert not info.warn_ext


def test_validate_source_missing(tmp_path):
    info = fp.validate_source(str(tmp_path / "nope.xyz"))
    assert not info.exists and not info.ok
    assert info.size is None


def test_validate_source_directory_is_not_a_file(tmp_path):
    info = fp.validate_source(str(tmp_path))
    assert info.exists and not info.is_file and not info.ok


def test_validate_source_unreadable(tmp_path, monkeypatch):
    p = tmp_path / "locked.xyz"
    p.write_text("x")
    monkeypatch.setattr(fp.os, "access", lambda *a, **k: False)
    info = fp.validate_source(str(p))
    assert info.is_file and not info.readable and not info.ok


def test_validate_source_warns_on_foreign_extension(tmp_path):
    p = tmp_path / "capture.csv"
    p.write_text("x")
    info = fp.validate_source(str(p))
    assert info.ok and info.warn_ext


def test_validate_source_expands_tilde(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    (tmp_path / "capture.xyz").write_text("x")
    info = fp.validate_source("~/capture.xyz")
    assert info.ok
    assert info.path == tmp_path / "capture.xyz"


# ----------------------------------------------------------------------
# last-directory persistence
# ----------------------------------------------------------------------

@pytest.fixture
def config_home(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    return tmp_path


def test_last_dir_round_trips(config_home, tmp_path):
    fp.save_last_dir(tmp_path)
    assert fp.load_last_dir() == tmp_path


def test_load_last_dir_unset_is_none(config_home):
    assert fp.load_last_dir() is None


def test_load_last_dir_corrupt_json_is_none(config_home):
    fp.config_dir().mkdir(parents=True)
    (fp.config_dir() / "gui_state.json").write_text("{not json")
    assert fp.load_last_dir() is None


def test_load_last_dir_vanished_directory_is_none(config_home, tmp_path):
    gone = tmp_path / "was_here"
    gone.mkdir()
    fp.save_last_dir(gone)
    gone.rmdir()
    assert fp.load_last_dir() is None


def test_save_last_dir_swallows_unwritable_config(tmp_path, monkeypatch):
    # Point XDG_CONFIG_HOME at a regular file: mkdir under it must fail,
    # and save must stay silent rather than break the GUI.
    blocker = tmp_path / "blocker"
    blocker.write_text("")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(blocker))
    fp.save_last_dir(tmp_path)          # must not raise
    assert fp.load_last_dir() is None


# ----------------------------------------------------------------------
# dialog subprocess wrapper (dialog mocked -- it cannot run headless)
# ----------------------------------------------------------------------

def _proc(rc=0, stdout="", stderr=""):
    return subprocess.CompletedProcess([], rc, stdout, stderr)


def test_osascript_argv_has_filter_and_location(tmp_path):
    argv = fp._osascript_argv(tmp_path, ("xyz",))
    assert argv[0] == "osascript"
    script = argv[2]
    assert 'of type {"xyz"}' in script
    assert f'POSIX file "{tmp_path}"' in script


def test_osascript_argv_escapes_quotes():
    script = fp._osascript_argv(Path('/tmp/we"ird'), ())[2]
    assert '/tmp/we\\"ird' in script
    assert "of type" not in script


def test_tkinter_argv_uses_this_interpreter(tmp_path):
    argv = fp._tkinter_argv(tmp_path, ("xyz",))
    assert argv[0] == sys.executable
    assert argv[-2:] == [str(tmp_path), ".xyz"]


def test_choose_file_returns_selection():
    calls = []

    def run(argv, **kw):
        calls.append(argv)
        return _proc(stdout="/data/test.xyz\n")

    path, err = fp.choose_file(platform="darwin", run=run)
    assert (path, err) == ("/data/test.xyz", None)
    assert calls[0][0] == "osascript"


def test_choose_file_cancel_is_silent_on_macos():
    run = lambda *a, **k: _proc(rc=1, stderr="execution error: User canceled. (-128)")  # noqa: E731
    assert fp.choose_file(platform="darwin", run=run) == (None, None)


def test_choose_file_cancel_is_silent_on_tkinter():
    run = lambda *a, **k: _proc(stdout="\n")  # noqa: E731
    assert fp.choose_file(platform="linux", run=run) == (None, None)


def test_choose_file_surfaces_real_failure():
    run = lambda *a, **k: _proc(rc=1, stderr="osascript: no display\n")  # noqa: E731
    path, err = fp.choose_file(platform="darwin", run=run)
    assert path is None and "no display" in err


def test_choose_file_timeout_is_a_failure():
    def run(argv, **kw):
        raise subprocess.TimeoutExpired(argv, kw.get("timeout"))

    path, err = fp.choose_file(platform="darwin", run=run)
    assert path is None and "timed out" in err


def test_choose_file_missing_binary_is_a_failure():
    def run(argv, **kw):
        raise FileNotFoundError("osascript")

    path, err = fp.choose_file(platform="darwin", run=run)
    assert path is None and "could not launch" in err


def test_choose_file_dispatches_tkinter_off_macos():
    calls = []

    def run(argv, **kw):
        calls.append(argv)
        return _proc(stdout="/data/test.xyz\n")

    path, _ = fp.choose_file(platform="linux", run=run)
    assert path == "/data/test.xyz"
    assert calls[0][0] == sys.executable


# ----------------------------------------------------------------------
# GUI wiring (dialog mocked)
# ----------------------------------------------------------------------

st_testing = pytest.importorskip("streamlit.testing.v1")
AppTest = st_testing.AppTest

import wakepipe.gui_app  # noqa: E402

APP_ABS = Path(wakepipe.gui_app.__file__).resolve()


def _app(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    # Keep persistence away from the real ~/.config during tests.
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    (tmp_path / "data" / "processed").mkdir(parents=True, exist_ok=True)
    (tmp_path / "configs").mkdir(exist_ok=True)
    return AppTest.from_file(str(APP_ABS), default_timeout=60).run()


def test_browse_fills_input_and_persists_dir(tmp_path, monkeypatch):
    picked = tmp_path / "raw" / "test.xyz"
    picked.parent.mkdir()
    picked.write_bytes(b"x" * 1024)
    monkeypatch.setattr(fp, "choose_file",
                        lambda *a, **k: (str(picked), None))

    at = _app(tmp_path, monkeypatch)
    at.button(key="browse_src").click().run()
    assert not at.exception
    assert at.text_input(key="src_input").value == str(picked)
    assert at.session_state["wp_last_dir"] == picked.parent
    assert fp.load_last_dir() == picked.parent    # survives a GUI restart


def test_browse_cancel_leaves_input_untouched(tmp_path, monkeypatch):
    monkeypatch.setattr(fp, "choose_file", lambda *a, **k: (None, None))
    at = _app(tmp_path, monkeypatch)
    at.text_input(key="src_input").set_value("data/typed.xyz").run()
    at.button(key="browse_src").click().run()
    assert not at.exception
    assert at.text_input(key="src_input").value == "data/typed.xyz"


def test_browse_failure_shows_hint_not_crash(tmp_path, monkeypatch):
    monkeypatch.setattr(fp, "choose_file",
                        lambda *a, **k: (None, "no display"))
    at = _app(tmp_path, monkeypatch)
    at.button(key="browse_src").click().run()
    assert not at.exception
    assert any("no display" in c.value for c in at.caption)


def test_browse_reopens_in_last_directory(tmp_path, monkeypatch):
    seen = {}

    def fake_choose(initial_dir=None, *a, **k):
        seen["initial"] = initial_dir
        return None, None

    monkeypatch.setattr(fp, "choose_file", fake_choose)
    at = _app(tmp_path, monkeypatch)
    last = tmp_path / "captures"
    last.mkdir()
    fp.save_last_dir(last)                        # as a previous session would
    at.button(key="browse_src").click().run()
    assert seen["initial"] == last
