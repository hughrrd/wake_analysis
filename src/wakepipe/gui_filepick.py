"""Native file-browser dialog for the Streamlit GUI.

Path selection only: the dialog runs on the machine hosting the Streamlit
server and hands back an absolute path. No bytes of the capture (tens of GB)
ever travel through the browser or the websocket -- this is deliberately not
an upload widget.

The dialog always runs in a short-lived subprocess, never in the Streamlit
process itself: Tk is not thread-safe and Streamlit executes scripts on worker
threads, so importing tkinter there can deadlock or crash. On macOS the
subprocess is `osascript` driving the native chooser; elsewhere it is a
one-shot tkinter interpreter.

This module has no streamlit import, so every piece of logic is unit-testable;
the widget wiring lives in `gui_app`.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

# The dialog blocks one script run while open, so it must be bounded: on
# timeout the subprocess is killed, which closes the dialog, and the script
# runner is never wedged. Generous because a user may browse a deep tree.
DIALOG_TIMEOUT_S = 300

# Extension the pipeline expects; the dialog filters to it by default.
SOURCE_EXT = ".xyz"

_STATE_FILE = "gui_state.json"


# ----------------------------------------------------------------------
# per-user persistence (last-used directory)
# ----------------------------------------------------------------------

def config_dir() -> Path:
    """Per-user config directory. The repo had no per-user location before
    this module; ~/.config/wakepipe (honouring XDG_CONFIG_HOME) is the
    convention it establishes."""
    base = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    return Path(base) / "wakepipe"


def load_last_dir() -> Path | None:
    """Directory of the previous dialog selection, persisted across GUI
    restarts. None when unset, unreadable, corrupt, or no longer a directory."""
    try:
        data = json.loads((config_dir() / _STATE_FILE).read_text())
        d = Path(data["last_dir"])
        return d if d.is_dir() else None
    except (OSError, ValueError, KeyError, TypeError):
        return None


def save_last_dir(directory: Path) -> None:
    """Best-effort persist -- an unwritable home must never break the GUI."""
    try:
        config_dir().mkdir(parents=True, exist_ok=True)
        (config_dir() / _STATE_FILE).write_text(
            json.dumps({"last_dir": str(directory)}))
    except OSError:
        pass


# ----------------------------------------------------------------------
# path validation & display
# ----------------------------------------------------------------------

@dataclass(frozen=True)
class SourceInfo:
    """What the GUI needs to know about a typed or picked source path."""

    path: Path            # expanded, used internally -- never truncated
    exists: bool          # anything at all at the path
    is_file: bool
    readable: bool        # is_file and R_OK
    size: int | None      # bytes, regular files only
    warn_ext: bool        # is_file but the extension is not SOURCE_EXT

    @property
    def ok(self) -> bool:
        return self.is_file and self.readable


def validate_source(text: str) -> SourceInfo | None:
    """Inspect a user-entered path. None for blank input."""
    text = (text or "").strip()
    if not text:
        return None
    p = Path(text).expanduser()
    exists = p.exists()
    is_file = p.is_file()
    size = None
    if is_file:
        try:
            size = p.stat().st_size
        except OSError:
            pass
    return SourceInfo(
        path=p,
        exists=exists,
        is_file=is_file,
        readable=is_file and os.access(p, os.R_OK),
        size=size,
        warn_ext=is_file and p.suffix.lower() != SOURCE_EXT,
    )


def human_size(n: float) -> str:
    """1234567 -> '1.2 MB'."""
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} PB"


def middle_truncate(text: str, max_len: int = 64) -> str:
    """Shorten a long path for display, keeping both ends:
    '/Users/…/capture.xyz'. Display only -- callers keep the full path."""
    if len(text) <= max_len:
        return text
    keep = max_len - 1                # room for the ellipsis
    head = (keep + 1) // 2
    return text[:head] + "…" + text[len(text) - (keep - head):]


# ----------------------------------------------------------------------
# native dialog subprocess
# ----------------------------------------------------------------------

def _applescript_quote(s: str) -> str:
    return s.replace("\\", "\\\\").replace('"', '\\"')


def _osascript_argv(initial_dir: Path | None,
                    extensions: tuple[str, ...]) -> list[str]:
    """macOS: `choose file` returning a POSIX path.

    AppleScript's `of type` takes bare extensions and dims everything else.
    The native chooser has no "All files" toggle (an NSOpenPanel accessory
    view is not reachable from AppleScript), so files with other extensions
    are reached by typing the path into the text box -- the button help says
    so. The tkinter fallback below does offer an All-files filter.
    """
    script = 'POSIX path of (choose file with prompt "Select source capture"'
    if extensions:
        exts = ", ".join(f'"{e.lstrip(".")}"' for e in extensions)
        script += " of type {" + exts + "}"
    if initial_dir is not None:
        script += (' default location POSIX file "'
                   + _applescript_quote(str(initial_dir)) + '"')
    script += ")"
    return ["osascript", "-e", script]


# The -topmost lift matters: a dialog opened by a windowless subprocess
# otherwise starts buried behind the browser.
_TK_SCRIPT = """\
import sys
import tkinter as tk
from tkinter import filedialog

root = tk.Tk()
root.withdraw()
root.attributes("-topmost", True)
ext = sys.argv[2]
types = [("Wake capture", "*" + ext), ("All files", "*.*")] if ext \\
    else [("All files", "*.*")]
print(filedialog.askopenfilename(initialdir=sys.argv[1] or None,
                                 filetypes=types) or "")
"""


def _tkinter_argv(initial_dir: Path | None,
                  extensions: tuple[str, ...]) -> list[str]:
    """Cross-platform fallback: a one-shot tkinter interpreter."""
    ext = "." + extensions[0].lstrip(".") if extensions else ""
    return [sys.executable, "-c", _TK_SCRIPT, str(initial_dir or ""), ext]


def choose_file(
    initial_dir: Path | None = None,
    extensions: tuple[str, ...] = (SOURCE_EXT,),
    *,
    timeout: float = DIALOG_TIMEOUT_S,
    platform: str = sys.platform,
    run=subprocess.run,
) -> tuple[str | None, str | None]:
    """Open a native file dialog and return (path, error).

    (path, None) -- a file was selected
    (None, None) -- the user cancelled; callers treat it as a silent no-op
    (None, msg)  -- the dialog could not run (headless session, unsupported
                    platform, timeout); msg is a short hint for the user

    `platform` and `run` are injectable for tests; the dialog itself cannot
    be exercised headlessly.
    """
    if platform == "darwin":
        argv = _osascript_argv(initial_dir, extensions)
    else:
        argv = _tkinter_argv(initial_dir, extensions)
    try:
        proc = run(argv, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return None, "the file dialog timed out and was closed"
    except OSError as exc:
        return None, f"could not launch the file dialog: {exc}"

    if proc.returncode != 0:
        stderr = (proc.stderr or "").strip()
        # AppleScript reports Cancel as error -128 with a non-zero exit.
        if platform == "darwin" and "-128" in stderr:
            return None, None
        return None, (stderr.splitlines()[-1] if stderr
                      else "the file dialog failed to open")

    path = (proc.stdout or "").strip()
    if not path:            # tkinter prints an empty line on Cancel
        return None, None
    return path, None
