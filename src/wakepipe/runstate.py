"""Per-run state file: status, timestamps, config snapshot, headline metrics.

Written to `<run>/run_state.json` so the GUI's Runs tab is fast and survives a
restart without re-reading heightmaps or re-running metrics.

Runs created by the CLI have no state file. `load_or_infer` reconstructs one
from the artefacts on disk, so CLI and GUI runs appear side by side.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

STATE_FILE = "run_state.json"

# Stage order is also the execution order. `flatten` is the optional
# calibration-correction stage; it is skipped unless flatten.enabled.
STAGES = ("convert", "datum", "flatten", "heightmap", "metrics", "report")

PENDING, RUNNING, COMPLETE, FAILED, SKIPPED = (
    "pending", "running", "complete", "failed", "skipped",
)

# Artefact that proves a stage finished, used to infer state for CLI runs.
STAGE_ARTEFACT = {
    "convert": "manifest.json",
    "datum": "datum.parquet",
    "heightmap": "heightmap.npz",
    "metrics": "metrics.json",
}


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


@dataclass
class StageState:
    name: str
    status: str = PENDING
    started_at: str | None = None
    finished_at: str | None = None
    elapsed_s: float | None = None
    error: str | None = None


@dataclass
class RunState:
    """Everything the Runs tab needs without touching the heavy artefacts."""

    name: str
    source: str = ""
    config_path: str = ""
    config: dict[str, Any] = field(default_factory=dict)
    status: str = PENDING
    created_at: str = field(default_factory=_now)
    updated_at: str = field(default_factory=_now)
    stages: list[StageState] = field(default_factory=list)
    error: str | None = None
    headline: dict[str, Any] = field(default_factory=dict)
    inferred: bool = False       # reconstructed from disk, not written by a run

    # -- construction ----------------------------------------------------

    def __post_init__(self) -> None:
        if not self.stages:
            self.stages = [StageState(name=s) for s in STAGES]
        self.stages = [
            s if isinstance(s, StageState) else StageState(**s) for s in self.stages
        ]

    def stage(self, name: str) -> StageState:
        for s in self.stages:
            if s.name == name:
                return s
        if name in STAGES:
            # A state file written before this stage existed (e.g. `flatten`
            # added 2026-08): backfill it at its pipeline position.
            s = StageState(name=name)
            order = {n: i for i, n in enumerate(STAGES)}
            self.stages.append(s)
            self.stages.sort(key=lambda x: order.get(x.name, len(STAGES)))
            return s
        raise KeyError(f"unknown stage {name!r}")

    # -- transitions -----------------------------------------------------

    def start_stage(self, name: str) -> StageState:
        s = self.stage(name)
        s.status, s.started_at, s.error = RUNNING, _now(), None
        self.status = RUNNING
        self.updated_at = _now()
        return s

    def finish_stage(self, name: str, elapsed: float) -> StageState:
        s = self.stage(name)
        s.status, s.finished_at, s.elapsed_s = COMPLETE, _now(), round(elapsed, 2)
        self.updated_at = _now()
        return s

    def skip_stage(self, name: str) -> StageState:
        s = self.stage(name)
        s.status, s.finished_at = SKIPPED, _now()
        self.updated_at = _now()
        return s

    def fail_stage(self, name: str, error: str) -> StageState:
        s = self.stage(name)
        s.status, s.finished_at, s.error = FAILED, _now(), error
        # A failed stage fails the run: never leave it looking complete.
        self.status, self.error = FAILED, f"{name}: {error}"
        self.updated_at = _now()
        return s

    def finish(self) -> None:
        self.status = FAILED if self.error else COMPLETE
        self.updated_at = _now()

    @property
    def done_stages(self) -> int:
        return sum(1 for s in self.stages
                   if s.status in (COMPLETE, SKIPPED))

    @property
    def progress(self) -> float:
        return self.done_stages / max(len(self.stages), 1)

    # -- persistence -----------------------------------------------------

    def save(self, run_dir: str | Path) -> Path:
        run_dir = Path(run_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
        path = run_dir / STATE_FILE
        tmp = path.with_suffix(".json.tmp")
        # Atomic replace: the GUI polls this file while a run writes it.
        with open(tmp, "w") as fh:
            json.dump(asdict(self), fh, indent=2, default=str)
        tmp.replace(path)
        return path

    @classmethod
    def load(cls, run_dir: str | Path) -> "RunState":
        with open(Path(run_dir) / STATE_FILE) as fh:
            return cls(**json.load(fh))


def infer_state(run_dir: str | Path) -> RunState:
    """Reconstruct a state for a run created outside the GUI."""
    run_dir = Path(run_dir)
    state = RunState(name=run_dir.name, inferred=True)

    for name in STAGES:
        artefact = STAGE_ARTEFACT.get(name)
        if artefact and (run_dir / artefact).exists():
            state.stage(name).status = COMPLETE
    # The report is a figure outside the run directory.
    if (Path("reports") / f"{run_dir.name}_report.png").exists():
        state.stage("report").status = COMPLETE
    # Flatten is optional: its artefact proves it ran; otherwise it was (or
    # would have been) skipped, which must not leave the run looking partial.
    state.stage("flatten").status = (
        COMPLETE if (run_dir / "flatten.json").exists() else SKIPPED)

    manifest = run_dir / "manifest.json"
    if manifest.exists():
        try:
            with open(manifest) as fh:
                meta = json.load(fh)
            state.source = meta.get("source", "")
            state.created_at = datetime.fromtimestamp(
                manifest.stat().st_mtime).isoformat(timespec="seconds")
            state.updated_at = state.created_at
        except (OSError, json.JSONDecodeError):
            pass

    cfg = run_dir / "config.yaml"
    if cfg.exists():
        state.config_path = str(cfg)

    done = state.done_stages
    state.status = (COMPLETE if done == len(STAGES)
                    else PENDING if done == 0 else "partial")
    state.headline = read_headline(run_dir)
    return state


def read_headline(run_dir: str | Path) -> dict[str, Any]:
    """Headline metrics for the Runs table, straight from metrics.json."""
    path = Path(run_dir) / "metrics.json"
    if not path.exists():
        return {}
    try:
        with open(path) as fh:
            m = json.load(fh)
    except (OSError, json.JSONDecodeError):
        return {}
    # Runs written before the rename carry the old "confidence" key.
    if "measurement_confidence" not in m and "confidence" in m:
        m["measurement_confidence"] = m["confidence"]
    keys = ("has_wave", "measurement_confidence",
            "measurement_confidence_reason", "crest_height", "face_steepness",
            "pocket_length", "wavelength", "usable_width", "crest_curvature",
            "cleanliness_std", "n_detected", "n_sections")
    return {k: m.get(k) for k in keys if k in m}


def load_or_infer(run_dir: str | Path) -> RunState:
    """State from the run's file, else reconstructed from its artefacts."""
    run_dir = Path(run_dir)
    if (run_dir / STATE_FILE).exists():
        try:
            state = RunState.load(run_dir)
        except (OSError, json.JSONDecodeError, TypeError):
            return infer_state(run_dir)
        # Headline metrics may post-date the last state write.
        if not state.headline:
            state.headline = read_headline(run_dir)
        return state
    return infer_state(run_dir)


class RunActiveError(RuntimeError):
    """Refusing to delete a run whose pipeline is currently executing."""


class UnsafeRunPathError(ValueError):
    """The requested deletion target is not a run directory under the root."""


def delete_run(name: str, root: str | Path = "data/processed") -> Path:
    """Delete one run directory under `root`. Returns the deleted path.

    Safety:
    - `name` must be a bare directory name (no separators, no '..'), and the
      resolved target must be a direct child of the resolved root, so neither
      crafted names nor a symlinked run directory can reach outside
      data/processed/.
    - A run whose state file says RUNNING is refused: its executor process is
      writing into the directory right now.
    """
    import shutil

    root = Path(root)
    if not name or Path(name).name != name or name in (".", ".."):
        raise UnsafeRunPathError(f"not a valid run name: {name!r}")

    target = root / name
    if not target.is_dir():
        raise UnsafeRunPathError(f"no such run directory: {target}")
    if target.is_symlink() or target.resolve().parent != root.resolve():
        raise UnsafeRunPathError(
            f"{target} does not resolve to a directory inside {root}"
        )
    if not is_run_dir(target):
        raise UnsafeRunPathError(
            f"{target} does not look like a run (no state file or manifest)"
        )

    state = load_or_infer(target)
    if state.status == RUNNING:
        raise RunActiveError(
            f"run {name!r} is currently executing; wait for it to finish "
            "or fail before deleting"
        )

    shutil.rmtree(target)
    return target


def is_run_dir(path: Path) -> bool:
    """A directory counts as a run if it holds a state file or a manifest."""
    return path.is_dir() and (
        (path / STATE_FILE).exists() or (path / "manifest.json").exists()
    )


def discover_runs(root: str | Path = "data/processed") -> list[RunState]:
    """All runs under `root`, newest first."""
    root = Path(root)
    if not root.is_dir():
        return []
    runs = [load_or_infer(p) for p in sorted(root.iterdir()) if is_run_dir(p)]
    return sorted(runs, key=lambda s: s.updated_at, reverse=True)


def is_converted(run_dir: str | Path) -> bool:
    """True when a usable frame store already exists, so convert can be skipped."""
    run_dir = Path(run_dir)
    return (run_dir / "manifest.parquet").exists() and (
        run_dir / "manifest.json").exists()
