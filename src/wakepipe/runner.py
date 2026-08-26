"""Sequential pipeline execution with persisted state and a streamed log.

Runs as its own process (`python -m wakepipe.runner --run-dir ...`) so a
multi-minute convert cannot block the GUI. Progress is communicated only
through files in the run directory:

    run_state.json   status, timings, config snapshot, headline metrics
    run.log          appended stage output, tailed by the GUI

A stage failure stops the run and is recorded on both the stage and the run, so
a half-finished run is never labelled complete.
"""

from __future__ import annotations

import argparse
import time
import traceback
from pathlib import Path

import yaml

from .config import load_config
from .runstate import RunState, is_converted, load_or_infer, read_headline

LOG_FILE = "run.log"


class Logger:
    """Append-only log writer; flushes every line so the GUI can tail it."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def __call__(self, message: str = "") -> None:
        with open(self.path, "a") as fh:
            fh.write(f"{message}\n")
            fh.flush()

    def rule(self, title: str) -> None:
        self(f"\n{'=' * 62}\n{title}\n{'=' * 62}")


def write_config_snapshot(run_dir: Path, config: dict) -> Path:
    """Persist the effective config beside the run so it is reproducible."""
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / "config.yaml"
    with open(path, "w") as fh:
        yaml.safe_dump(config, fh, sort_keys=False)
    return path


def execute(
    run_dir: str | Path,
    *,
    source: str | None = None,
    skip_convert: bool = False,
    max_frames: int | None = None,
    stages: tuple[str, ...] | None = None,
) -> RunState:
    """Run convert -> datum -> heightmap -> metrics -> report in order.

    `stages` restricts execution to a subset (in pipeline order); stages not
    selected keep whatever status they already had. Used by the Inspect tab to
    re-run heightmap -> metrics -> report after a window change without paying
    for convert and datum again.
    """
    run_dir = Path(run_dir)
    # load_or_infer, not RunState.load: a CLI-created run has no state file,
    # and the Inspect tab re-runs stage subsets on exactly those runs. Loading
    # strictly used to crash the runner here -- silently, because stderr went
    # to DEVNULL -- while the GUI inferred "complete" from the stale artefacts.
    state = load_or_infer(run_dir)
    state.inferred = False
    log = Logger(run_dir / LOG_FILE)

    cfg_path = run_dir / "config.yaml"
    cfg = load_config(cfg_path if cfg_path.exists() else None)
    source = source or state.source

    # Imported here so a failure in one stage's dependencies cannot stop the
    # runner from recording the error.
    from .flatten import flatten_enabled
    from .pipeline import run_datum, run_flatten, run_heightmap, run_metrics
    from .report import build_report
    from .store import convert

    def _convert():
        if skip_convert or is_converted(run_dir):
            log("[convert] existing frame store found -- skipping")
            state.skip_stage("convert")
            return False
        if not source:
            raise ValueError("no source file given for convert")
        if not Path(source).exists():
            raise FileNotFoundError(f"source not found: {source}")
        man = convert(
            source, run_dir,
            unit_scale=cfg.unit_scale,
            voxel_size=cfg.section("convert", "voxel_size"),
            min_points_per_frame=cfg.section("convert", "min_points_per_frame"),
            min_points_fraction=cfg.section("convert", "min_points_fraction"),
            block_size=cfg.section("convert", "batch_bytes"),
            max_frames=max_frames,
        )
        meta = man.meta
        log(f"[convert] {meta['n_frames']} frames "
            f"({meta['n_frames_ok']} ok), {meta['total_points']:,} points")
        log(f"[convert] throughput {meta.get('throughput_MB_s')} MB/s, "
            f"rgb={meta['has_rgb']}")
        return True

    def _flatten():
        if not flatten_enabled(cfg):
            log("[flatten] disabled in config -- skipped")
            state.skip_stage("flatten")
            return
        run_flatten(run_dir, cfg, log=log)

    actions = {
        "convert": _convert,
        "datum": lambda: run_datum(run_dir, cfg, log=log),
        "flatten": _flatten,
        "heightmap": lambda: run_heightmap(run_dir, cfg, log=log),
        "metrics": lambda: run_metrics(run_dir, cfg, log=log),
        "report": lambda: log(f"[report] wrote {build_report(run_dir, cfg)}"),
    }

    if stages is not None:
        unknown = set(stages) - set(actions)
        if unknown:
            raise ValueError(f"unknown stage(s): {sorted(unknown)}")

    for name, action in actions.items():
        if stages is not None and name not in stages:
            continue
        log.rule(f"STAGE: {name}")
        state.start_stage(name)
        state.save(run_dir)
        t0 = time.perf_counter()
        try:
            action()
        except Exception as exc:  # noqa: BLE001 - recorded, then re-raised as state
            detail = f"{type(exc).__name__}: {exc}"
            log(f"\n!! {name} FAILED -- {detail}")
            log(traceback.format_exc())
            state.fail_stage(name, detail)
            state.save(run_dir)
            log.rule(f"RUN FAILED at stage '{name}'")
            return state

        elapsed = time.perf_counter() - t0
        if state.stage(name).status != "skipped":
            state.finish_stage(name, elapsed)
            log(f"[{name}] done in {elapsed:.1f}s")
        state.headline = read_headline(run_dir)
        state.save(run_dir)

    state.finish()
    state.save(run_dir)
    log.rule("RUN COMPLETE")
    return state


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="wakepipe run executor")
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--source", default=None)
    ap.add_argument("--skip-convert", action="store_true")
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--stages", default=None,
                    help="comma-separated subset of stages to run")
    args = ap.parse_args(argv)

    stages = tuple(s for s in args.stages.split(",") if s) if args.stages else None
    try:
        state = execute(args.run_dir, source=args.source,
                        skip_convert=args.skip_convert,
                        max_frames=args.max_frames, stages=stages)
    except Exception:  # noqa: BLE001 - a crashed runner must never be silent
        Logger(Path(args.run_dir) / LOG_FILE)(
            f"!! runner crashed before/outside stage execution\n"
            f"{traceback.format_exc()}")
        return 1
    return 0 if state.status == "complete" else 1


def start_background(
    run_dir: str | Path,
    *,
    source: str | None = None,
    skip_convert: bool = False,
    max_frames: int | None = None,
    stages: tuple[str, ...] | None = None,
):
    """Spawn the runner as a detached process and return the Popen handle.

    The GUI never waits on this; it polls run_state.json and run.log.
    """
    import subprocess
    import sys

    cmd = [sys.executable, "-m", "wakepipe.runner", "--run-dir", str(run_dir)]
    if source:
        cmd += ["--source", str(source)]
    if skip_convert:
        cmd.append("--skip-convert")
    if max_frames:
        cmd += ["--max-frames", str(max_frames)]
    if stages:
        cmd += ["--stages", ",".join(stages)]
    return subprocess.Popen(cmd, stdout=subprocess.DEVNULL,
                            stderr=subprocess.STDOUT, start_new_session=True)


def tail(path: str | Path, max_lines: int = 400) -> str:
    """Last `max_lines` of the run log, for display."""
    p = Path(path)
    if not p.exists():
        return ""
    with open(p, errors="replace") as fh:
        lines = fh.readlines()
    return "".join(lines[-max_lines:])


def load_run_config(run_dir: str | Path) -> dict:
    """The config snapshot a run was executed with."""
    path = Path(run_dir) / "config.yaml"
    if not path.exists():
        return {}
    with open(path) as fh:
        return yaml.safe_load(fh) or {}


if __name__ == "__main__":
    raise SystemExit(main())
