"""`wakepipe` command line interface."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from .config import load_config
from .pipeline import run_datum, run_flatten, run_heightmap, run_metrics
from .runner import write_config_snapshot
from .store import convert
from .xyz_reader import sniff_schema


def _snapshot(run_dir, cfg) -> None:
    """Record the effective config beside the run.

    Every stage records what it actually ran with, so the GUI's Inspect tab
    can re-run stage subsets (heightmap -> metrics -> report on a new window)
    without silently falling back to packaged defaults, and the Runs tab can
    show the config that produced any run -- CLI and GUI runs alike.
    """
    write_config_snapshot(Path(run_dir), cfg.data)


def _add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument("-c", "--config", type=Path, default=None,
                   help="YAML config overriding configs/default.yaml")


def cmd_inspect(args) -> int:
    schema = sniff_schema(args.input)
    size = Path(args.input).stat().st_size
    print(json.dumps({
        "path": str(args.input),
        "size_bytes": size,
        "size_GB": round(size / 1e9, 2),
        "delimiter": schema.delimiter,
        "has_header": schema.has_header,
        "columns": schema.columns,
        "frame_column": schema.frame_col,
        "is_sequence": schema.is_sequence,
        "has_rgb": schema.has_rgb,
        "xyz_columns": list(schema.xyz_cols),
    }, indent=2))
    return 0


def cmd_convert(args) -> int:
    cfg = load_config(args.config)
    voxel = args.voxel if args.voxel is not None else cfg.section("convert",
                                                                 "voxel_size")
    t0 = time.perf_counter()

    def progress(rec, elapsed):
        if rec.frame_id % max(args.log_every, 1) == 0:
            rate = (rec.frame_id + 1) / max(elapsed, 1e-9)
            print(f"  frame {rec.frame_id:>6}  {rec.n_points:>9,} pts  "
                  f"{rate:5.2f} frames/s", flush=True)

    man = convert(
        args.input, args.out,
        unit_scale=cfg.unit_scale,
        voxel_size=voxel,
        min_points_per_frame=cfg.section("convert", "min_points_per_frame"),
        min_points_fraction=cfg.section("convert", "min_points_fraction"),
        block_size=cfg.section("convert", "batch_bytes"),
        max_frames=args.max_frames,
        progress=progress if args.log_every else None,
    )
    _snapshot(args.out, cfg)
    meta = man.meta
    print(f"\n[convert] {meta['n_frames']} frames "
          f"({meta['n_frames_ok']} ok), {meta['total_points']:,} points "
          f"in {time.perf_counter() - t0:.1f}s")
    print(f"[convert] throughput: {meta.get('throughput_MB_s')} MB/s, "
          f"{meta.get('points_per_s'):,.0f} pts/s")
    if meta.get("projected_full_file_s"):
        print(f"[convert] projected full-file time: "
              f"{meta['projected_full_file_s'] / 60:.1f} min")
    print(f"[convert] rgb: {meta['has_rgb']}  ->  {args.out}")
    return 0


def cmd_datum(args) -> int:
    cfg = load_config(args.config)
    _snapshot(args.run, cfg)
    run_datum(args.run, cfg, voxel=not args.full_res)
    return 0


def cmd_flatten(args) -> int:
    cfg = load_config(args.config)
    _snapshot(args.run, cfg)
    run_flatten(args.run, cfg, voxel=not args.full_res)
    return 0


def cmd_heightmap(args) -> int:
    cfg = load_config(args.config)
    _snapshot(args.run, cfg)
    run_heightmap(args.run, cfg, voxel=not args.full_res)
    return 0


def cmd_gui(args) -> int:
    """Launch the Streamlit app. Streamlit needs a script path, not a module."""
    import subprocess
    from importlib.util import find_spec

    if find_spec("streamlit") is None:
        print("error: streamlit is not installed. Install it with:\n"
              "  pip install 'wakepipe[gui]'", file=sys.stderr)
        return 1
    script = Path(__file__).resolve().parent / "gui_app.py"
    cmd = [sys.executable, "-m", "streamlit", "run", str(script),
           "--server.port", str(args.port)]
    if args.no_browser:
        cmd += ["--server.headless", "true"]
    return subprocess.call(cmd)


def cmd_metrics(args) -> int:
    cfg = load_config(args.config)
    _snapshot(args.run, cfg)
    run_metrics(args.run, cfg)
    return 0


def cmd_report(args) -> int:
    from .report import build_report
    cfg = load_config(args.config)
    _snapshot(args.run, cfg)
    out = build_report(args.run, cfg, args.out)
    print(f"[report] wrote {out}")
    return 0


def cmd_synth(args) -> int:
    """DEV tool: generate a synthetic capture for unit-test scaffolding.

    The synthetic wake is not a reference: the two real captures (the
    2026-08-26 wake, the calm-water negative control) are the controls.
    """
    import runpy

    script = (Path(__file__).resolve().parents[2] / "scripts"
              / "make_synthetic_run.py")
    if not script.exists():
        print("error: scripts/make_synthetic_run.py not found -- the synth "
              "generator ships with the repo checkout, not the package",
              file=sys.stderr)
        return 1
    argv = [str(script), "--out", str(args.out), "--frames", str(args.frames)]
    if args.flat:
        argv.append("--flat")
    old = sys.argv
    try:
        sys.argv = argv
        runpy.run_path(str(script), run_name="__main__")
    finally:
        sys.argv = old
    return 0


def cmd_plot(args) -> int:
    from .viz import plot_run
    out = plot_run(args.run, args.out)
    print(f"[plot] wrote {out}")
    return 0


def cmd_view(args) -> int:
    from .viz import view_open3d
    view_open3d(args.run, args.frame, mode=args.mode)
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="wakepipe",
                                 description="Stereo wake post-processing pipeline")
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("inspect", help="report a point-cloud file's schema")
    p.add_argument("input", type=Path)
    p.set_defaults(func=cmd_inspect)

    p = sub.add_parser("convert", help="stream a .xyz export into a frame store")
    p.add_argument("input", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--voxel", type=float, default=None,
                   help="voxel size (m) for the downsampled store; 0 disables")
    p.add_argument("--max-frames", type=int, default=None,
                   help="stop after N frames (for a quick slice)")
    p.add_argument("--log-every", type=int, default=10)
    _add_common(p)
    p.set_defaults(func=cmd_convert)

    p = sub.add_parser("datum", help="fit the water plane per frame")
    p.add_argument("run", type=Path)
    p.add_argument("--full-res", action="store_true",
                   help="fit on the full-res store instead of the voxel store")
    _add_common(p)
    p.set_defaults(func=cmd_datum)

    p = sub.add_parser("flatten",
                       help="fit the optional calibration correction "
                            "(no-op unless flatten.enabled)")
    p.add_argument("run", type=Path)
    p.add_argument("--full-res", action="store_true",
                   help="fit on the full-res store instead of the voxel store")
    _add_common(p)
    p.set_defaults(func=cmd_flatten)

    p = sub.add_parser("heightmap", help="rasterise and temporally average")
    p.add_argument("run", type=Path)
    p.add_argument("--full-res", action="store_true")
    _add_common(p)
    p.set_defaults(func=cmd_heightmap)

    p = sub.add_parser("gui", help="launch the Streamlit app")
    p.add_argument("--port", type=int, default=8501)
    p.add_argument("--no-browser", action="store_true")
    p.set_defaults(func=cmd_gui)

    p = sub.add_parser("metrics", help="compute wave metrics for a run")
    p.add_argument("run", type=Path)
    _add_common(p)
    p.set_defaults(func=cmd_metrics)

    p = sub.add_parser("report", help="single-page run report")
    p.add_argument("run", type=Path)
    p.add_argument("--out", type=Path, default=None)
    _add_common(p)
    p.set_defaults(func=cmd_report)

    p = sub.add_parser("synth",
                       help="[dev] generate a synthetic capture "
                            "(test scaffolding, not a reference)")
    p.add_argument("--out", type=Path,
                   default=Path("data/raw/synthetic_wake.xyz"))
    p.add_argument("--frames", type=int, default=12)
    p.add_argument("--flat", action="store_true")
    p.set_defaults(func=cmd_synth)

    p = sub.add_parser("plot", help="2D overview figure for a run")
    p.add_argument("run", type=Path)
    p.add_argument("--out", type=Path, default=None)
    _add_common(p)
    p.set_defaults(func=cmd_plot)

    p = sub.add_parser("view", help="interactive Open3D view of one frame")
    p.add_argument("run", type=Path)
    p.add_argument("--frame", type=int, default=None)
    p.add_argument("--mode", choices=("raw", "inliers", "datum"), default="datum")
    _add_common(p)
    p.set_defaults(func=cmd_view)

    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
