"""Write a synthetic wake capture as a ZED-style .xyz, for end-to-end runs.

The output goes through the same `wakepipe convert` path as a real export, so a
synthetic report exercises the full pipeline rather than a shortcut.

Usage:
    python scripts/make_synthetic_run.py --out data/raw/synthetic_wake.xyz \
        --frames 12 --points 250000
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from wakepipe.synth_wake import WakeParams, ground_truth, wake_sequence


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("data/raw/synthetic_wake.xyz"))
    ap.add_argument("--frames", type=int, default=12)
    ap.add_argument("--points", type=int, default=250_000)
    ap.add_argument("--no-rgb", action="store_true")
    ap.add_argument("--flat", action="store_true",
                    help="still water instead of a wake")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    p = WakeParams(n_points=args.points, seed=args.seed)
    rgb = not args.no_rgb
    args.out.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    total = 0
    with open(args.out, "w") as fh:
        fh.write("Frame,X,Y,Z" + ("" if args.no_rgb else ",R,G,B") + "\n")
        for xyz, colours, _ in wake_sequence(args.frames, p, rgb=rgb,
                                             flat=args.flat):
            # Source files are millimetres, matching the real ZED export.
            block = pd.DataFrame({
                "Frame": np.full(len(xyz), _frame_counter(), dtype=np.int32),
                "X": xyz[:, 0] * 1000.0,
                "Y": xyz[:, 1] * 1000.0,
                "Z": xyz[:, 2] * 1000.0,
            })
            if colours is not None:
                block["R"], block["G"], block["B"] = (colours[:, 0], colours[:, 1],
                                                      colours[:, 2])
            block.to_csv(fh, header=False, index=False, float_format="%.4f")
            total += len(xyz)
            _frame_counter.value += 1

    elapsed = time.perf_counter() - t0
    size = args.out.stat().st_size
    truth = {} if args.flat else ground_truth(p)
    truth_path = args.out.with_suffix(".truth.json")
    with open(truth_path, "w") as fh:
        json.dump({"params": p.__dict__, "ground_truth": truth,
                   "frames": args.frames, "flat": args.flat}, fh, indent=2,
                  default=float)

    print(f"wrote {args.out}  ({size / 1e6:.1f} MB, {total:,} points, "
          f"{args.frames} frames) in {elapsed:.1f}s")
    print(f"ground truth -> {truth_path}")
    if truth:
        for k, v in truth.items():
            if isinstance(v, float):
                print(f"  {k:<28}{v:.4f}")


class _Counter:
    value = 0

    def __call__(self) -> int:
        return self.value


_frame_counter = _Counter()


if __name__ == "__main__":
    main()
