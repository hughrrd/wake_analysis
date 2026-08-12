# wakepipe

Post-processing pipeline for stereo-vision wake measurement. Ingests ZED 2i
point-cloud exports, establishes a still-water datum, builds heightmaps, and
(once a wake capture exists) extracts quantitative wave metrics for correlation
against rider ratings.

## Status

| Task | State |
|---|---|
| 0 — Data inspection | done, see [Findings](#findings-from-the-example-capture) |
| 1 — Ingestion & storage | done |
| 2 — Water-plane datum (RANSAC) | done |
| 3 — Heightmap & temporal averaging | done |
| 4 — Wave metrics | not started (blocked: see below) |
| 5 — Visualisation & report | 2D overview + Open3D viewer done; run report not started |

Tasks 1–3 are validated by a synthetic-wake test suite (38 tests, no large file
required) and have been run end-to-end on a slice of the real capture.

## Layout

```
src/wakepipe/        package
  config.py          YAML config loading, axis/unit handling
  xyz_reader.py      streaming CSV/.xyz ingest, schema sniffing
  store.py           per-frame store, manifest, voxel downsampling
  datum.py           Task 2 — RANSAC water plane, boat frame, diagnostics
  raster.py          Task 3 — heightmap, temporal mean/variance, inpainting
  pipeline.py        stage drivers over a converted store
  viz.py             2D overview figure, Open3D viewer
  cli.py             `wakepipe` entry point
  synth.py           analytic wake generator (test data)
tests/               pytest suite, synthetic data only
configs/             default.yaml + per-capture configs
scripts/             one-off inspection utilities
data/raw/            gitignored — large exports live here
data/processed/      gitignored — converted stores
reports/             gitignored (except .gitkeep) — generated figures
```

`data/`, `reports/`, `*.xyz`, `*.npz` and virtualenvs are gitignored. The 33 GB
example export must never be staged.

## Install

Requires Python 3.11+.

```bash
python3.12 -m venv .venv && .venv/bin/pip install -e ".[dev,viz]"
```

## Pipeline stages

### 0. Inspect

```bash
wakepipe inspect data/raw/test.xyz
```

Reports delimiter, columns, frame column, and whether RGB is present. For deeper
structural probing of a multi-GB file without reading it whole:

```bash
python scripts/inspect_xyz.py data/raw/test.xyz --probes 24
python scripts/probe_frame.py data/raw/test.xyz --frame 200
```

`probe_frame.py` binary-searches a frame by byte offset — the export is ordered
by frame, so any single frame is reachable in ~2 s without a full scan.

### 1. Convert

```bash
wakepipe convert data/raw/test.xyz --out data/processed/run01 -c configs/test_capture.yaml
```

Streams the file in blocks (never loads it whole), converts source units to
meters, and writes:

```
data/processed/run01/
  full/frame_000000.npz     xyz float32 (N,3) [+ rgb uint8 (N,3)]
  voxel/frame_000000.npz    voxel-downsampled companion store
  manifest.parquet          per-frame: id, point count, path, ok, reason
  manifest.json             schema, units, throughput, projected full-file time
```

Both stores are kept: later stages default to the voxel store for iteration
speed and take `--full-res` to use the full-resolution one. Frames below
`convert.min_points_per_frame` are recorded with `ok=false` rather than dropped
silently — the example capture's final frame is truncated mid-write.

`--max-frames N` converts a slice and still reports a projected full-file time.

### 2. Datum

```bash
wakepipe datum data/processed/run01 -c configs/test_capture.yaml
```

Two-pass per-frame RANSAC. Pass 1 fits everything, only to establish the frame
needed to evaluate the ROI; pass 2 refits on the **undisturbed flanks only**
(`datum.roi.lateral_exclude` masks the central wake out, `lateral_max` /
`forward_min` / `forward_max` bound the rest), so wake energy cannot tilt the
datum. Points are then expressed as `(lateral, forward, height)` with height=0
at still water, which removes boat pitch and roll without an IMU.

The normal's sign is resolved by requiring the **camera to be above the water**,
not by trusting an axis convention — see [Axis convention](#axis-convention).

Writes `datum.parquet`: inlier fraction, residual RMS, camera height, tilt, and
flags per frame. Frames failing `datum.quality` thresholds, or whose normal
deviates from the sequence median, are flagged and skipped downstream.

### 3. Heightmap

```bash
wakepipe heightmap data/processed/run01 -c configs/test_capture.yaml
```

Rasterises each frame to a regular boat-frame grid using **per-cell median**
height (robust to stereo speckle), carries per-cell point counts, then averages
over `temporal.window_frames` to produce a mean heightmap plus a per-cell
temporal variance map — the cleanliness metric input.

Cells with no returns stay **NaN**. A glassy, low-texture wave face drops out of
the stereo match, and filling those holes silently would fabricate exactly the
surface being measured. `raster.inpaint()` exists for visualisation and tags
every filled cell in an `inpainted` mask so no metric can consume one.

### 5. Visualise

```bash
wakepipe plot data/processed/run01                     # 2D overview -> reports/
wakepipe view data/processed/run01 --mode datum        # interactive Open3D
wakepipe view data/processed/run01 --mode inliers      # plane-fit inliers
wakepipe view data/processed/run01 --mode raw
```

## Configuration

`configs/default.yaml` documents every knob; a per-capture config need only
state overrides and is merged over the defaults. Key sections: `capture` (fps,
units, axes), `convert` (voxel size, block size), `datum` (RANSAC params, ROI
mask, quality gates), `raster` (cell size, bounds), `temporal` (window).

### Axis convention

The ZED export uses the **IMAGE** convention: **X right, Y DOWN, Z forward**.
Up is therefore `-y`, which is why `capture.up_axis` accepts a sign. Getting
this backwards silently swaps crests and troughs, so the datum derives the
up direction from geometry (the camera must sit above the water) and uses
`capture.up_axis` only as a sanity check.

### Frame rate

The `.xyz` export carries **no timestamps**, so fps cannot be inferred.
`temporal.window_frames` works without it; `temporal.window_seconds` raises a
clear error unless `capture.fps` is set.

## Testing

```bash
.venv/bin/python -m pytest -q
```

Tests run entirely on `wakepipe.synth`, an analytic wake generator that emits
points in the same camera convention as the real export (pitched-down camera,
Y-down, range-dependent stereo noise), so the datum stage is exercised rather
than bypassed. Every generator returns its ground truth, so tests assert
recovered plane normals, camera height, crest sign, and heightmap accuracy
against known values. No large file is needed and the suite runs in ~2 s.

## Findings from the example capture

`test.xyz` — 35.87 GB, header `Frame,X,Y,Z`, comma-delimited, millimetres.

- **397 frames** (ids 0–396), contiguous and byte-ordered, ~1.58 M points/frame,
  ~627 M points total, ~90 MB/frame.
- **No RGB.** Foam segmentation, pocket length and foam fraction (Task 4) are
  not possible from this export; they need an XYZRGB re-export.
- **No timestamps**, so no fps.
- Invalid points are already stripped by the export (no NaN/inf).
- Range hard-clips at the 20 m ZED limit. Density falls from ~67,000 pts/m² at
  1–3 m to ~108 pts/m² at 10–20 m; 76% of every frame lies within 3 m.
- Camera sits **1.03 m above the water**, pitched down ~25.5°, stable across all
  397 frames — lower than a typical wake-tower mount (2.2–2.7 m).
- Plane-fit residual RMS **15–17 mm**, matching the expected 1–2 cm at ZED 2i
  range.
- **The capture contains no wake.** Across 40 frames spanning the sequence, the
  p1–p99 height spread in the 2–12 m working ROI averages 228 mm and never
  exceeds 346 mm, against an expected crest height of 0.3–1.0 m. Longitudinal
  profiles show smooth drift, not crest/trough structure. This is calm water
  with ~5–10 cm ripples.
- The final frame (396) is truncated — 775,900 points against the ~1.58 M norm.

Tasks 4–5 can be built against this file but **cannot be validated** on it. The
metrics stage is therefore held until a capture containing an actual wake is
available.

### Measured throughput

On a 30-frame slice (46.8 M points): **73.9 MB/s**, 1.47 M points/s, projecting
to **~8 minutes** for the full 33 GB file. Datum fit runs at 337 ms/frame on the
2 cm voxel store; rasterisation is ~13 ms/frame. Store cost is ~18 MB/frame
full-res and ~3 MB/frame voxelised (~7 GB / ~1.2 GB for the whole capture).

## Git workflow

Development happens on `dev`. `main` is only updated by an explicit,
user-approved merge once a stage is verified. Nothing is pushed to the remote
without asking.
