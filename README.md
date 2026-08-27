# wakepipe

Post-processing pipeline for stereo-vision wake measurement. Ingests ZED 2i
point-cloud exports, establishes a still-water datum, builds heightmaps, and
extracts quantitative wave metrics for correlation against rider ratings.

---

## ⚠ Coordinate convention — read before adding a new export

**The streamed ZED export uses the IMAGE convention: X right, Y *DOWN*, Z
forward.** The SDK's single-frame point-cloud save is different on every axis:
RIGHT_HANDED_Y_UP (X right, Y **up**, camera looking down **−Z**) and
**metres**, not millimetres — see `configs/zed_single_frame.yaml`.

Up is therefore `-y` for the streamed export, which is why `capture.up_axis`
accepts a sign. This was
established empirically from the example capture (see
[Findings](#findings-from-the-example-capture)) and it is easy to regress:
getting the sign backwards silently swaps **crests for troughs**, and every
downstream metric still looks plausible.

Two protections are in place, and both should be kept:

1. **The datum derives its own orientation from geometry.** `datum._orient`
   flips the fitted plane so the camera origin sits on the positive side —
   a boat-mounted camera is always above the water. `capture.up_axis` is only a
   cross-check (reported as `tilt_deg`), never the source of truth. A new export
   with a different handedness will therefore still produce correct signs.
2. **`test_datum.py::test_normal_points_up_not_down`** asserts the camera sits
   at `+camera_height` above the datum and that the up normal opposes raw `+Y`.

Related: `lateral` is **boat-starboard-positive**, and its sign depends on
`capture.camera_facing`: `cross(forward, up-normal)` gives CAMERA-RIGHT, which
is starboard only for a forward-facing camera. The wake mount looks **aft**,
so starboard is camera-LEFT and the axis is negated (facing `aft`, the
default). Every report before 2026-08-26 evening printed a mirrored
"starboard +" label for this reason. The fitted lateral axis is persisted per
frame in datum.parquet so rebuilds cannot re-derive the sign wrongly.

---

## Quickstart

### Install

Requires Python 3.11+. Use a **uv-managed CPython, not Homebrew's Python**
(see the note below).

```bash
brew install uv                       # once
uv python install 3.12                # once
uv venv .venv --python 3.12 --seed    # --seed provides pip inside the venv
.venv/bin/pip install -e ".[dev,viz,gui]"
```

Verify the install:

```bash
.venv/bin/wakepipe --help
```

> **Why not Homebrew Python:** Homebrew's `python@3.12` (observed on
> 3.12.13/3.12.13_4) can stop processing site-packages `.pth` files in a venv
> — first intermittently, then entirely after a `brew` upgrade rewrites the
> Cellar path the venv symlinks into. That silently breaks `import wakepipe`
> for editable installs: on 2026-08-12 the old venv failed 20/20 fresh-shell
> imports, ignoring both the `__editable__….pth` pip writes *and* the
> plainly-named `wakepipe-src.pth` workaround previously documented here.
> A uv-managed interpreter processes `.pth` files normally and lives outside
> Homebrew's Cellar, so `brew upgrade` cannot break the venv. Verified
> 2026-08-12: 20/20 fresh-shell imports, 8/8 CLI launches, 3/3 GUI launches.
> The test suite is immune either way (`pythonpath = ["src"]` in pyproject).

### GUI

```bash
source .venv/bin/activate   # or call .venv/bin/wakepipe directly
wakepipe gui
```

Opens a local Streamlit app at <http://localhost:8501> with four tabs:

- **New Run** — point it at a `.xyz` on disk (a path, not an upload: these files
  are tens of GB), name the run, pick a base config from `configs/` and edit the
  key fields (fps, grid cell size, datum ROI). One button runs
  convert → datum → heightmap → metrics → report, showing per-stage status,
  elapsed time and streamed log output. If the run directory already holds a
  frame store it offers to skip convert. A stage failure stops the run and is
  shown as failed — never left looking complete.
- **Runs** — every run under `data/processed/`, with status, wave detected,
  confidence and headline metrics. Select one for the report figure, the full
  metric table, per-section metrics, datum diagnostics and the config that
  produced it.
- **Inspect** — a 3D Plotly view of any converted run with a frame player
  (slider, prev/next, ~2 fps play) so you can see exactly what the pipeline is
  processing. Point-cloud mode shows the datum-corrected voxel store (capped at
  150k displayed points, count shown; full-res frames are never loaded);
  surface mode shows the per-frame or mean heightmap with dropout cells as
  holes, never interpolated. Toggles overlay the fitted water plane and the
  RANSAC datum inliers. Under the player, a per-frame diagnostics strip
  (residual RMS, inlier fraction, camera height) marks flagged frames in red,
  shades the frames the current mean heightmap consumed, and jumps the player
  on click. An averaging-window selector writes `temporal.frame_start` /
  `frame_end` into the run's config and re-runs heightmap → metrics → report
  on that window; the report records the window used.
- **Compare** — two runs side by side: heightmaps on a shared colour scale,
  overlaid centreline and face cross-sections, and a metric delta table. A run
  with `has_wave=False` is shown but visibly flagged.

Stages run in a separate process, so the UI stays responsive and closing the
browser tab does not stop a run in progress. `streamlit run app.py` is
equivalent to `wakepipe gui`.

### CLI

The same pipeline, one stage per command (with the venv activated, as above):

```bash
wakepipe inspect   data/raw/capture.xyz
wakepipe convert   data/raw/capture.xyz --out data/processed/run01 -c configs/mine.yaml
wakepipe datum     data/processed/run01 -c configs/mine.yaml
wakepipe flatten   data/processed/run01 -c configs/mine.yaml   # no-op unless flatten.enabled
wakepipe heightmap data/processed/run01 -c configs/mine.yaml
wakepipe metrics   data/processed/run01 -c configs/mine.yaml
wakepipe report    data/processed/run01 -c configs/mine.yaml
```

Useful extras: `--max-frames N` on convert for a quick slice, `--full-res` on
datum/heightmap to use the full-resolution store, `wakepipe view <run>` for an
interactive Open3D cloud, and `wakepipe plot <run>` for the 2D overview figure.

### Reference run — the 2026-08-26 single-frame capture

The pipeline's positive control is a real capture: the calibration-corrected
single ZED SDK frame from the Yamaha 255X (surfing the starboard side).

```bash
wakepipe convert data/raw/zed_single_2026-08-26.xyz --out data/processed/zed_single_2026-08-26_flat -c configs/zed_single_frame.yaml
wakepipe datum data/processed/zed_single_2026-08-26_flat -c configs/zed_single_frame.yaml
wakepipe flatten data/processed/zed_single_2026-08-26_flat -c configs/zed_single_frame.yaml
wakepipe heightmap data/processed/zed_single_2026-08-26_flat -c configs/zed_single_frame.yaml
wakepipe metrics data/processed/zed_single_2026-08-26_flat -c configs/zed_single_frame.yaml
wakepipe report data/processed/zed_single_2026-08-26_flat -c configs/zed_single_frame.yaml
```

The controls are the two REAL captures: this wake must read
`has_wave = True` and the calm-water capture `False`
(`tests/test_metrics.py::test_real_wave_guard` / `test_calm_water_guard`,
both running on committed heightmap fixtures). A synthetic wake generator
remains as unit-test scaffolding only — `wakepipe synth` (dev).

---

## Status

| Task | State |
|---|---|
| 0 — Data inspection | done |
| 1 — Ingestion & storage | done |
| 2 — Water-plane datum (RANSAC) | done |
| 3 — Heightmap & temporal averaging | done |
| 4 — Wave metrics | done, validated against synthetic ground truth |
| 5 — Visualisation & report | done |
| GUI (Streamlit) | done |

All stages are validated by the test suite (157 tests, ~30 s, no large file
needed). The controls are the two real captures — the 2026-08-26 wake (must
read True) and the calm-water capture (must read False), both committed as
heightmap fixtures; synthetic wakes remain as unit-test scaffolding.

**Foam/pocket metrics require RGB**, which the current example export lacks.
The code path is complete and tested against synthetic colour; it activates
automatically when an XYZRGB export is supplied.

## Layout

```
src/wakepipe/
  config.py          YAML config, signed axis specs, unit handling
  xyz_reader.py      streaming CSV/.xyz ingest, schema sniffing, optional RGB
  store.py           per-frame store, manifest, voxel downsampling
  datum.py           Task 2 — RANSAC water plane, boat frame, diagnostics
  flatten.py         optional calibration correction (per-image-column ramp)
  raster.py          Task 3 — heightmap, temporal mean/variance, inpainting
  metrics.py         Task 4 — crest, steepness, crest line, pocket, cleanliness
  report.py          Task 5 — single-page run report
  pipeline.py        stage drivers over a converted store
  runstate.py        per-run state file: status, timings, config snapshot
  runner.py          sequential stage execution in its own process
  gui_app.py         Streamlit app (New Run / Runs / Inspect / Compare)
  gui_inspect.py     Inspect tab: 3D frame player, diagnostics strip, window
  viz.py             2D overview figure, Open3D viewer
  cli.py             `wakepipe` entry point
  synth.py           simple analytic surface (pipeline plumbing tests)
  synth_wake.py      parameterised wake shapes + independent ground truth
app.py               `streamlit run app.py` entry point
tests/               pytest suite, synthetic data only
configs/             default.yaml, test_capture.yaml, synthetic.yaml
scripts/             inspection utilities, synthetic run generator
data/raw/            gitignored — large exports
data/processed/      gitignored — converted stores
reports/             gitignored — generated figures
```

## Pipeline stages in detail

### 1. Convert

Streams the file in blocks — nothing loads the whole export — converts source
units to metres, and writes:

Both ZED export shapes are accepted: the streamed `Frame,X,Y,Z` CSV (split
into frames wherever the id changes) and the SDK's single-frame save (leading
`#` comment lines, one space-delimited block, no frame column — ingested as
exactly one frame with id 0, and never judged truncated against a median made
of itself).

```
data/processed/run01/
  full/frame_000000.npz     xyz float32 (N,3) [+ rgb uint8 (N,3)]
  voxel/frame_000000.npz    voxel-downsampled companion store
  manifest.parquet          per-frame: id, point count, path, ok, reason
  manifest.json             schema, units, throughput, projected full-file time
```

Later stages default to the voxel store and take `--full-res` for the full one.
`--max-frames N` converts a slice and still projects a full-file time.

**Truncated frames.** A frame cut short mid-write can still clear an absolute
point-count floor — the example capture's frame 396 holds 776k points against a
1.58M median. Frames below `convert.min_points_fraction` of the capture median
are marked `ok=false` with the reason recorded, and skipped downstream. They are
flagged in the manifest, never silently dropped.

### 2. Datum

Two-pass per-frame RANSAC. Pass 1 fits everything, only to establish the frame
needed to evaluate the ROI; pass 2 refits on the **undisturbed flanks only**
(`datum.roi.lateral_exclude` masks the central wake out), so wake energy cannot
tilt the datum. Points then become `(lateral, forward, height)` with height=0 at
still water — removing boat pitch and roll without an IMU.

Writes `datum.parquet` with inlier fraction, residual RMS, camera height, tilt
and flags per frame. Frames failing `datum.quality`, or whose normal deviates
from the sequence median, are flagged and skipped.

Stereo depth error grows quadratically with range and can bow the far field
into a bowl; `datum.roi.range_max` caps the slant range of the fit points so a
plane is never fit across that bowl. Every frame's row records the region the
plane was actually fit to (`fit_region`), and the report displays it — a datum
is never presented without saying which water defined it.

### 2b. Flatten (optional calibration correction)

Off by default (`flatten.enabled`). Fits the stereo signature found on the
2026-08-26 single-frame capture — a per-image-column elevation-angle error,
`h_err = theta(u) × range`, with `theta(u)` a low-order polynomial in the
image azimuth — on water that should be flat (outside a configurable wake
box, inside a forward band, Huber-robust so the wake and dropouts cannot pull
the fit), then subtracts it from every point, wake included.

Use it only when a capture shows that signature: flat water on one side of the
image, a smooth range-proportional lift toward the other image edge (see
`docs/findings/2026-08-26-single-frame.md`). **The output is a corrected
estimate, not a raw measurement**: every downstream artefact carries a
`calibration_corrected` flag, the report banners it, and flatten.json records
the fitted `theta(u)`, the fit region, and the flat-water residual RMS before
and after. The proper fix remains recalibrating the camera; this stage exists
so an already-taken capture is not a dead end. It deliberately does not model
the far-range bowl beyond `flatten.fit_region.fwd_max` (default 18 m).

### 3. Heightmap

Per-cell **median** height (robust to stereo speckle) on a regular boat-frame
grid, with per-cell counts, averaged over `temporal.window_frames` into a mean
heightmap plus a per-cell temporal variance map — the cleanliness input.

Cells with no returns stay **NaN**. A glassy face drops out of the stereo match,
and filling those holes silently would fabricate exactly the surface being
measured. `raster.inpaint()` exists for visualisation and tags every filled cell
in an `inpainted` mask; `compute_metrics` raises `InpaintedDataError` if handed
one.

### 4. Metrics

Writes `metrics.csv` (one row per lateral cross-section) and `metrics.json`
(run summary). Per section: crest height (trough-to-crest), crest and trough
position, the transom-bounded trough depth and downrange position, face
height (crest minus that trough), face steepness (face height over the
horizontal trough→crest run; the old max-gradient measure survives as
`steepness_datum`), prominence, valid fraction, and a reason when a section
is rejected. Run summary adds wavelength, usable width, crest-line curvature
and angle, cleanliness, pocket length and foam fraction.

With `capture.surf_side` set, crest statistics are also reported **per side**
(surf vs non-surf, with ratios), and two provisional **curl indicators** are
computed per side — the max local face slope from the sections, and the
fraction of near-crest cells in the raw voxel store whose heights split into
two clusters (lip over face, `metrics.curl.*` thresholds). Both flag
`possible_curl(side)` but never gate. With `capture.transom_offset_m` set,
downrange distances are also printed as "aft of transom" and the heightmap
gets a transom line. Cleanliness and foam become per-side when the data allow
(multi-frame / RGB); a single frame cannot measure them.

Four detection subtleties, each found by the synthetic suite or the negative control:

- **A wake is a periodic train.** Sections follow one ridge outward from an
  anchor rather than each taking its own argmax; otherwise an off-centre section
  where the envelope has decayed locks onto a *neighbouring period's* crest and
  corrupts the crest line. The anchor is the first crest astern that clears the
  prominence threshold and both window edges — not the marginally highest, which
  landed on a second crest clipped by the far edge and halved the measured
  curvature.
- **Face steepness is reported where the wave actually is** (sections within
  `steepness_core_fraction` of the peak). The max over ~40 noisy per-section
  estimates is biased high — it read 0.61 against 0.52 truth.
- **Slope is only trusted on real cells.** The difference stencil must sit on
  cells that held points, so a gap spanned by smoothing cannot masquerade as a
  steep face.
- **A crest on the search-window edge is not a crest.** A surface still rising
  when `face_region` ends (the single-frame ZED capture bows upward with
  range) puts the per-section argmax on the window's far edge in every
  section — and such a line reads `crest_line_step = 0`, sailing through the
  coherence gate below. Above `metrics.max_edge_pinned_fraction` of
  edge-pinned sections, no wave is reported
  (`crest_line_pinned_at_window_edge`).
- **A wave needs a smooth crest line — smoothness, not step size.** Prominence
  alone is not enough: on the real calm-water capture 16 of 49 sections crossed
  the 8 cm threshold while the crest wandered 3.1 → 6.6 m. But a real wake
  crest is a V/horseshoe, so its raw downrange step between sections is the
  V's angle, not noise (the 2026-08-26 wake steps 0.20 m per section as
  smoothly as calm water steps 0.31 m randomly). The gate therefore fits the
  detections with a quadratic AND a symmetric V (whichever fits better) and
  requires: residual RMS within tolerance, at least
  `metrics.crest_min_sections_fraction` of sections detected, and residuals
  that flip sign like noise around a good fit instead of wandering (longest
  same-sign run ≤ `metrics.crest_sign_run_max`, sub-cell residuals ignored).
  The RMS tolerance is **window-aware**: `metrics.crest_fit_rms_max` (0.15 m)
  for temporally averaged windows, `metrics.crest_fit_rms_max_single_frame`
  (0.25 m) when the window is one frame — single-frame surface texture is
  exactly what the average removes, and the 1-frame confidence cap already
  marks such runs. Reference numbers: calm water reads 0.51 m fit RMS at 33 %
  of sections (2× even the single-frame gate); the 2026-08-26 wake reads
  0.16 m at 100 %; a synthetic wake 0.04 m.
  `tests/test_metrics.py::test_calm_water_guard` runs the gates against a
  committed fixture of the real 396-frame calm capture and goes red if either
  tolerance ever drifts within 2× of calm water. The raw step
  is still reported (`crest_step_median`) but no longer gates. The fitted
  model also yields `crest_angle_deg` — the V's half-angle from the track —
  and metrics on a curved crest are measured along the crest's local normal
  (face steepness, wavelength) and along the crest curve (pocket length), not
  along the downrange axis.

**Gate audit.** Every check that can flip `has_wave` or degrade confidence is
evaluated up front and recorded in `metrics.json` under `gates` — name,
measured value, threshold, pass/fail and the config key that controls it —
and rendered as a table on the report. `has_wave` is decided once, from the
whole audit, and every failed gate is flagged (not just the first), so a
threshold can always be judged against both real reference captures at once.

**Scorecard.** `configs/default.yaml`'s `scorecard` section holds a display
name and target band per metric, seeded around the 2026-08-26 surf-side
reference wave (user: essentially the boat's best) — recalibrate from rider
ratings. The report and the GUI Runs view render each metric against its
band; absent metrics show "not measured", never fail. No overall grade yet —
that comes from the rider-rating matrix.

**Measurement confidence.** Every run reports `measurement_confidence`
(`high` / `medium` / `low` / `none`) plus explicit flags — it describes **how
much to trust the numbers**, not how good the wave is, and is always printed
with its reason (e.g. "low — 1-frame window, calibration corrected"). Two
structural caps sit above the flag-based level and are stated on the report
next to the value: a **1-frame window can never exceed `low`** (no temporal
evidence), and a **`calibration_corrected` run can never exceed `medium`**
(heights include a fitted error model). The binding rule is recorded in
`confidence_cap`.
Calm water yields `has_wave=False`, `confidence=none`, NaN metrics and a
`no_wave_detected` flag — never a number invented from the noise floor. Missing
RGB yields NaN pocket/foam with `no_rgb_pocket_and_foam_unavailable`, and
degrades confidence to `low` without touching the geometry metrics.

### 5. Report

`wakepipe report <run>` renders a single page: mean heightmap with the detected
crest and trough lines, metric table with confidence and flags, cross-sections,
crest-line profile with its quadratic fit, temporal variance map, foam map (or
cell-coverage map when RGB is absent), and plane-fit diagnostics. Cells with no
data are drawn in grey on every map panel so a dropout can never be mistaken for
a measurement.

## Measurement resolution

Achieved on the synthetic shape suite (`tests/test_metrics.py`), comparing the
pipeline output against `synth_wake.ground_truth`, which evaluates the analytic
surface directly and never calls `metrics` — so the comparison is not circular.
**These are the smallest real wave differences the system can resolve.**

| Metric | Worst error observed | Test tolerance |
|---|---|---|
| Crest height | 5 mm | ±20 mm |
| Face steepness | 5.6 % | ±10 % |
| Wavelength | 0.35 m (4.4 %) | ±8 % |
| Usable width | 0.30 m | ±0.50 m |
| Crest-line curvature | 0.0063 m⁻¹ | ±0.015 m⁻¹ |
| Crest position (downrange) | 0.13 m | ±0.30 m |
| Pocket length | 0.25 m | ±0.40 m |
| Foam fraction on face | 0.025 | ±0.06 |

Measured across five shapes: baseline, big/steep, small/rampy, curved crest, and
narrow pocket. Wavelength and usable width are quantised by grid cell size
(5 cm) and section spacing (25 cm) respectively; both errors are one to two
steps of that quantisation.

Under heavy dropout (95 % point loss on the steep face) crest height holds to
±50 mm and steepness to ±20 %.

## Configuration

`configs/default.yaml` documents every knob; a per-capture config states only
overrides and is merged over the defaults.

**Frame rate.** The `.xyz` export carries **no timestamps**, so fps cannot be
inferred. `temporal.window_frames` works without it; `temporal.window_seconds`
raises a clear error unless `capture.fps` is set.

## Testing

```bash
.venv/bin/python -m pytest -q
```

157 tests, ~30 s, no large file required. `wakepipe.synth_wake` generates
parameterised wake surfaces — crest height, wavelength, face steepness,
crest-line curvature, width, pocket/whitewash with synthetic RGB — in the same
camera convention as the real export, with range-dependent stereo noise and
slope-dependent dropout on the steep face. Every generator returns its ground
truth.

To generate a full synthetic run through the real ingest path (dev
scaffolding only — `wakepipe synth` wraps the same script):

```bash
python scripts/make_synthetic_run.py --out data/raw/synthetic_wake.xyz --frames 12
wakepipe convert data/raw/synthetic_wake.xyz --out data/processed/synth_wake -c configs/synthetic.yaml
wakepipe datum data/processed/synth_wake -c configs/synthetic.yaml
wakepipe heightmap data/processed/synth_wake -c configs/synthetic.yaml
wakepipe metrics data/processed/synth_wake -c configs/synthetic.yaml
wakepipe report data/processed/synth_wake -c configs/synthetic.yaml
```

## Findings from the example capture

`test.xyz` — 35.87 GB, header `Frame,X,Y,Z`, comma-delimited, millimetres.

- **397 frames** (ids 0–396), contiguous and byte-ordered, ~1.58 M points/frame,
  **626,382,756 points** total, ~90 MB/frame.
- **No RGB** — foam segmentation, pocket length and foam fraction are
  unavailable from this export.
- **No timestamps**, so no fps.
- Invalid points already stripped by the export (no NaN/inf).
- Range hard-clips at the 20 m ZED limit. Density falls from ~67,000 pts/m² at
  1–3 m to ~108 pts/m² at 10–20 m; 76 % of every frame lies within 3 m.
- Camera **1.03 m above the water**, pitched down ~25.5°, stable across all
  frames — lower than a typical wake-tower mount (2.2–2.7 m).
- Plane-fit residual RMS **15–17 mm**, matching the expected 1–2 cm at ZED 2i
  range.
- **The capture contains no wake.** Across 40 frames spanning the sequence the
  p1–p99 height spread in the 2–12 m working ROI averages 228 mm and never
  exceeds 346 mm, against an expected crest height of 0.3–1.0 m. This is calm
  water with ~5–10 cm ripples — a calm-water test recording, confirmed as such.
- Frame 396 is truncated (775,900 points) and is excluded automatically.

It now serves as the pipeline's **negative control**. Run end-to-end
(`data/processed/full_capture`, 150-frame window) it reports:

```
wave detected: False (confidence none)
flags: incoherent_crest_line(step=0.37m)
sections detected: 16/49
cleanliness   38.0 mm temporal std
```

Every geometric metric is absent rather than invented, while datum quality
stays healthy across all 396 usable frames: residual RMS 16.4 mm median,
camera height 1.008 m with 25 mm spread, 0 frames flagged. The paired reports
are `reports/full_capture_report.png` (calm water, no wave) and
`reports/synth_wake_report.png` (synthetic wake, all metrics recovered).

### Findings from the 2026-08-26 single-frame capture

`data/raw/zed_single_2026-08-26.xyz` — 69 MB, one ZED SDK frame, 2,302,790
points, metres, RIGHT_HANDED_Y_UP, no RGB, camera pitched down ~45°. Run
end-to-end with `configs/zed_single_frame.yaml` into
`data/processed/zed_single_2026-08-26`.

- Datum fit to the near-field flanks only (3≤|lat|≤6 m, fwd 1–5 m, range≤8 m):
  camera **2.363 m** above water, inlier RMS **11.5 mm**, inlier fraction 0.50.
  The port flank is planar to ±13 cm out to 18 m downrange — real still water.
- Relative to that datum the whole starboard side is elevated (+0.5 → +1.7 m,
  growing with range) and the elevation **persists undecayed to 26 m
  downrange**, which wake geometry would not do. This looks like a one-sided
  stereo calibration/rectification error, with a genuine ~±0.3 m transverse
  near-field feature superimposed near the centreline. **Treat as a camera
  calibration issue** until a multi-frame capture can separate the two.
- The pipeline reports `has_wave=False`, `confidence=none`,
  `incoherent_crest_line(step=0.15m)`: all 33 sections detect a crest
  (0.28–0.95 m, horseshoe-shaped line peaking at fwd ≈ 4.8 m) but the line's
  drift per section step sits just above the coherence gate. No metric was
  invented from it. Report: `reports/zed_single_2026-08-26_report.png`.

### Measured throughput

Full 33 GB file: **397 frames in 4.6 min at 129 MB/s** (2.26 M points/s). Datum
fit ~300 ms/frame on the 2 cm voxel store; rasterisation ~13 ms/frame. Store
cost ~18 MB/frame full-res and ~3 MB/frame voxelised (~7 GB / ~1.2 GB for the
whole capture).

## Git workflow

Development happens on `dev`. `main` is only updated by an explicit,
user-approved merge once a stage is verified. Nothing is pushed to the remote
without asking.
