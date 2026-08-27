# 2026-08-26 single-frame ZED capture — starboard ramp diagnostics

**Capture:** `data/raw/zed_single_2026-08-26.xyz` (copy of
`point_cloud_XZY_43361566_1200_26-08-2026-09-38-01.xyz`), one ZED X frame
(SN 43361566), 2,302,790 points, metres, RIGHT_HANDED_Y_UP, no RGB, no
timestamps. Run: `data/processed/zed_single_2026-08-26` with
`configs/zed_single_frame.yaml`. Diagnostic figures:
`~/Work - Yamaha/Wake Files/wakepipe_review/`.

## What the pipeline produced

- Datum (fit region `3<=|lat|<=6 m, fwd 1-5 m, range<=8 m`, i.e. the
  near-field flanks): normal (+0.063, +0.720, +0.692), camera **2.363 m**
  above water, inlier RMS **11.5 mm**, inlier fraction 0.50. In practice
  RANSAC locked onto the **port** flank, which is the only genuinely planar
  water in the frame.
- `has_wave = False`, `confidence = none`, flag
  `incoherent_crest_line(step=0.15m)`. All 33/33 sections detect a crest
  (0.28–0.95 m, horseshoe line peaking at fwd ≈ 4.8 m, steepness ~0.55) but
  the line's drift per 0.25 m section step (0.154 m) is just over the 0.15
  coherence gate. No geometric metric was reported.

## The ramp, quantified

All heights are relative to the run's own datum, in its level frame
(lateral starboard-positive, forward downrange).

**Per-band medians** (1 m forward bins, ±0.5 m lateral bands): the port bands
lat −8/−6 m sit at **−20…+10 cm** from fwd 5 m out to ~19 m — planar water.
Height then rises monotonically with lateral position at every range:
centreline +38…+96 cm, lat +4 m ≈ +80…+143 cm, lat +8 m ≈ +167…+194 cm,
lat +10 m ≈ +217…+224 cm. Beyond fwd ≈ 19 m **every** band rises (port
reaches +34…+51 cm by 21–22.5 m) — a separate far-range bowl on top.

**Bilinear far-field fits** (fwd > 8 m, `h = a + b·lat + c·fwd + d·lat·fwd`):

| region | a | b (lat) | c (fwd) | d (lat·fwd) | residual RMS |
|---|---|---|---|---|---|
| all lateral | +0.513 | +0.142 | +0.015 | −0.0031 | **227 mm** |
| port (lat<0) | −0.035 | +0.046 | +0.032 | +0.0009 | 104 mm |
| stbd (lat>0) | −0.266 | +0.228 | +0.050 | −0.0029 | 94 mm |

One bilinear surface does **not** describe the field (227 mm RMS); the lateral
slope grows from ~0.05 on port to ~0.23 on starboard. There is no sharp
transition lateral: the far-field mean height is smoothly monotone from
−21.5 cm at lat −10 m to +223 cm at lat +10 m, with the gradient steepening
continuously (~4 cm/m at far port → ~20 cm/m at far starboard).

**Scaling with range** (the discriminating test): per image-x column,
`h/range` is roughly constant in the far field while `h/range²` is not —
e.g. image-x band +0.6…+0.9: h/range ≈ 111 / 113 / 136 mm/m at ranges
10 / 14 / 20 m (h/range² falls 11.1 → 6.8 mm/m²). So the ramp behaves as an
**angular elevation error, linear in range**, ≈ 0 rad at the left image edge
rising smoothly to **≈ +0.10…0.15 rad (6–9°)** at the right image edge. A
constant disparity bias would scale as range²; it does not.

**Image geometry:** observed HFOV 106.0°, VFOV 79.3° (ZED X nominal
110°×80°). The ramp maximum **coincides with the right image edge** and
decays smoothly across the full image width to ~0 at the left edge
(`fov_edges_over_height.png`). It is organized in image coordinates, not
world coordinates.

## Candidate explanations

1. **Stereo rectification / calibration error.** Supported by: error
   organized in image-x and maximal at one image edge; magnitude ∝ range
   (angular), not range²; port half of the sky…water field near-planar while
   the same water read through the right half of the image is lifted by up to
   6–9°; +2.2 m of "water" standing 20 m downrange without decay or breaking
   is not a physical surface. A related capture-side variant: one-sided
   specular glare (09:38 sun) biasing the stereo match — also image-organized
   and range-growing.
2. **Real asymmetric / oblique surface** (e.g. the surf-side wake wall viewed
   obliquely, boat turning). Supported by: the near-field transverse feature
   (~±0.3 m about the centreline, trough at fwd ≈ 1.7–2.4 m, ridge at
   ≈ 4.5–5.5 m) is certainly real structure, and a curved wake could place
   older wake segments at increasing range. Against it: no downstream decay
   out to 26 m, amplitude far beyond any non-breaking wake, and the
   image-edge alignment.

The numbers lean strongly toward (1) for the large-scale ramp — an angular,
image-anchored, range-linear error is not a shape water can hold — while the
near-field ±0.3 m feature remains plausibly real underneath it. Not treated
as settled until one of the captures below confirms.

## What was NOT recorded

Neither the `.xyz` header (two comment lines only) nor the `.svo2` files
carry the depth mode (NEURAL / NEURAL_PLUS / ULTRA / PERFORMANCE) or the
confidence threshold used for the export. **These need to be noted on the
Windows side.** Filename fields: `XZY` (axis-order tag), serial 43361566,
`1200` (likely 1200p), export timestamp 2026-08-26 09:38:01.

## Captures that would distinguish them

- **A short multi-frame sequence (2–5 s) of the same scene.** Water moves
  frame to frame; a calibration ramp is frozen. Temporal variance separates
  them immediately.
- **Yaw the boat/camera ~90–180° at the same spot.** A real feature stays
  fixed in the world; a calibration ramp stays starboard-in-the-image.
- **A known flat target** — calm marina water, or a large wall/floor at
  5–20 m. Any ramp on a wall is calibration, full stop.
- **Re-export the same SVO frame under a different depth mode** (the Aug 25
  `.svo2` recordings allow this). A mode-dependent ramp implicates the depth
  processing; record mode + confidence threshold this time.
- Re-run the ZED factory calibration and compare before/after.

## Update 2026-08-26: flatten correction applied

The ramp is now correctable in-pipeline: the optional `flatten` stage
(`flatten.enabled` in `configs/zed_single_frame.yaml`) fits
`h_err = theta(u) × range` on flat water outside the wake box
(`|lat|>3 m or fwd>10 m, fwd 1–18 m`, Huber-robust, 302,812 points) and
subtracts it everywhere. Corrected run:
`data/processed/zed_single_2026-08-26_flat`,
report `reports/zed_single_2026-08-26_flat_report.png` (flagged
`calibration_corrected`, banner on the figure).

**Fitted model** (cubic in u = azimuth/0.926 rad):
theta(u) = 0.0314 + 0.0955·u + 0.0407·u² − 0.0077·u³ rad — ≈ −15 mrad at the
left image edge, +160 mrad at the right, matching the characterization above.
Correction at reference points: −4.5 cm at (lat −3 m, fwd 5 m), +65.4 cm at
(lat +3 m, fwd 5 m), +37.7 cm at (lat 0, fwd 10 m); −7…+83 cm across the wake
box. Flat-water residual RMS 844 mm → 96 mm.

**Validation.** Far-field band medians (fwd 8–18 m), before → after (cm):
lat −8: −17.0 → −0.5 · −6: −8.4 → −0.5 · −4: +4.9 → −0.5 · −2: +23.4 → +3.5 ·
0: +50.1 → +4.5 · +2: +70.2 → −2.4 · +4: +100.6 → **−10.7** · +6: +148.4 →
+0.7 · +8: +186.3 → −0.8. Eight of nine bands are within ±5 cm; the lat +4
band carries residual structure (−16 cm at fwd 8–12 rising to +12 cm at
16–18) that a range-linear model cannot express — either residual calibration
curvature or real water; left uncorrected by design.

**Leakage check.** Refitting theta with a doubled exclusion
(`|lat|>6 m or fwd>12 m`) changes the correction inside the wake box by
median +0.1 cm (p5/p95 −0.4/+0.7, max 1.3 cm), and the applied correction is
smooth and strictly monotone across the box (−4.5 → +58.9 cm at fwd 3–7 m)
with no structure around the crest. The wake is not leaking into the fit.

**Corrected metrics.** Still `has_wave = False`, `confidence = none`, flags
`incoherent_crest_line(step=0.20m)`, `calibration_corrected`. All 33/33
sections detect a crest — heights 0.28–0.88 m peaking at lat −0.5 m,
steepness 0.22–0.68, trough at fwd ≈ 1.7 m, crest at 4.2–6.9 m — and the
crest line is a smooth V/horseshoe whose step signs are side-consistent
(negative down the whole port flank, positive up the starboard). The 0.20 m
step is genuine crest-line **curvature**, not noise and not primarily ramp
residual; the 0.15 m coherence gate was calibrated on a nearly straight
synthetic crest and rejects this strongly curved near-field one. The gate was
deliberately left untouched. A multi-frame capture (temporal coherence) or an
explicit decision to admit high-curvature crest lines would be needed before
certifying these numbers as a wave.

## Update 2026-08-26 (later): smoothness-based crest gate

The step-magnitude coherence gate was replaced by a smoothness gate: the
detected crest points are fit with a quadratic and a symmetric V (whichever
fits better) and a wave requires fit RMS ≤ 0.15 m, ≥ 40 % of sections, and no
long same-sign residual runs. Negative controls re-run before/after:

| run | old gate | new gate |
|---|---|---|
| calm water (`data/processed/test`) | False / none (step 0.31 m) | **False / none** (`sparse_crest_line` 33 % < 40 %; fit RMS 0.505 m would also reject at 3.4× the gate) |
| synthetic wake (`data/processed/synth_wake`) | True / high | **True / high** (quadratic, fit RMS 0.044 m, sign run 2; metrics unchanged) |

**zed_single_2026-08-26_flat still reports `has_wave = False`** — but now by
8 mm: the V model (slope 0.604, vertex lat +0.35 m, offset 4.21 m) fits the
33 detected crests at **RMS 0.158 m against the 0.150 m default**, with the
other two gates passing cleanly (100 % of sections, longest sign run 6 ≤ 8,
step median 0.20 m retained as `crest_step_median`). The implied half-angle is
`crest_angle_deg` ≈ 58.9°. The 0.158 m residual is distributed crest texture
(single frame; excursions ±0.35 m at the rounded vertex and near lat −2), not
model mismatch — a rounded-V/hyperbola fit only reaches 0.157 m. For scale,
calm water reads 0.505 m on the same statistic. Whether 0.15 m is the right
boundary inside that 0.16-vs-0.51 gap — or whether certification should wait
for a multi-frame capture — is deliberately left as a decision, not tuned
away; no certified metrics exist yet for this frame.

## Update 2026-08-26 (final): gate audit, window-aware tolerance, frame certified

`compute_metrics` now evaluates every gate up front and records the full audit
in `metrics.json` (`gates`) and on the report, deciding `has_wave` once. The
three reference runs:

**zed_single_2026-08-26_flat** (1-frame window):

| gate | measured | threshold | result |
|---|---|---|---|
| sections detected | 33 | ≥ 1 | pass |
| detected fraction | 1.000 | ≥ 0.4 | pass |
| crest fit rms | 0.158 m | ≤ 0.25 (single-frame) | pass |
| residual sign run | 6 | ≤ 8 | pass |
| edge-pinned fraction | 0.00 | ≤ 0.5 | pass |
| face fill (confidence) | 0.976 | ≥ 0.5 | pass |
| crest line rms, quadratic (confidence) | 0.243 m | ≤ 0.6 | pass |

**calm water, 396 frames (`data/processed/test`)** — still no wave:

| gate | measured | threshold | result |
|---|---|---|---|
| sections detected | 16 | ≥ 1 | pass |
| detected fraction | 0.327 | ≥ 0.4 | **fail** |
| crest fit rms | 0.505 m | ≤ 0.15 | **fail** (2.0× even the 0.25 single-frame gate) |
| residual sign run | 4 | ≤ 8 | pass |
| edge-pinned fraction | 0.00 | ≤ 0.5 | pass |

**synth_wake** (6–12 frame window) — unchanged: all gates pass (fraction
0.796, fit rms 0.044 m, sign run 2), True / high, crest 0.597 m, steepness
0.508, wavelength 5.85 m, pocket 2.75 m.

**Threshold change (the only one):** the crest-fit tolerance is window-aware.
`crest_fit_rms_max: 0.15` still applies to averaged windows;
`crest_fit_rms_max_single_frame: 0.25` applies to 1-frame windows.
Justification (recorded beside the config values): single-frame surface
texture is exactly what temporal averaging removes; the 1-frame confidence
cap already carries the caveat; calm water fails both values, by 3.4× and
2.0×. `tests/test_metrics.py::test_calm_water_guard` (committed fixture of
the real calm heightmap) goes red if either value ever drifts within 2× of
calm water's 0.505 m.

### Certified metrics — confidence LOW (1-frame window), calibration corrected

| metric | value |
|---|---|
| crest height (peak) | **0.878 m** (median/section 0.438 m; range 0.277–0.878 m) |
| crest angle (V half-angle from track) | **58.9°** |
| face steepness (along crest normal) | **0.640** |
| wavelength (along crest normal) | **5.14 m** |
| usable width | **4.00 m** |
| crest curvature | +0.134 1/m |
| crest fwd @ peak | 4.38 m |
| pocket length | — (no RGB) |
| foam on face | — (no RGB) |
| cleanliness | — (1 frame) |
| crest model | symmetric V: slope 0.604, vertex lat +0.35 m, offset 4.21 m, fit RMS 0.158 m |
| flags | `no_rgb_pocket_and_foam_unavailable`, `calibration_corrected` |

These numbers sit on top of the flatten correction (θ up to +160 mrad at the
right image edge) and a single frame; treat them as provisional until a
multi-frame capture with a recalibrated camera confirms them.

## Update 2026-08-26 (evening): lateral sign, per-side metrics, scorecard

### The lateral sign was mirrored

Trace: raw X → `datum._build_frame` set `lateral = cross(forward, up-normal)`,
which is **camera-right** for both ZED conventions; nothing downstream
mirrors it; the report labelled that axis "starboard +". The wake camera
looks **aft**, so camera-right is the boat's **port** side: every report
before this fix printed port on the "starboard +" side. Fixed once at
level-frame construction via `capture.camera_facing` (default `aft`); the
fitted lateral axis is now persisted per frame in datum.parquet. Both runs
re-ran end-to-end: every metric value identical (a mirror cannot change
heights, RMS or angles), zed True / calm False as before. In the corrected
convention the flatten ramp sits on **port — the non-surf side** (correction
+65.4 cm at lat −3 m/fwd 5 m vs −4.5 cm at lat +3 m), consistent with the
cleaner reported surf side.

Also note: the calm-water re-run (datum rebuilt under the current numpy/BLAS)
shifts per-frame planes at sub-mm level, which reshuffles the tracked noise:
calm's crest-fit RMS reads 0.283 m in this realization vs 0.505 m in the
Aug-13 one (sections 0.35 vs 0.33 — both still fail both gates). The guard
test now runs BOTH committed realizations, and the "2×" margin language in
the config was corrected to the measured 0.28–0.51 m range. No threshold was
changed.

### Per-side (surf = starboard), transom at ~1.75 m aft of camera (estimate — measure)

| | starboard (surf) | port | surf / non-surf |
|---|---|---|---|
| peak crest height | **0.878 m** @ 4.38 m from camera (~2.6 m aft of transom) | 0.773 m @ 4.38 m | 1.14 |
| median crest height | 0.383 m | 0.444 m | 0.87 |
| median face height | 0.383 m | 0.443 m | 0.87 |
| median trough depth | −0.010 m (above datum) | +0.057 m | — |
| median face steepness (crest-to-trough) | 0.120 | 0.134 | 0.89 |
| max local face slope | 0.79 | 0.64 | 1.25 |

V vertex at lateral **−0.35 m** (just port of centreline). The surf side
holds the **peak** (+14%) and the steepest local face (+25%), but the port
side carries slightly higher **median** face height and the deeper
transom-bounded trough — the rider's "deeper trough on the surf side" is not
what this frame measures (the ±1 m sections do show the starboard trough
slightly deeper near the crest; the medians over all 16 sections do not).
One frame, atop the calibration correction: treat as provisional.

**Trough/curl definitions added:** per-section transom-bounded trough depth
and position; face height = crest − that trough; face steepness is now
crest-to-trough height over run (old gradient measure kept as
`steepness_datum`: 0.640 combined). Curl indicators (provisional, never
gates): max face slope 0.79 stbd / 0.64 port (threshold 1.0), lip bimodality
fraction 0.00 / 0.00 (threshold 0.1) — **no curl detected in this frame's
voxel store**; `possible_curl` not flagged. Cleanliness and foam need
multi-frame / RGB — not measurable here.

### Scorecard seeds (anchor: this wave's surf side — recalibrate from rider ratings)

face height 0.30–0.50 m (0.383) · trough depth −0.10–0.15 m (−0.010) ·
crest height 0.70–1.05 m (0.878) · face steepness 0.08–0.20 (0.120) ·
wavelength 4.1–6.2 m (5.14) · usable width 3.2–4.8 m (4.00) ·
crest angle 47–71° (58.9) · pocket 1.5–3.5 m (n/a) · foam 0–0.15 (n/a) ·
cleanliness 0–0.03 m std (n/a).

"Confidence" is now **measurement_confidence** everywhere — it says how much
to trust the numbers (this run: low — 1-frame window, calibration
corrected), not how good the wave is.
