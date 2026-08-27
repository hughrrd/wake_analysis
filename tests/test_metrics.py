"""Task 4 tests: every metric recovers the generator's known ground truth.

Tolerances here are the headline result: they define the smallest real wave
difference the system can resolve. Ground truth comes from
`synth_wake.ground_truth`, which evaluates the analytic surface directly and
never calls `wakepipe.metrics` -- otherwise the comparison would be circular.
"""

import numpy as np
import pytest

from wakepipe.datum import fit_datum
from wakepipe.metrics import (
    InpaintedDataError, compute_metrics, foam_from_rgb, measure_section,
)
from wakepipe.raster import inpaint, rasterize, rasterize_scalar, temporal_average
from wakepipe.synth_wake import WakeParams, ground_truth, wake_sequence

# Achieved tolerances, measured across the shape suite below.
TOL = {
    "crest_height": 0.02,        # m
    "face_steepness": 0.10,      # relative
    "wavelength": 0.08,          # relative
    "usable_width": 0.50,        # m
    "crest_curvature": 0.015,    # 1/m
    "crest_forward": 0.30,       # m
    "pocket_length": 0.40,       # m
    "foam_fraction": 0.06,       # absolute
}

SHAPES = {
    "baseline": WakeParams(),
    "big_steep": WakeParams(crest_amp=0.55, trough_amp=0.35, face_length=1.2,
                            back_length=4.8, width=4.0, seed=3),
    "small_rampy": WakeParams(crest_amp=0.20, trough_amp=0.15, face_length=3.0,
                              back_length=5.0, width=3.0, seed=5),
    "curling_crest": WakeParams(curvature=0.06, seed=11),
    "narrow_pocket": WakeParams(pocket_length=1.2, seed=13),
}


def build(p, cfg, *, n=6, flat=False, rgb=True, dropout=True):
    """Run a synthetic wake through datum -> raster -> temporal -> metrics."""
    maps, foams = [], []
    for xyz, colours, _ in wake_sequence(n, p, flat=flat, rgb=rgb):
        fit = fit_datum(xyz.astype(np.float64), cfg)
        proj = fit.frame.project(xyz.astype(np.float64))
        maps.append(rasterize(proj, cfg))
        if colours is not None:
            foams.append(rasterize_scalar(proj, foam_from_rgb(colours, cfg), cfg))
    stack = temporal_average(maps, min_frames_per_cell=2)
    foam = None
    if foams:
        with np.errstate(invalid="ignore"):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                foam = np.nanmean(np.stack(foams), axis=0)
    summary, table = compute_metrics(stack.mean, cfg, variance=stack.variance,
                                     foam=foam)
    return summary, table, stack


def truth_for(p, cfg):
    return ground_truth(
        p, lat_bounds=tuple(cfg.section("metrics", "face_region", "lateral"))
    )


@pytest.fixture(scope="module")
def _cache():
    return {}


@pytest.mark.parametrize("name", sorted(SHAPES))
def test_metrics_recover_ground_truth(name, wake_cfg):
    p = SHAPES[name]
    summary, _, _ = build(p, wake_cfg)
    t = truth_for(p, wake_cfg)

    assert summary.has_wave
    assert summary.measurement_confidence == "high", summary.flags

    assert summary.crest_height == pytest.approx(
        t["crest_height"], abs=TOL["crest_height"])
    # Ground truth measures the max face gradient -- the steepness_datum
    # definition; the headline face_steepness is now crest-to-trough.
    assert summary.steepness_datum == pytest.approx(
        t["face_steepness"], rel=TOL["face_steepness"])
    assert summary.wavelength == pytest.approx(
        t["wavelength"], rel=TOL["wavelength"])
    assert summary.usable_width == pytest.approx(
        t["usable_width"], abs=TOL["usable_width"])
    assert summary.crest_curvature == pytest.approx(
        t["crest_curvature"], abs=TOL["crest_curvature"])
    assert summary.crest_forward_at_peak == pytest.approx(
        t["crest_forward_at_peak"], abs=TOL["crest_forward"])
    assert summary.pocket_length == pytest.approx(
        t["pocket_length"], abs=TOL["pocket_length"])
    assert summary.foam_fraction_on_face == pytest.approx(
        t["foam_fraction_on_face"], abs=TOL["foam_fraction"])


def test_steepness_separates_steep_from_rampy(wake_cfg):
    """The metric must order two waves of equal height by face steepness."""
    steep = WakeParams(face_length=1.2, back_length=4.8, seed=2)
    rampy = WakeParams(face_length=3.2, back_length=2.8, seed=2)
    s_steep, _, _ = build(steep, wake_cfg)
    s_rampy, _, _ = build(rampy, wake_cfg)

    assert s_steep.crest_height == pytest.approx(s_rampy.crest_height, abs=0.03)
    assert s_steep.face_steepness > 2 * s_rampy.face_steepness


def test_curvature_separates_straight_from_curling(wake_cfg):
    straight, _, _ = build(WakeParams(curvature=0.0, seed=17), wake_cfg)
    curling, _, _ = build(WakeParams(curvature=0.10, seed=17), wake_cfg)
    assert abs(straight.crest_curvature) < 0.015
    assert curling.crest_curvature > 0.07


# ----------------------------------------------------------------------
# negative control and degradation
# ----------------------------------------------------------------------

def test_smoothness_gate_straight_crest_passes():
    """(a) A straight transverse crest is trivially smooth."""
    from wakepipe.metrics import _fit_crest_model

    rng = np.random.default_rng(3)
    lat = np.arange(-4, 4.01, 0.25)
    fwd = 5.0 + rng.normal(0, 0.02, len(lat))
    fit = _fit_crest_model(lat, fwd)
    assert fit.rms < 0.15
    assert fit.sign_run <= 8
    assert fit.angle_deg((-4, 4)) > 80     # nearly transverse


def test_smoothness_gate_v_crest_with_020_step_passes():
    """(b) A V crest stepping 0.2 m per section is a wake, not noise."""
    from wakepipe.metrics import _fit_crest_model

    rng = np.random.default_rng(5)
    lat = np.arange(-4, 4.01, 0.25)
    fwd = 4.2 + 0.8 * np.abs(lat - 0.2) + rng.normal(0, 0.03, len(lat))
    fit = _fit_crest_model(lat, fwd)
    assert fit.kind == "v"
    assert fit.rms < 0.15, f"V crest rejected at rms {fit.rms:.3f}"
    assert fit.sign_run <= 8
    # 0.8 m downrange per m lateral = 0.2 m per 0.25 m section.
    assert fit.params[0] == pytest.approx(0.8, abs=0.05)
    assert fit.angle_deg((-4, 4)) == pytest.approx(np.degrees(np.arctan2(1, 0.8)),
                                                   abs=3)


def test_smoothness_gate_random_walk_crest_fails():
    """(c) A random walk with the SAME 0.2 m step magnitude must be rejected:
    step size cannot separate it from the V above; smoothness can."""
    from wakepipe.metrics import _fit_crest_model

    rng = np.random.default_rng(11)
    lat = np.arange(-4, 4.01, 0.25)
    fwd = 5.0 + np.cumsum(rng.choice([-0.2, 0.2], len(lat)))
    fit = _fit_crest_model(lat, fwd)
    assert fit.rms > 0.15 or fit.sign_run > 8, (
        f"random walk passed: rms {fit.rms:.3f}, sign run {fit.sign_run}")


def test_longest_sign_run():
    """(d) The sign-run statistic itself."""
    from wakepipe.metrics import _longest_sign_run

    assert _longest_sign_run(np.array([0.1, -0.1, 0.1, -0.1])) == 1
    assert _longest_sign_run(np.array([0.1, 0.2, 0.3, -0.1, -0.2])) == 3
    assert _longest_sign_run(np.array([-1.0] * 6 + [1.0] * 4)) == 6
    # Residuals at/below the floor break a run instead of extending it.
    assert _longest_sign_run(np.array([0.2, 0.01, 0.2, 0.2]), floor=0.05) == 2
    assert _longest_sign_run(np.zeros(5)) == 0


def test_confidence_caps(wake_cfg):
    """A 1-frame window caps at low; calibration-corrected caps at medium."""
    p = WakeParams(seed=61)
    maps, foams = [], []
    for xyz, colours, _ in wake_sequence(6, p, rgb=True):
        fit = fit_datum(xyz.astype(np.float64), wake_cfg)
        proj = fit.frame.project(xyz.astype(np.float64))
        maps.append(rasterize(proj, wake_cfg))
        foams.append(rasterize_scalar(proj, foam_from_rgb(colours, wake_cfg),
                                      wake_cfg))
    stack = temporal_average(maps, min_frames_per_cell=2)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        foam = np.nanmean(np.stack(foams), axis=0)

    base, _ = compute_metrics(stack.mean, wake_cfg, variance=stack.variance,
                              foam=foam, window_frames=6)
    assert base.has_wave
    assert base.measurement_confidence == "high" and base.confidence_cap == ""

    s1, _ = compute_metrics(stack.mean, wake_cfg, variance=stack.variance,
                            foam=foam, window_frames=1)
    assert s1.measurement_confidence == "low"
    assert s1.confidence_cap == "1-frame window"

    s2, _ = compute_metrics(stack.mean, wake_cfg, variance=stack.variance,
                            foam=foam, window_frames=6,
                            calibration_corrected=True)
    assert "calibration_corrected" in s2.flags
    assert s2.measurement_confidence == "medium"
    assert s2.confidence_cap == "calibration corrected"

    # Both caps at once: the tighter one binds and is the one named.
    s3, _ = compute_metrics(stack.mean, wake_cfg, variance=stack.variance,
                            foam=foam, window_frames=1,
                            calibration_corrected=True)
    assert s3.measurement_confidence == "low"
    assert s3.confidence_cap == "1-frame window"


def _v_crest_heightmap(wake_cfg, jitter_std, seed=17):
    """A V-shaped wake surface whose crest positions carry known jitter."""
    from wakepipe.raster import Heightmap, grid_edges

    rng = np.random.default_rng(seed)
    lat_edges, fwd_edges, cell = grid_edges(wake_cfg)
    lat_c = 0.5 * (lat_edges[:-1] + lat_edges[1:])
    fwd_c = 0.5 * (fwd_edges[:-1] + fwd_edges[1:])
    # One jitter value per 25 cm section so the fit sees section-level noise.
    sec = np.floor(lat_c / 0.25).astype(int)
    jit = {s: rng.normal(0, jitter_std) for s in np.unique(sec)}
    z = np.empty((len(fwd_c), len(lat_c)), np.float32)
    for j, la in enumerate(lat_c):
        c = 6.0 + 0.6 * abs(la) + jit[sec[j]]
        z[:, j] = (0.5 * np.exp(-((fwd_c - c) / 0.9) ** 2)
                   - 0.25 * np.exp(-((fwd_c - (c - 2.0)) / 0.9) ** 2))
    return Heightmap(z, np.ones_like(z, np.int32), lat_edges, fwd_edges, cell)


def test_single_frame_window_uses_looser_crest_tolerance(wake_cfg):
    """A crest-line texture between the two tolerances passes only under the
    1-frame rule: single-frame texture is what temporal averaging removes."""
    hm = _v_crest_heightmap(wake_cfg, jitter_std=0.30)

    one, _ = compute_metrics(hm, wake_cfg, window_frames=1)
    # Sanity: the scene must actually sit between the two tolerances,
    # otherwise this test is not exercising the window-aware switch.
    assert 0.15 < one.crest_fit_rms < 0.25, one.crest_fit_rms
    assert one.has_wave
    assert one.measurement_confidence == "low" and one.confidence_cap == "1-frame window"
    rms_gate = next(g for g in one.gates if "crest fit rms" in g["gate"])
    assert "single_frame" in rms_gate["config_key"]
    assert "1-frame window" in rms_gate["config_key"]

    avg, _ = compute_metrics(hm, wake_cfg, window_frames=4)
    assert not avg.has_wave
    assert any("incoherent_crest_line" in f for f in avg.flags)
    rms_gate = next(g for g in avg.gates if "crest fit rms" in g["gate"])
    assert rms_gate["config_key"] == "metrics.crest_fit_rms_max"
    assert not rms_gate["passed"]


def test_trough_finder_transom_bounded(tmp_path):
    """The transom-bounded trough, face height and crest-to-trough steepness
    on a section with a known shape."""
    import yaml

    from wakepipe.config import load_config

    over = {"capture": {"transom_offset_m": 1.75},
            "metrics": {"face_region": {"forward": [1.0, 8.0],
                                        "lateral": [-4.0, 4.0]}}}
    p = tmp_path / "t.yaml"
    p.write_text(yaml.safe_dump(over))
    cfg = load_config(p)

    fwd = np.arange(1.0, 8.0, 0.05)
    # Decoy dip at 1.2 m (forward of the transom -- must be ignored), true
    # trough -0.25 m at 2.4 m, crest +0.60 m at 5.0 m.
    prof = (0.60 * np.exp(-((fwd - 5.0) / 0.8) ** 2)
            - 0.25 * np.exp(-((fwd - 2.4) / 0.5) ** 2)
            - 0.40 * np.exp(-((fwd - 1.1) / 0.15) ** 2))
    s = measure_section(0.0, prof, fwd, cfg)
    assert s.detected
    assert s.trough_depth == pytest.approx(0.25, abs=0.03)
    assert s.trough_depth_forward == pytest.approx(2.4, abs=0.2)
    assert s.face_height == pytest.approx(0.85, abs=0.05)
    assert s.face_steepness == pytest.approx(0.85 / 2.6, rel=0.15)
    # The old gradient measure survives separately.
    assert np.isfinite(s.steepness_datum)


def test_per_side_split_and_ratios():
    """Starboard/port split by lateral sign, with surf/non-surf ratios."""
    from wakepipe.metrics import SectionMetrics, _per_side_summary

    def sec(lat, crest, face, trough, steep):
        return SectionMetrics(
            lateral=lat, crest_height=crest, crest_forward=5.0,
            face_height=face, trough_depth=trough, face_steepness=steep,
            steepness_datum=steep * 1.5, detected=True)

    detected = [sec(-2.0, 0.4, 0.5, 0.10, 0.2),
                sec(-1.0, 0.5, 0.6, 0.10, 0.2),
                sec(0.0, 0.9, 1.0, 0.20, 0.4),   # centreline: neither side
                sec(1.0, 0.8, 1.0, 0.20, 0.4),
                sec(2.0, 0.9, 1.2, 0.30, 0.5)]
    out = _per_side_summary(detected, "starboard")
    assert out["starboard"]["n_sections"] == 2
    assert out["port"]["n_sections"] == 2
    assert out["starboard"]["peak_crest_height"] == pytest.approx(0.9)
    assert out["starboard"]["median_face_height"] == pytest.approx(1.1)
    assert out["port"]["median_trough_depth"] == pytest.approx(0.10)
    r = out["surf_over_nonsurf"]
    assert r["median_face_height"] == pytest.approx(1.1 / 0.55)
    assert r["median_trough_depth"] == pytest.approx(0.25 / 0.10)


def test_curl_bimodality_detects_a_lip():
    """A cell whose heights split lip-over-face reads as bimodal."""
    from wakepipe.metrics import CrestFit, _curl_bimodality

    rng = np.random.default_rng(4)
    fit = CrestFit(kind="quadratic", params=[0.0, 0.0, 5.0], rms=0.01,
                   resid=np.zeros(3), sign_run=1)
    # Starboard: face at 0.3 m plus a lip cluster at 0.55 m. Port: unimodal.
    lat_s = rng.uniform(0.5, 2.5, 400)
    h_s = np.where(rng.random(400) < 0.6, 0.30, 0.55) + rng.normal(0, 0.01, 400)
    lat_p = rng.uniform(-2.5, -0.5, 400)
    h_p = 0.30 + rng.normal(0, 0.02, 400)
    pts = np.column_stack([
        np.concatenate([lat_s, lat_p]),
        np.full(800, 5.0) + rng.normal(0, 0.1, 800),
        np.concatenate([h_s, h_p]),
    ])
    out = _curl_bimodality(pts, fit, -3.0, 3.0, band_halfwidth=0.5, gap=0.15)
    assert out["starboard"] > 0.5
    assert out["port"] < 0.2


def _fixture_heightmap(name: str):
    from pathlib import Path

    from wakepipe.raster import Heightmap

    path = Path(__file__).parent / "fixtures" / name
    with np.load(path) as z:
        return Heightmap(z["z"].astype(np.float32),
                         np.ones(z["z"].shape, np.int32),
                         z["lat_edges"].astype(np.float64),
                         z["fwd_edges"].astype(np.float64),
                         float(z["cell_size"]))


def test_calm_water_guard(wake_cfg):
    """GUARD: the real 396-frame calm-water capture must never read as a wave.

    Two committed realizations of the same capture (the datum stage rebuilt
    under different numpy/BLAS builds shifts per-frame planes at sub-mm level,
    which reshuffles which noise the tracker chases): calm's crest-fit RMS
    reads 0.505 m in realization A and 0.283 m in realization B, and its
    detected fraction 0.33/0.35 -- BOTH fail their gates in both realizations
    and under either crest-fit tolerance. If any gate is ever loosened past
    either realization, this test goes red. Do not weaken it to make a
    threshold change pass. (Realization A predates the boat-starboard lateral
    convention and is mirrored; gate statistics are orientation-invariant.)
    """
    for fixture in ("calm_heightmap.npz", "calm_heightmap_b.npz"):
        hm = _fixture_heightmap(fixture)
        for window in (1, 396):
            summary, _ = compute_metrics(hm, wake_cfg, window_frames=window)
            assert summary.has_wave is False, \
                f"calm water passed: {fixture}, window={window}"
            assert summary.measurement_confidence == "none"
            gates = {g["gate"]: g for g in summary.gates}
            # Calm must fail BOTH independent has_wave gates outright --
            # loosening either past a calm realization trips this.
            assert not gates["crest fit rms (m)"]["passed"], (
                f"{fixture}: crest-fit tolerance "
                f"{gates['crest fit rms (m)']['threshold']} no longer rejects "
                f"calm water's {gates['crest fit rms (m)']['value']:.3f}")
            assert not gates["detected fraction"]["passed"], (
                f"{fixture}: sections gate no longer rejects calm water's "
                f"{gates['detected fraction']['value']:.2f}")


def test_real_wave_guard():
    """GUARD: the certified 2026-08-26 wake must keep reading as a wave, with
    its certified values. Controls are the two real captures now: real calm
    water = False (above), real wave = True (here). Goes red if a gate or
    metric definition drifts enough to lose the reference wave.
    """
    from pathlib import Path

    from wakepipe.config import load_config

    cfg = load_config(Path(__file__).parents[1] / "configs"
                      / "zed_single_frame.yaml")
    hm = _fixture_heightmap("real_wave_heightmap.npz")
    summary, _ = compute_metrics(hm, cfg, window_frames=1,
                                 calibration_corrected=True)
    assert summary.has_wave is True
    assert summary.measurement_confidence == "low"
    assert summary.confidence_cap == "1-frame window"
    assert "calibration_corrected" in summary.flags
    # Certified values (float16 fixture, hence the loose-ish tolerances).
    assert summary.crest_height == pytest.approx(0.878, abs=0.02)
    assert summary.crest_angle_deg == pytest.approx(58.9, abs=2.0)
    assert summary.wavelength == pytest.approx(5.14, rel=0.06)
    assert summary.usable_width == pytest.approx(4.00, abs=0.5)
    assert summary.crest_vertex_lateral == pytest.approx(-0.35, abs=0.3)
    # Surf side (starboard) holds the peak.
    stbd = summary.per_side["starboard"]
    assert stbd["peak_crest_height"] == pytest.approx(0.878, abs=0.02)


def test_gate_audit_is_complete(wake_cfg):
    """Every gate appears in the audit with its controlling config key."""
    summary, _, _ = build(WakeParams(seed=61), wake_cfg)
    names = {g["gate"] for g in summary.gates}
    assert {"sections detected", "detected fraction", "crest fit rms (m)",
            "residual sign run", "edge-pinned fraction", "face fill",
            "crest line rms, quadratic (m)"} <= names
    assert all(g["config_key"].startswith("metrics.") for g in summary.gates)
    has_wave_gates = [g for g in summary.gates if g["affects"] == "has_wave"]
    assert summary.has_wave == all(g["passed"] for g in has_wave_gates)


def test_monotone_rise_to_window_edge_is_not_a_wave(wake_cfg):
    """A surface still rising when face_region ends (the long-range stereo
    bowl of the single-frame ZED capture) must not report the window edge as a
    crest. Such a line reads crest step = 0, so only the edge gate catches it."""
    from wakepipe.raster import Heightmap, grid_edges

    lat_edges, fwd_edges, cell = grid_edges(wake_cfg)
    fwd_c = 0.5 * (fwd_edges[:-1] + fwd_edges[1:])
    z = np.tile((0.06 * (fwd_c - fwd_c[0]))[:, None],
                (1, len(lat_edges) - 1)).astype(np.float32)
    hm = Heightmap(z, np.ones_like(z, dtype=np.int32), lat_edges, fwd_edges, cell)

    summary, table = compute_metrics(hm, wake_cfg)
    assert summary.has_wave is False
    assert summary.measurement_confidence == "none"
    assert any("pinned_at_window_edge" in f for f in summary.flags)
    assert np.isnan(summary.crest_height)


def test_calm_water_yields_no_wave_not_garbage(wake_cfg):
    """The negative control: still water must report absence, with a flag."""
    summary, table, _ = build(WakeParams(seed=21), wake_cfg, flat=True)

    assert summary.has_wave is False
    assert summary.measurement_confidence == "none"
    assert "no_wave_detected" in summary.flags
    assert summary.n_detected == 0
    assert np.isnan(summary.crest_height)
    assert np.isnan(summary.face_steepness)
    assert not table["detected"].any()
    # Cleanliness is still meaningful on calm water and must stay small.
    assert summary.cleanliness_std < 0.05


def test_wave_below_prominence_threshold_is_not_reported(wake_cfg):
    """A ripple must not be promoted to a wave."""
    tiny = WakeParams(crest_amp=0.02, trough_amp=0.01, seed=23)
    summary, _, _ = build(tiny, wake_cfg)
    assert summary.has_wave is False
    assert summary.measurement_confidence == "none"


def test_metrics_survive_dropout_holes(wake_cfg):
    """Steep-face dropout is the normal case; recovery must still hold."""
    p = WakeParams(dropout_max=0.95, dropout_slope=0.15, seed=31)
    summary, table, _ = build(p, wake_cfg)
    t = truth_for(p, wake_cfg)

    assert summary.has_wave
    assert table["valid_fraction"].min() < 1.0, "expected some empty cells"
    assert summary.crest_height == pytest.approx(t["crest_height"], abs=0.05)
    assert summary.steepness_datum == pytest.approx(
        t["face_steepness"], rel=0.20)


def test_nan_cells_are_never_consumed(wake_cfg):
    """A section that is mostly holes must be rejected, not averaged over."""
    p = WakeParams(seed=33)
    summary, _, stack = build(p, wake_cfg)
    hm = stack.mean
    hm.z[:, :] = np.nan
    from wakepipe.metrics import _section_columns
    holed, _ = compute_metrics(hm, wake_cfg)
    assert holed.has_wave is False
    assert holed.n_detected == 0
    del summary, _section_columns


def test_inpainted_heightmap_is_rejected(wake_cfg):
    """Inpainting is visualisation-only; metrics must refuse it outright."""
    p = WakeParams(dropout_max=0.9, seed=37)
    _, _, stack = build(p, wake_cfg)
    filled = inpaint(stack.mean)
    assert filled.inpainted.any()
    with pytest.raises(InpaintedDataError, match="visualisation only"):
        compute_metrics(filled, wake_cfg)


def test_missing_rgb_degrades_to_absent_foam_metrics(wake_cfg):
    """Without colour, pocket/foam are absent and flagged -- not zero."""
    summary, _, _ = build(WakeParams(seed=41), wake_cfg, rgb=False)

    assert summary.has_wave
    assert np.isnan(summary.pocket_length)
    assert np.isnan(summary.foam_fraction_on_face)
    assert "no_rgb_pocket_and_foam_unavailable" in summary.flags
    assert summary.measurement_confidence == "low"
    # Geometry is unaffected by the missing colour.
    assert summary.crest_height == pytest.approx(
        truth_for(WakeParams(seed=41), wake_cfg)["crest_height"], abs=0.03)


def test_cleanliness_tracks_surface_agitation(wake_cfg):
    """A wave that moves frame to frame must read as less clean than a steady one."""
    steady, _, _ = build(WakeParams(seed=43), wake_cfg, n=6)
    from dataclasses import replace
    p = WakeParams(seed=43)
    agitated_maps = []
    for xyz, _, _ in wake_sequence(6, p, drift=0.35, jitter_pitch_deg=0.4):
        fit = fit_datum(xyz.astype(np.float64), wake_cfg)
        agitated_maps.append(
            rasterize(fit.frame.project(xyz.astype(np.float64)), wake_cfg))
    stack = temporal_average(agitated_maps, min_frames_per_cell=2)
    agitated, _ = compute_metrics(stack.mean, wake_cfg, variance=stack.variance)

    assert agitated.cleanliness_std > 1.5 * steady.cleanliness_std
    del replace


def test_section_reports_reason_when_undetected(wake_cfg):
    fwd = np.linspace(2.5, 12.5, 200)
    # A ripple far too small to be a wave: prominence is the limiting factor.
    ripple = 0.01 * np.sin(2 * np.pi * (fwd - 2.5) / 6.0)
    s = measure_section(0.0, ripple, fwd, wake_cfg)
    assert not s.detected
    assert "prominence" in s.reason

    holes = np.full_like(fwd, np.nan)
    s = measure_section(0.0, holes, fwd, wake_cfg)
    assert not s.detected
    assert "valid" in s.reason


def test_incoherent_detections_are_rejected(wake_cfg):
    """Noise that clears the prominence threshold must not become a wave.

    This is the failure the real calm-water capture produced: 16 of 49 sections
    crossed the 8 cm prominence threshold at the edges of the field of view, but
    the crest position wandered 3.1 -> 6.6 m across 2.5 m of lateral span. A
    wave has a coherent crest line; noise does not.
    """
    from wakepipe.raster import Heightmap

    rng = np.random.default_rng(7)
    lat_edges = np.arange(-9.0, 9.05, 0.05)
    fwd_edges = np.arange(2.0, 13.05, 0.05)
    shape = (len(fwd_edges) - 1, len(lat_edges) - 1)
    # Amplitude comfortably above min_prominence, but spatially incoherent.
    z = rng.normal(0.0, 0.12, shape).astype(np.float32)
    hm = Heightmap(z, np.ones(shape, np.int32), lat_edges, fwd_edges, 0.05)

    summary, _ = compute_metrics(hm, wake_cfg)
    assert summary.has_wave is False
    assert summary.measurement_confidence == "none"
    # Whichever coherence gate fired, it must be one of them.
    assert any(("incoherent_crest_line" in f) or ("sparse_crest_line" in f)
               or ("wandering_crest_line" in f) for f in summary.flags)


def test_a_real_wave_has_a_coherent_crest_line(wake_cfg):
    """The complement: a genuine wave's crest tracks a low-order model."""
    summary, _, _ = build(WakeParams(seed=51), wake_cfg)
    assert summary.has_wave
    assert summary.crest_fit_kind in ("quadratic", "v")
    assert summary.crest_fit_rms < 0.15
    assert np.isfinite(summary.crest_step_median)
    assert 0 < summary.crest_angle_deg <= 90
