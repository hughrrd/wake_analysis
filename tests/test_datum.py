"""Task 2 tests: the datum must recover a known plane and orient it correctly."""

import numpy as np
import pytest

from wakepipe.datum import fit_datum, fit_plane_ransac, flag_outlier_tilts
from wakepipe.synth import SynthParams, synth_frame


def test_recovers_known_plane_from_flat_water(cfg, params):
    xyz, _, truth = synth_frame(params, flat=True)
    fit = fit_datum(xyz.astype(np.float64), cfg)

    assert fit.ok, fit.flags
    np.testing.assert_allclose(fit.frame.normal, truth["normal"], atol=2e-3)
    assert fit.camera_height == pytest.approx(truth["camera_height"], abs=0.01)
    # Still water at ZED range should sit at 1-2 cm residual.
    assert fit.residual_rms < 0.02
    assert fit.inlier_fraction > 0.8


def test_normal_points_up_not_down(cfg, params):
    """The ZED export is Y-DOWN; a sign slip here swaps crests and troughs."""
    xyz, _, _ = synth_frame(params, flat=True)
    fit = fit_datum(xyz.astype(np.float64), cfg)

    # Camera origin must be above the water by exactly the camera height.
    assert fit.frame.height(np.zeros((1, 3)))[0] == pytest.approx(
        params.camera_height, abs=0.01)
    # The up normal must oppose the raw +Y (down) axis.
    assert fit.frame.normal[1] < 0


def test_crests_are_positive_height(cfg, params):
    """A wave crest must read as positive height above the datum."""
    xyz, _, truth = synth_frame(params)
    fit = fit_datum(xyz.astype(np.float64), cfg)
    proj = fit.frame.project(xyz.astype(np.float64))

    centre = (np.abs(proj[:, 0]) < 1.0) & (proj[:, 1] > 3) & (proj[:, 1] < 12)
    h = proj[centre, 2]
    assert h.max() > 0.6 * truth["amplitude"]
    assert h.min() < -0.6 * truth["amplitude"]
    # Symmetric wave: the crest and trough extremes should roughly balance.
    assert abs(h.max() + h.min()) < 0.4 * truth["amplitude"]


def test_wake_does_not_tilt_the_datum(cfg, params):
    """Fitting the flanks only must give the same plane as flat water."""
    flat_xyz, _, _ = synth_frame(params, flat=True)
    wave_xyz, _, _ = synth_frame(params)

    flat_fit = fit_datum(flat_xyz.astype(np.float64), cfg)
    wave_fit = fit_datum(wave_xyz.astype(np.float64), cfg)

    angle = np.degrees(np.arccos(np.clip(
        flat_fit.frame.normal @ wave_fit.frame.normal, -1, 1)))
    assert angle < 1.0, f"wake pulled the datum by {angle:.2f} deg"
    assert wave_fit.camera_height == pytest.approx(flat_fit.camera_height, abs=0.03)


def test_ransac_ignores_gross_outliers(params):
    xyz, _, _ = synth_frame(params, flat=True)
    rng = np.random.default_rng(0)
    junk = rng.uniform(-20, 20, size=(len(xyz) // 4, 3))
    mixed = np.vstack([xyz, junk]).astype(np.float64)

    n, d, inl = fit_plane_ransac(mixed, threshold=0.03, iterations=300,
                                 subsample=60_000)
    if d < 0:
        n, d = -n, -d
    assert d == pytest.approx(params.camera_height, abs=0.05)
    assert inl[:len(xyz)].mean() > 0.75      # real points kept
    assert inl[len(xyz):].mean() < 0.15      # junk rejected


def test_quality_gate_flags_a_bad_fit(cfg, params):
    """A cloud with no dominant plane must be flagged, not silently accepted."""
    rng = np.random.default_rng(1)
    blob = rng.uniform(-5, 5, size=(40_000, 3))
    blob[:, 2] += 8.0
    fit = fit_datum(blob, cfg)
    assert not fit.ok
    assert fit.flags


def test_tilt_deviation_flagging(cfg, params):
    fits = []
    for pitch in (25.0, 25.2, 24.8, 45.0):
        p = SynthParams(**{**params.__dict__, "pitch_deg": pitch})
        xyz, _, _ = synth_frame(p, flat=True)
        fits.append(fit_datum(xyz.astype(np.float64), cfg))

    flagged = flag_outlier_tilts(fits, max_deviation_deg=5.0)
    assert all(f.ok for f in flagged[:3])
    assert not flagged[3].ok
    assert any("tilt_deviation" in s for s in flagged[3].flags)
