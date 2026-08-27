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


def test_fit_region_is_recorded(cfg, params):
    """A datum must say which water defined it, all the way to the parquet row."""
    xyz, _, _ = synth_frame(params, flat=True)
    fit = fit_datum(xyz.astype(np.float64), cfg)
    assert "|lat|" in fit.fit_region and "fwd 2-12 m" in fit.fit_region
    assert fit.diagnostics()["fit_region"] == fit.fit_region


def test_range_max_keeps_bowed_far_field_out_of_the_fit(cfg, params, tmp_path):
    """Stereo bowl distortion at long range must not be fit as if it were water."""
    import yaml
    from wakepipe.config import load_config

    xyz, _, truth = synth_frame(params, flat=True)
    xyz = xyz.astype(np.float64)
    # Bow the far field outward along the viewing ray, like long-range stereo
    # depth error: +2 cm/m^2 beyond 8 m slant range.
    rng_m = np.linalg.norm(xyz, axis=1)
    far = rng_m > 8.0
    scale = 1.0 + 0.02 * (rng_m[far] - 8.0) ** 2 / rng_m[far]
    xyz[far] *= scale[:, None]

    over = dict(cfg.data)
    over["datum"] = {"roi": {**cfg.section("datum", "roi"), "range_max": 8.0}}
    p = tmp_path / "range.yaml"
    p.write_text(yaml.safe_dump({"datum": over["datum"],
                                 "capture": over["capture"]}))
    fit = fit_datum(xyz, load_config(p))

    assert fit.ok, fit.flags
    assert "range<=8 m" in fit.fit_region
    assert fit.camera_height == pytest.approx(truth["camera_height"], abs=0.02)
    np.testing.assert_allclose(fit.frame.normal, truth["normal"], atol=5e-3)
    # The cap genuinely removed points from the fit set.
    plain = fit_datum(xyz, cfg)
    assert fit.n_fit_points < plain.n_fit_points


def test_rebuild_fit_preserves_forward_for_any_convention(cfg, params, tmp_path):
    """Regression: _rebuild_fit hardcoded a +z forward hint, so re-running the
    heightmap on a -z-forward capture (ZED SDK single-frame save) projected
    every point behind the grid and produced a silently empty map."""
    import json

    import pandas as pd
    import yaml

    from wakepipe.config import load_config
    from wakepipe.pipeline import _rebuild_fit

    # Same scene, but expressed in the SDK convention: flip Y (up) and Z
    # (camera looks down -z), which keeps the frame right-handed.
    xyz, _, _ = synth_frame(params, flat=True)
    xyz = xyz.astype(np.float64) * np.array([1.0, -1.0, -1.0])
    over = {**cfg.data, "capture": {**cfg.data["capture"],
                                    "up_axis": "y", "forward_axis": "-z"}}
    p = tmp_path / "sdk.yaml"
    p.write_text(yaml.safe_dump(over))
    fit = fit_datum(xyz, load_config(p))
    assert fit.ok, fit.flags

    d = fit.diagnostics()
    d["normal"] = json.dumps(d["normal"])
    d["forward"] = json.dumps(d["forward"])
    d["lateral"] = json.dumps(d["lateral"])
    row = next(pd.DataFrame([{"frame_id": 0, **d}]).itertuples())
    rebuilt = _rebuild_fit(row)

    np.testing.assert_allclose(rebuilt.frame.forward, fit.frame.forward, atol=1e-9)
    np.testing.assert_allclose(rebuilt.frame.lateral, fit.frame.lateral, atol=1e-9)
    # Projections must agree: this is what the heightmap consumes.
    np.testing.assert_allclose(rebuilt.frame.project(xyz[:100]),
                               fit.frame.project(xyz[:100]), atol=1e-9)


def test_lateral_is_boat_starboard_not_camera_right(cfg, params, tmp_path):
    """The wake camera looks AFT, so boat starboard is camera-LEFT. A point on
    the camera's right must land at NEGATIVE lateral when facing aft and
    positive when facing forward."""
    import yaml

    from wakepipe.config import load_config

    xyz, _, _ = synth_frame(params, flat=True)
    # A probe on the camera's right: +X in both ZED conventions.
    probe = np.array([[3.0, 1.0, 6.0]])

    fits = {}
    for facing in ("aft", "forward"):
        over = {**cfg.data, "capture": {**cfg.data["capture"],
                                        "camera_facing": facing}}
        p = tmp_path / f"{facing}.yaml"
        p.write_text(yaml.safe_dump(over))
        fits[facing] = fit_datum(xyz.astype(np.float64), load_config(p))

    aft = fits["aft"].frame.project(probe)[0, 0]
    fwd = fits["forward"].frame.project(probe)[0, 0]
    assert aft < 0 < fwd
    assert aft == pytest.approx(-fwd, abs=1e-9)
    # The persisted lateral vector carries the facing, so a rebuild without
    # the config keeps the sign.
    assert fits["aft"].diagnostics()["lateral"] == \
        fits["aft"].frame.lateral.tolist()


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
