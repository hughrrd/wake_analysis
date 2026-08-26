"""Flatten (calibration-correction) stage tests.

The fit must recover a known per-image-column elevation-angle error from the
flat water around a wake, subtract it everywhere, and leave the wake itself
untouched — and with the stage disabled the pipeline must be unchanged.
"""

import numpy as np
import pytest
import yaml

from wakepipe.config import load_config
from wakepipe.flatten import (
    FlattenModel, camera_azimuth, fit_flatten, flatten_enabled,
)


def _cfg(tmp_path, **flatten_over):
    over = {
        "capture": {"units": "m", "up_axis": "-y", "forward_axis": "z"},
        "flatten": {"enabled": True, **flatten_over},
    }
    p = tmp_path / "flat.yaml"
    p.write_text(yaml.safe_dump(over))
    return load_config(p)


def _theta_true(az):
    u = az / 0.9
    return 0.02 + 0.08 * u + 0.04 * u ** 2 - 0.02 * u ** 3


def _ramped_scene(n=120_000, seed=0):
    """Flat water + a Gaussian wake bump, displaced by a known theta(u)*range
    ramp, in the ZED image convention (Y down, +Z forward), camera at 2.4 m."""
    rng = np.random.default_rng(seed)
    H = 2.4
    lat = rng.uniform(-10, 10, 2 * n)
    fwd = rng.uniform(0.5, 18.0, 2 * n)
    # Keep a camera-like FOV cone (|azimuth| <= 0.9 rad, ~ the ZED X HFOV):
    # a real capture never samples azimuths outside the image.
    keep = np.abs(np.arctan2(lat, fwd)) <= 0.9
    lat, fwd = lat[keep][:n], fwd[keep][:n]
    bump = 0.5 * np.exp(-((fwd - 5.0) ** 2 / 2.0 + lat ** 2 / 1.5))
    h_true = bump + rng.normal(0, 0.005, n)

    az = np.arctan2(lat, fwd)
    # The ramp displaces the measured point, and the correction is a function
    # of the DISPLACED point's slant range — solve the small fixed point so
    # the generator matches what a camera would actually record.
    h_obs = h_true.copy()
    for _ in range(4):
        slant = np.sqrt(lat ** 2 + (H - h_obs) ** 2 + fwd ** 2)
        h_obs = h_true + _theta_true(az) * slant

    xyz = np.column_stack([lat, H - h_obs, fwd])     # image frame: Y down
    proj = np.column_stack([lat, fwd, h_obs])        # what the datum yields
    return xyz, proj, h_true, az


def test_camera_azimuth_is_starboard_positive(tmp_path):
    cfg = _cfg(tmp_path)
    xyz = np.array([[1.0, 0.0, 1.0], [-1.0, 0.0, 1.0]])
    az = camera_azimuth(xyz, cfg)
    assert az[0] > 0 > az[1]
    assert az[0] == pytest.approx(np.pi / 4)


def test_recovers_theta_and_leaves_wake_untouched(tmp_path):
    cfg = _cfg(tmp_path)
    xyz, proj, h_true, az = _ramped_scene()
    model = fit_flatten(xyz, proj, cfg)

    # theta(u) recovered as a curve (coefficient bases differ by u_scale).
    grid = np.linspace(az.min(), az.max(), 101)
    err = np.abs(model.theta(grid) - _theta_true(grid))
    assert err.max() < 2e-3, f"theta off by {err.max() * 1000:.2f} mrad"

    # Corrected heights match the true surface everywhere -- including the
    # Gaussian bump inside the wake box, which must survive within 1 cm.
    rng_m = np.linalg.norm(xyz, axis=1)
    corrected = proj[:, 2] - model.correction(camera_azimuth(xyz, cfg), rng_m)
    box = (np.abs(proj[:, 0]) <= 3.0) & (proj[:, 1] <= 10.0)
    assert np.abs((corrected - h_true)[box]).mean() < 0.01
    assert np.abs(np.median((corrected - h_true)[box])) < 0.01

    d = model.diagnostics
    assert d["post_rms_m"] < d["pre_rms_m"] / 5
    assert d["n_fit_points"] > 5000
    assert "|lat|>3" in d["fit_region"]


def test_flatten_json_round_trip(tmp_path):
    cfg = _cfg(tmp_path)
    xyz, proj, _, az = _ramped_scene(n=40_000, seed=1)
    model = fit_flatten(xyz, proj, cfg)
    model.save(tmp_path)
    back = FlattenModel.load(tmp_path)
    grid = np.linspace(-0.9, 0.9, 50)
    np.testing.assert_allclose(back.theta(grid), model.theta(grid), rtol=1e-12)
    assert back.diagnostics["fit_region"] == model.diagnostics["fit_region"]


def test_flatten_defaults_off_and_missing_model_errors(tmp_path):
    assert not flatten_enabled(load_config())
    with pytest.raises(RuntimeError, match="flatten"):
        FlattenModel.load(tmp_path)


def test_flatten_off_leaves_heightmap_bit_identical(tmp_path, params):
    """With flatten disabled, the pipeline output must be unchanged even if a
    stale flatten.json is sitting in the run directory."""
    from wakepipe.pipeline import run_datum, run_flatten, run_heightmap
    from wakepipe.store import convert
    from wakepipe.synth import SynthParams, synth_sequence, write_xyz

    p = SynthParams(**{**params.__dict__, "n_points": 20_000})
    frames = [(xyz, rgb) for xyz, rgb, _ in synth_sequence(3, p)]
    path = write_xyz(tmp_path / "seq.xyz", frames, units="mm")

    over = {
        "capture": {"units": "mm", "up_axis": "-y", "forward_axis": "z"},
        "convert": {"min_points_per_frame": 1000, "voxel_size": None},
        "datum": {"ransac": {"iterations": 150, "subsample": 30_000}},
        "raster": {"cell_size": 0.10,
                   "bounds": {"forward": [2.0, 13.0], "lateral": [-8.0, 8.0]}},
        "temporal": {"window_frames": 3, "min_frames_per_cell": 2},
    }
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(over))
    cfg = load_config(cfg_path)

    run = tmp_path / "run"
    convert(path, run, unit_scale=1e-3, voxel_size=None,
            min_points_per_frame=1000)
    run_datum(run, cfg, voxel=False, log=lambda *_: None)
    assert run_flatten(run, cfg, log=lambda *_: None) is None
    assert not (run / "flatten.json").exists()

    def snapshot():
        with np.load(run / "heightmap.npz") as z:
            return {k: z[k].tobytes() for k in z.files}

    run_heightmap(run, cfg, voxel=False, log=lambda *_: None)
    before = snapshot()

    # A stale model from some other config must be ignored while disabled.
    FlattenModel(coeffs=[0.1, 0.2, 0.0, 0.0], u_scale=1.0).save(run)
    run_heightmap(run, cfg, voxel=False, log=lambda *_: None)
    after = snapshot()

    assert before.keys() == after.keys()
    for k in before:
        assert before[k] == after[k], f"array {k!r} changed with flatten off"
