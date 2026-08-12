"""Task 3 tests: rasterisation fidelity, hole handling, temporal statistics."""

import numpy as np
import pytest

from wakepipe.datum import fit_datum
from wakepipe.raster import inpaint, rasterize, temporal_average
from wakepipe.synth import SynthParams, surface_height, synth_frame, synth_sequence


def _map_of(xyz, cfg):
    fit = fit_datum(xyz.astype(np.float64), cfg)
    return rasterize(fit.frame.project(xyz.astype(np.float64)), cfg), fit


def test_heightmap_matches_the_analytic_surface(cfg, params):
    xyz, _, _ = synth_frame(params)
    hm, _ = _map_of(xyz, cfg)

    lat, fwd = np.meshgrid(hm.lat_centers, hm.fwd_centers)
    expected = surface_height(lat, fwd, params)

    good = np.isfinite(hm.z)
    err = hm.z[good] - expected[good]
    assert good.mean() > 0.9, f"only {good.mean():.1%} of cells filled"
    assert np.abs(np.median(err)) < 0.01
    assert np.sqrt(np.mean(err ** 2)) < 0.03


def test_empty_cells_stay_nan(cfg, params):
    """Dropouts must not be silently filled -- metrics run on real cells only."""
    xyz, _, _ = synth_frame(params)
    fit = fit_datum(xyz.astype(np.float64), cfg)
    proj = fit.frame.project(xyz.astype(np.float64))
    # Punch a hole, as a glassy low-texture face would.
    hole = (np.abs(proj[:, 0]) < 1.5) & (proj[:, 1] > 6) & (proj[:, 1] < 8)
    hm = rasterize(proj[~hole], cfg)

    assert np.isnan(hm.z).any()
    assert (hm.count[np.isnan(hm.z)] == 0).all()
    assert hm.fill_fraction < 1.0


def test_inpaint_fills_and_flags(cfg, params):
    xyz, _, _ = synth_frame(params)
    fit = fit_datum(xyz.astype(np.float64), cfg)
    proj = fit.frame.project(xyz.astype(np.float64))
    hole = (np.abs(proj[:, 0]) < 1.5) & (proj[:, 1] > 6) & (proj[:, 1] < 7)
    hm = rasterize(proj[~hole], cfg)

    filled = inpaint(hm)
    assert filled.inpainted is not None
    assert filled.inpainted.sum() == np.isnan(hm.z).sum()
    # Real cells must be untouched.
    real = ~filled.inpainted & np.isfinite(hm.z)
    np.testing.assert_allclose(filled.z[real], hm.z[real])
    assert np.isfinite(filled.z[filled.inpainted]).all()


def test_counts_track_point_density(cfg, params):
    xyz, _, _ = synth_frame(params)
    hm, _ = _map_of(xyz, cfg)
    assert hm.count.sum() > 0
    assert (hm.count[np.isfinite(hm.z)] > 0).all()


def test_temporal_variance_is_high_where_the_wave_moves(cfg, params):
    p = SynthParams(**{**params.__dict__, "n_points": 80_000})
    maps = []
    for xyz, _, _ in synth_sequence(8, p, phase_step=0.6, jitter_pitch_deg=0.3):
        hm, _ = _map_of(xyz, cfg)
        maps.append(hm)

    stack = temporal_average(maps, min_frames_per_cell=2)
    assert stack.window == 8

    lat = np.abs(np.meshgrid(stack.mean.lat_centers, stack.mean.fwd_centers)[0])
    centre = (lat < 2.0) & np.isfinite(stack.variance)
    flank = (lat > 7.0) & np.isfinite(stack.variance)

    # The wave train moves at the centreline; the flanks are near-still water.
    assert np.median(stack.std[centre]) > 4 * np.median(stack.std[flank])


def test_temporal_average_rejects_mismatched_grids(cfg, params):
    xyz, _, _ = synth_frame(params)
    hm, _ = _map_of(xyz, cfg)
    from wakepipe.raster import Heightmap
    other = Heightmap(hm.z[:-1], hm.count[:-1], hm.lat_edges, hm.fwd_edges[:-1],
                      hm.cell_size)
    with pytest.raises(ValueError, match="share a grid"):
        temporal_average([hm, other])


def test_thin_cells_are_dropped(cfg, params):
    xyz, _, _ = synth_frame(params)
    hm, _ = _map_of(xyz, cfg)
    stack = temporal_average([hm, hm], min_frames_per_cell=5)
    assert np.isnan(stack.mean.z).all()
