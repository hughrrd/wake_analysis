"""Task 1 tests: schema sniffing, streaming ingest, store round-trip."""

import numpy as np
import pytest

from wakepipe.store import Manifest, convert, load_frame, voxel_downsample
from wakepipe.synth import SynthParams, synth_frame, synth_sequence, write_xyz
from wakepipe.xyz_reader import iter_frames, sniff_schema


@pytest.fixture
def seq_file(tmp_path, params):
    p = SynthParams(**{**params.__dict__, "n_points": 4000})
    frames = [(xyz, rgb) for xyz, rgb, _ in synth_sequence(5, p)]
    return write_xyz(tmp_path / "seq.xyz", frames, units="mm"), frames


def test_sniff_zed_schema(seq_file):
    path, _ = seq_file
    s = sniff_schema(path)
    assert s.delimiter == ","
    assert s.has_header
    assert s.columns == ["Frame", "X", "Y", "Z"]
    assert s.is_sequence and s.frame_col == "Frame"
    assert not s.has_rgb


def test_sniff_detects_rgb(tmp_path, params):
    p = SynthParams(**{**params.__dict__, "n_points": 500})
    frames = [(xyz, rgb) for xyz, rgb, _ in synth_sequence(2, p, rgb=True)]
    path = write_xyz(tmp_path / "rgb.xyz", frames)
    s = sniff_schema(path)
    assert s.has_rgb and s.rgb_cols == ("R", "G", "B")


def test_sniff_headerless(tmp_path, params):
    xyz, _, _ = synth_frame(SynthParams(**{**params.__dict__, "n_points": 50}))
    path = tmp_path / "bare.xyz"
    with open(path, "w") as fh:
        for r in xyz:
            fh.write(f"{r[0]:.4f},{r[1]:.4f},{r[2]:.4f}\n")
    s = sniff_schema(path)
    assert not s.has_header
    assert not s.is_sequence
    assert s.xyz_cols == ("x", "y", "z")


def test_stream_splits_frames_and_converts_units(seq_file):
    path, frames = seq_file
    got = list(iter_frames(path, unit_scale=1e-3, block_size=1 << 14))

    assert [f.frame_id for f in got] == [0, 1, 2, 3, 4]
    assert [len(f) for f in got] == [len(x) for x, _ in frames]
    # mm -> m round trip, within text precision
    np.testing.assert_allclose(got[0].xyz, frames[0][0], atol=1e-5)


def test_stream_is_block_size_invariant(seq_file):
    path, _ = seq_file
    small = list(iter_frames(path, block_size=1 << 12))
    large = list(iter_frames(path, block_size=1 << 24))
    assert [f.frame_id for f in small] == [f.frame_id for f in large]
    for a, b in zip(small, large):
        np.testing.assert_allclose(a.xyz, b.xyz)


def test_convert_round_trip_and_manifest(tmp_path, seq_file):
    path, frames = seq_file
    out = tmp_path / "run"
    man = convert(path, out, unit_scale=1e-3, voxel_size=0.05,
                  min_points_per_frame=100)

    assert man.meta["n_frames"] == 5
    assert man.meta["n_frames_ok"] == 5
    assert man.meta["has_rgb"] is False
    assert man.meta["throughput_MB_s"] > 0
    assert len(man.frames) == 5

    stored = load_frame(out / man.frames.loc[0, "path"])
    assert stored.frame_id == 0
    np.testing.assert_allclose(stored.xyz, frames[0][0], atol=1e-5)

    # Voxel store exists and is strictly smaller.
    assert (man.frames["n_points_voxel"] > 0).all()
    assert (man.frames["n_points_voxel"] < man.frames["n_points"]).all()
    assert len(list(man.paths(voxel=True))) == 5


def test_convert_preserves_rgb(tmp_path, params):
    p = SynthParams(**{**params.__dict__, "n_points": 800})
    frames = [(xyz, rgb) for xyz, rgb, _ in synth_sequence(2, p, rgb=True)]
    path = write_xyz(tmp_path / "rgb.xyz", frames)
    man = convert(path, tmp_path / "run", unit_scale=1e-3, voxel_size=0.05,
                  min_points_per_frame=10)

    assert man.meta["has_rgb"] is True
    frame = next(man.iter_frames())
    assert frame.rgb is not None
    assert frame.rgb.dtype == np.uint8
    np.testing.assert_array_equal(frame.rgb, frames[0][1])


def test_short_frame_is_flagged_not_dropped(tmp_path, params):
    """The real capture's last frame is truncated; it must be visible but excluded."""
    p = SynthParams(**{**params.__dict__, "n_points": 2000})
    frames = [(xyz, rgb) for xyz, rgb, _ in synth_sequence(3, p)]
    frames[-1] = (frames[-1][0][:50], None)          # truncate the last frame
    path = write_xyz(tmp_path / "trunc.xyz", frames)

    man = convert(path, tmp_path / "run", unit_scale=1e-3, voxel_size=None,
                  min_points_per_frame=500)
    assert man.meta["n_frames"] == 3
    assert man.meta["n_frames_ok"] == 2
    assert not man.frames.loc[2, "ok"]
    assert "only 50 points" in man.frames.loc[2, "reason"]
    assert len(man.ok_frames()) == 2


def test_max_frames_projects_full_file_time(tmp_path, seq_file):
    path, _ = seq_file
    man = convert(path, tmp_path / "run", unit_scale=1e-3, voxel_size=None,
                  min_points_per_frame=100, max_frames=2)
    assert man.meta["n_frames"] == 2
    assert man.meta["truncated_run"] is True
    assert man.meta["projected_full_file_s"] > 0


def test_voxel_downsample_averages_within_cells():
    xyz = np.array([[0.0, 0.0, 0.0], [0.01, 0.0, 0.0], [5.0, 5.0, 5.0]],
                   dtype=np.float32)
    out, rgb = voxel_downsample(xyz, None, 0.1)
    assert len(out) == 2
    assert rgb is None
    # The two co-located points collapse to their mean.
    assert np.isclose(out[:, 0].min(), 0.005, atol=1e-6)


def test_voxel_downsample_averages_colour():
    xyz = np.zeros((2, 3), dtype=np.float32)
    rgb = np.array([[0, 0, 0], [100, 200, 40]], dtype=np.uint8)
    out, out_rgb = voxel_downsample(xyz, rgb, 0.1)
    assert len(out) == 1
    np.testing.assert_array_equal(out_rgb[0], [50, 100, 20])
