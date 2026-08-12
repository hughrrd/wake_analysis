"""Config parsing, including the axis-sign and fps traps."""

import numpy as np
import pytest
import yaml

from wakepipe.config import ConfigError, load_config, parse_axis


def _cfg(tmp_path, override):
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump(override))
    return load_config(p)


def test_defaults_use_zed_image_convention():
    cfg = load_config()
    assert cfg.section("capture", "up_axis") == "-y"
    np.testing.assert_array_equal(cfg.up_vector(), [0, -1, 0])
    np.testing.assert_array_equal(cfg.forward_vector(), [0, 0, 1])
    assert cfg.unit_scale == pytest.approx(1e-3)


@pytest.mark.parametrize("spec,expected", [
    ("y", (1, 1.0)), ("+y", (1, 1.0)), ("-y", (1, -1.0)),
    ("Z", (2, 1.0)), ("-x", (0, -1.0)),
])
def test_parse_axis(spec, expected):
    assert parse_axis(spec) == expected


def test_parse_axis_rejects_junk():
    with pytest.raises(ConfigError, match="axis must be"):
        parse_axis("up")


def test_override_merges_over_defaults(tmp_path):
    cfg = _cfg(tmp_path, {"raster": {"cell_size": 0.05}})
    assert cfg.section("raster", "cell_size") == 0.05
    # untouched keys survive the merge
    assert cfg.section("raster", "bounds", "forward") == [1.0, 14.0]
    assert cfg.section("datum", "ransac", "threshold") == 0.03


def test_bad_units_rejected(tmp_path):
    with pytest.raises(ConfigError, match="capture.units"):
        _cfg(tmp_path, {"capture": {"units": "furlongs"}})


def test_window_seconds_requires_fps(tmp_path):
    """The .xyz export has no timestamps, so this must fail loudly."""
    cfg = _cfg(tmp_path, {"capture": {"fps": None},
                          "temporal": {"window_frames": None,
                                       "window_seconds": 5.0}})
    with pytest.raises(ConfigError, match="requires capture.fps"):
        cfg.window_frames()


def test_window_seconds_converts_with_fps(tmp_path):
    cfg = _cfg(tmp_path, {"capture": {"fps": 30},
                          "temporal": {"window_frames": None,
                                       "window_seconds": 5.0}})
    assert cfg.window_frames() == 150


def test_window_frames_used_directly(tmp_path):
    cfg = _cfg(tmp_path, {"temporal": {"window_frames": 42,
                                       "window_seconds": None}})
    assert cfg.window_frames() == 42


def test_both_windows_set_is_an_error(tmp_path):
    cfg = _cfg(tmp_path, {"capture": {"fps": 30},
                          "temporal": {"window_frames": 10,
                                       "window_seconds": 5.0}})
    with pytest.raises(ConfigError, match="exactly one"):
        cfg.window_frames()
