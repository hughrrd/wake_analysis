import pytest

from wakepipe.config import load_config
from wakepipe.synth import SynthParams


@pytest.fixture
def cfg(tmp_path):
    """Default config, retargeted to the synthetic scene's smaller extent."""
    import yaml
    override = {
        "capture": {"units": "m", "up_axis": "-y", "forward_axis": "z"},
        "convert": {"min_points_per_frame": 1000, "voxel_size": None},
        "datum": {
            "ransac": {"iterations": 200, "subsample": 50_000},
            "roi": {"lateral_exclude": 6.0, "lateral_max": 10.0,
                    "forward_min": 2.0, "forward_max": 12.0},
        },
        "raster": {"cell_size": 0.10,
                   "bounds": {"forward": [2.0, 13.0], "lateral": [-8.0, 8.0]}},
        "temporal": {"window_frames": 8, "min_frames_per_cell": 2},
    }
    p = tmp_path / "cfg.yaml"
    p.write_text(yaml.safe_dump(override))
    return load_config(p)


@pytest.fixture
def params():
    return SynthParams(n_points=120_000, seed=7)
