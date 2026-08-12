"""wakepipe -- stereo-vision wake measurement post-processing."""

from .config import Config, load_config
from .datum import PlaneFit, PlaneFrame, fit_datum, fit_plane_ransac
from .raster import Heightmap, TemporalStack, rasterize, temporal_average
from .store import Manifest, convert, load_frame, voxel_downsample
from .xyz_reader import Frame, XyzSchema, iter_frames, sniff_schema

__version__ = "0.1.0"

__all__ = [
    "Config", "load_config",
    "Frame", "XyzSchema", "iter_frames", "sniff_schema",
    "Manifest", "convert", "load_frame", "voxel_downsample",
    "PlaneFit", "PlaneFrame", "fit_datum", "fit_plane_ransac",
    "Heightmap", "TemporalStack", "rasterize", "temporal_average",
]
