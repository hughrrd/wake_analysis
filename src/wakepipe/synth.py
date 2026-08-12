"""Analytic synthetic wake generator for the test suite.

Produces point clouds in the same camera convention as the real ZED export
(X right, Y DOWN, Z forward, camera above the water pitched down), so tests
exercise the datum fit rather than sidestepping it. Every generator returns
its ground truth alongside the points.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class SynthParams:
    """Wake surface: h = A * cos(2*pi*fwd/lam + phase) * exp(-(lat/width)^2)."""

    amplitude: float = 0.55       # m, crest height at the centreline
    wavelength: float = 6.0       # m, longitudinal
    width: float = 4.0            # m, lateral e-folding half-width
    phase: float = 0.0            # rad

    camera_height: float = 2.4    # m above still water
    pitch_deg: float = 25.0       # downward tilt of the optical axis

    lat_range: tuple[float, float] = (-10.0, 10.0)
    fwd_range: tuple[float, float] = (1.0, 14.0)
    n_points: int = 200_000

    noise_sigma: float = 0.004    # m, range-independent
    range_noise_coeff: float = 0.0006  # m per m^2: ZED noise grows ~ z^2
    seed: int = 0

    # Foam appears where the surface is steep; only used when rgb=True.
    foam_slope: float = 0.35

    def ground_truth(self) -> dict:
        th = np.radians(self.pitch_deg)
        return {
            "normal": [0.0, -np.cos(th), -np.sin(th)],
            "camera_height": self.camera_height,
            "pitch_deg": self.pitch_deg,
            "amplitude": self.amplitude,
            "crest_height": 2 * self.amplitude,  # trough-to-crest
            "wavelength": self.wavelength,
        }


def surface_height(lat: np.ndarray, fwd: np.ndarray, p: SynthParams) -> np.ndarray:
    """Analytic still-water-referenced height at (lateral, forward), meters."""
    return (p.amplitude
            * np.cos(2 * np.pi * fwd / p.wavelength + p.phase)
            * np.exp(-(lat / p.width) ** 2))


def surface_slope(lat: np.ndarray, fwd: np.ndarray, p: SynthParams) -> np.ndarray:
    """Longitudinal slope dh/d(forward) -- the face steepness ground truth."""
    return (-p.amplitude * (2 * np.pi / p.wavelength)
            * np.sin(2 * np.pi * fwd / p.wavelength + p.phase)
            * np.exp(-(lat / p.width) ** 2))


def world_to_camera(lat, fwd, h, p: SynthParams) -> np.ndarray:
    """World (lateral, forward, up) -> ZED IMAGE camera axes (X right, Y down, Z fwd)."""
    th = np.radians(p.pitch_deg)
    dz = h - p.camera_height
    x_c = lat
    y_c = -fwd * np.sin(th) - dz * np.cos(th)
    z_c = fwd * np.cos(th) - dz * np.sin(th)
    return np.column_stack([x_c, y_c, z_c]).astype(np.float32)


def synth_frame(
    p: SynthParams | None = None, *, rgb: bool = False, flat: bool = False,
) -> tuple[np.ndarray, np.ndarray | None, dict]:
    """One synthetic frame. Returns (xyz camera-frame float32, rgb|None, truth).

    `flat=True` produces still water, for datum tests with a known exact plane.
    """
    p = p or SynthParams()
    rng = np.random.default_rng(p.seed)

    lat = rng.uniform(*p.lat_range, p.n_points)
    fwd = rng.uniform(*p.fwd_range, p.n_points)
    h = np.zeros_like(lat) if flat else surface_height(lat, fwd, p)

    xyz = world_to_camera(lat, fwd, h, p)

    # Stereo range noise along the viewing ray, growing with distance.
    rng_m = np.linalg.norm(xyz, axis=1)
    sigma = p.noise_sigma + p.range_noise_coeff * rng_m ** 2
    direction = xyz / np.maximum(rng_m, 1e-6)[:, None]
    xyz = (xyz + direction * (rng.normal(size=len(xyz)) * sigma)[:, None]
           ).astype(np.float32)

    colours = None
    if rgb:
        slope = np.zeros_like(lat) if flat else np.abs(surface_slope(lat, fwd, p))
        foam = slope > p.foam_slope
        colours = np.empty((len(lat), 3), dtype=np.uint8)
        colours[:] = (40, 80, 130)                       # water
        colours[foam] = (240, 245, 250)                  # whitewash
        colours = (colours.astype(np.int16)
                   + rng.integers(-8, 9, colours.shape)).clip(0, 255).astype(np.uint8)

    truth = p.ground_truth()
    truth["flat"] = flat
    return xyz, colours, truth


def synth_sequence(
    n_frames: int = 12,
    p: SynthParams | None = None,
    *,
    phase_step: float = 0.45,
    rgb: bool = False,
    jitter_pitch_deg: float = 0.4,
):
    """A moving wave train: phase advances per frame and the boat rocks slightly.

    The pitch jitter is what makes the per-frame datum fit meaningful -- without
    it, a single global plane would do.
    """
    base = p or SynthParams()
    rng = np.random.default_rng(base.seed + 991)
    for k in range(n_frames):
        fp = SynthParams(**{**base.__dict__,
                            "phase": base.phase + k * phase_step,
                            "pitch_deg": base.pitch_deg
                            + float(rng.normal(0, jitter_pitch_deg)),
                            "seed": base.seed + k})
        xyz, colours, truth = synth_frame(fp, rgb=rgb)
        truth["frame_id"] = k
        yield xyz, colours, truth


def write_xyz(
    path: str | Path,
    frames,
    *,
    units: str = "mm",
    header: bool = True,
) -> Path:
    """Write frames to a ZED-style CSV, for exercising the real ingest path."""
    scale = 1000.0 if units == "mm" else 1.0
    path = Path(path)
    with open(path, "w") as fh:
        first = True
        for frame_id, (xyz, colours) in enumerate(frames):
            if first and header:
                cols = "Frame,X,Y,Z" + (",R,G,B" if colours is not None else "")
                fh.write(cols + "\n")
                first = False
            arr = np.asarray(xyz, dtype=np.float64) * scale
            if colours is None:
                for row in arr:
                    fh.write(f"{frame_id},{row[0]:.4f},{row[1]:.4f},{row[2]:.4f}\n")
            else:
                for row, c in zip(arr, colours):
                    fh.write(f"{frame_id},{row[0]:.4f},{row[1]:.4f},{row[2]:.4f},"
                             f"{c[0]},{c[1]},{c[2]}\n")
    return path
