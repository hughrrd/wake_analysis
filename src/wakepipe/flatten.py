"""Optional calibration-correction ("flatten") stage between datum and heightmap.

The 2026-08-26 single-frame ZED capture (docs/findings/2026-08-26-single-frame.md)
carries a per-image-column elevation-angle error: water read through the right
half of the image is lifted by up to ~0.15 rad, scaling linearly with range.
This module fits that error as

    h_err = theta(u) * range

where u is the camera-frame azimuth (the image column, in radians about the
optical axis) and theta is a low-order polynomial. The fit uses only water
that should be flat -- outside a configurable wake box, inside a forward band
-- with Huber-weighted robust regression so the wake and dropouts cannot pull
it. The correction is then subtracted from every point, wake included.

This is a CALIBRATION PATCH, not a measurement: it is off by default
(`flatten.enabled`), every run that uses it is flagged
`calibration_corrected`, and the fitted model, fit region and before/after
residuals are persisted to flatten.json beside datum.parquet.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .config import Config

FLATTEN_FILE = "flatten.json"


def flatten_enabled(cfg: Config) -> bool:
    """Whether the config asks for the flatten stage (absent section = off)."""
    section = cfg.data.get("flatten") or {}
    return bool(section.get("enabled", False))


def camera_azimuth(xyz: np.ndarray, cfg: Config) -> np.ndarray:
    """Horizontal image angle (radians) of each raw camera-frame point.

    Built from the config axes: right = forward x up, i.e. CAMERA-RIGHT
    positive for both supported ZED conventions. This is deliberately an
    image-space axis (the calibration error lives in the image), so it does
    NOT flip with capture.camera_facing; for the aft-facing wake mount,
    positive azimuth is the boat's port side.
    """
    f = cfg.forward_vector()
    right = np.cross(f, cfg.up_vector())
    right /= np.linalg.norm(right)
    return np.arctan2(xyz @ right, xyz @ f)


@dataclass
class FlattenModel:
    """Fitted theta(u): elevation-angle error per image column.

    `coeffs[k]` multiplies (azimuth / u_scale)**k; u_scale keeps the
    polynomial conditioned on ~[-1, 1].
    """

    coeffs: list[float]
    u_scale: float
    diagnostics: dict = field(default_factory=dict)

    def theta(self, azimuth: np.ndarray) -> np.ndarray:
        """Elevation-angle error (radians) at the given image azimuth."""
        un = np.asarray(azimuth, dtype=np.float64) / self.u_scale
        out = np.zeros_like(un)
        for k, c in enumerate(self.coeffs):
            out += c * un ** k
        return out

    def correction(self, azimuth: np.ndarray, range_m: np.ndarray) -> np.ndarray:
        """Height to SUBTRACT from datum-frame heights, in metres."""
        return self.theta(azimuth) * np.asarray(range_m, dtype=np.float64)

    def save(self, run_dir: str | Path) -> Path:
        path = Path(run_dir) / FLATTEN_FILE
        with open(path, "w") as fh:
            json.dump({"coeffs": self.coeffs, "u_scale": self.u_scale,
                       "diagnostics": self.diagnostics}, fh, indent=2,
                      default=float)
        return path

    @classmethod
    def load(cls, run_dir: str | Path) -> "FlattenModel":
        path = Path(run_dir) / FLATTEN_FILE
        if not path.exists():
            raise RuntimeError(
                f"flatten.enabled is set but {path} does not exist -- "
                "run `wakepipe flatten` after `wakepipe datum`"
            )
        with open(path) as fh:
            d = json.load(fh)
        return cls(coeffs=list(d["coeffs"]), u_scale=float(d["u_scale"]),
                   diagnostics=d.get("diagnostics", {}))


def _huber_polyfit(
    un: np.ndarray, rng: np.ndarray, h: np.ndarray,
    *, degree: int, delta: float, iterations: int,
) -> np.ndarray:
    """Fit h ~ sum_k c_k * un**k * rng by Huber-weighted IRLS.

    No intercept: the error must vanish at range 0, so flat water anchors the
    model and an offset cannot fight the datum.
    """
    A = np.column_stack([rng * un ** k for k in range(degree + 1)])
    w = np.ones(len(h))
    coef = np.zeros(degree + 1)
    for _ in range(max(1, iterations)):
        sw = np.sqrt(w)[:, None]
        coef, *_ = np.linalg.lstsq(A * sw, h * sw[:, 0], rcond=None)
        r = np.abs(h - A @ coef)
        w = np.where(r > delta, delta / np.maximum(r, 1e-12), 1.0)
    return coef


def fit_region_mask(proj: np.ndarray, fcfg: dict) -> np.ndarray:
    """Flat-water cells: outside the wake box, inside the forward band."""
    lat, fwd = proj[:, 0], proj[:, 1]
    region = fcfg["fit_region"]
    outside_wake = (np.abs(lat) > region["wake_lat_exclude"]) \
        | (fwd > region["wake_fwd_max"])
    return outside_wake & (fwd >= region["fwd_min"]) & (fwd <= region["fwd_max"])


def _band_medians(
    proj: np.ndarray, values: np.ndarray, *, fwd_lo: float = 8.0,
    fwd_hi: float = 18.0, centres=range(-8, 9, 2), halfwidth: float = 1.0,
) -> dict[str, float | None]:
    """Median of `values` per far-field lateral band, for validation."""
    lat, fwd = proj[:, 0], proj[:, 1]
    m0 = (fwd >= fwd_lo) & (fwd <= fwd_hi)
    out: dict[str, float | None] = {}
    for c in centres:
        m = m0 & (np.abs(lat - c) <= halfwidth)
        out[f"{c:+d}"] = float(np.median(values[m])) if m.sum() >= 200 else None
    return out


def fit_flatten(
    xyz: np.ndarray, proj: np.ndarray, cfg: Config,
) -> FlattenModel:
    """Fit theta(u) on the flat-water region of one (pooled) frame.

    `xyz` is raw camera-frame points, `proj` the matching datum-frame
    (lateral, forward, height) from the run's own plane fit.
    """
    fcfg = cfg.section("flatten")
    az = camera_azimuth(xyz, cfg)
    rng = np.linalg.norm(xyz, axis=1)
    h = proj[:, 2]

    mask = fit_region_mask(proj, fcfg)
    n_fit = int(mask.sum())
    if n_fit < 5000:
        raise RuntimeError(
            f"flatten: only {n_fit} flat-water points in the fit region -- "
            "not enough to constrain theta(u); widen flatten.fit_region"
        )

    u_scale = float(np.max(np.abs(az[mask])))
    if u_scale <= 0:
        raise RuntimeError("flatten: degenerate azimuth extent")

    coef = _huber_polyfit(
        az[mask] / u_scale, rng[mask], h[mask],
        degree=int(fcfg["poly_degree"]), delta=float(fcfg["huber_delta"]),
        iterations=int(fcfg["iterations"]),
    )
    model = FlattenModel(coeffs=[float(c) for c in coef], u_scale=u_scale)

    corr = model.correction(az, rng)
    pre = float(np.sqrt(np.mean(h[mask] ** 2)))
    post = float(np.sqrt(np.mean((h[mask] - corr[mask]) ** 2)))

    # Correction magnitude at reference points (median over points nearby).
    def _at(lat0: float, fwd0: float) -> float | None:
        near = (np.abs(proj[:, 0] - lat0) < 0.5) & (np.abs(proj[:, 1] - fwd0) < 0.5)
        return float(np.median(corr[near])) if near.sum() >= 50 else None

    region = fcfg["fit_region"]
    le, fm = region["wake_lat_exclude"], region["wake_fwd_max"]
    box = (np.abs(proj[:, 0]) <= le) & (proj[:, 1] <= fm) \
        & (proj[:, 1] >= region["fwd_min"])

    model.diagnostics = {
        "fit_region": (f"|lat|>{le:g} m or fwd>{fm:g} m, "
                       f"fwd {region['fwd_min']:g}-{region['fwd_max']:g} m"),
        "n_fit_points": n_fit,
        "poly_degree": int(fcfg["poly_degree"]),
        "pre_rms_m": pre,
        "post_rms_m": post,
        "correction_at": {
            f"lat-{le:g}_fwd5": _at(-le, 5.0),
            f"lat+{le:g}_fwd5": _at(+le, 5.0),
            f"lat0_fwd{fm:g}": _at(0.0, fm),
        },
        "correction_in_wake_box": {
            "min_m": float(corr[box].min()) if box.any() else None,
            "max_m": float(corr[box].max()) if box.any() else None,
            "median_m": float(np.median(corr[box])) if box.any() else None,
        },
        "band_medians_pre": _band_medians(proj, h),
        "band_medians_post": _band_medians(proj, h - corr),
    }
    return model
