"""Parameterised synthetic wake surfaces with independent ground truth.

The surface is built from an explicit shape model whose parameters map one-to-one
onto the Task 4 metrics: crest height, wavelength, face steepness, crest-line
curvature, wave width, pocket length and foam fraction.

Ground truth is derived here by dense evaluation of the *analytic* surface using
plain numpy -- deliberately NOT by calling `wakepipe.metrics`. A test comparing
the two is only meaningful if the two paths are independent.

Geometry, matching the real ZED export:
  world  = (lateral, forward, up), forward = downrange from the camera nadir
  camera = ZED IMAGE convention, X right, Y DOWN, Z forward
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .synth import SynthParams, world_to_camera  # noqa: F401  (shared transform)


@dataclass(frozen=True)
class WakeParams:
    """A wake surface built from a periodic asymmetric wave train.

    Along the wave-normal direction one period is a raised-cosine rise over
    `face_length` from trough to crest, then a raised-cosine fall over
    `back_length`. That makes the ground truth exact and closed-form:

        crest height (trough-to-crest) = crest_amp + trough_amp
        wavelength                     = face_length + back_length
        max front-face slope           = pi * (crest_amp + trough_amp)
                                         / (2 * face_length)

    Front-face steepness is therefore tuned by `face_length` independently of
    crest height, and asymmetry (face_length < back_length) gives the steep
    forward face of a real surf wave.
    """

    # --- shape ---------------------------------------------------------
    crest_amp: float = 0.35        # m above still water at the crest
    trough_amp: float = 0.25       # m below still water at the trough
    face_length: float = 1.8       # m, trough -> crest (sets steepness)
    back_length: float = 4.2       # m, crest -> next trough
    crest_forward: float = 6.0     # m downrange of the peak of the crest line
    curvature: float = 0.0         # m^-1; crest line fwd = crest_forward + c*lat^2
    width: float = 3.5             # m, lateral e-folding half-width of the envelope
    width_power: float = 2.0       # 2 = Gaussian; higher = flatter-topped
    peak_lat: float = 0.0          # m, lateral position of the wave peak

    # --- foam / pocket -------------------------------------------------
    pocket_length: float = 2.5     # m from the peak along the crest to whitewash
    whitewash_behind: float = 0.6  # m behind the crest where foam begins
    foam_enabled: bool = True

    # --- capture geometry ----------------------------------------------
    camera_height: float = 2.4     # m above still water
    pitch_deg: float = 25.0

    # --- sampling ------------------------------------------------------
    lat_range: tuple[float, float] = (-9.0, 9.0)
    fwd_range: tuple[float, float] = (2.0, 13.0)
    n_points: int = 250_000
    seed: int = 0

    # --- degradation ---------------------------------------------------
    noise_sigma: float = 0.004         # m
    range_noise_coeff: float = 0.0006  # m per m^2
    dropout_slope: float = 0.30        # |slope| above which dropout begins
    dropout_max: float = 0.85          # peak dropout probability on the steepest face

    @property
    def crest_height(self) -> float:
        return self.crest_amp + self.trough_amp

    @property
    def wavelength(self) -> float:
        return self.face_length + self.back_length

    @property
    def face_steepness(self) -> float:
        """Max |dh/d(forward)| on the front face, at the centreline."""
        return np.pi * self.crest_height / (2.0 * self.face_length)


def crest_line(lat: np.ndarray, p: WakeParams) -> np.ndarray:
    """Downrange position of the crest at each lateral station."""
    return p.crest_forward + p.curvature * (lat - p.peak_lat) ** 2


def envelope(lat: np.ndarray, p: WakeParams) -> np.ndarray:
    """Lateral amplitude envelope -- sets the usable wave width."""
    return np.exp(-np.abs((lat - p.peak_lat) / p.width) ** p.width_power)


def _profile(xi: np.ndarray, p: WakeParams) -> np.ndarray:
    """Wave profile against distance downrange of the crest (xi=0 at crest).

    Periodic with period `wavelength`; xi < 0 is the front face.
    """
    lam = p.wavelength
    # Wrap into [-face_length, back_length).
    x = np.mod(xi + p.face_length, lam) - p.face_length

    front = x < 0.0
    h = np.empty_like(x)
    # Rising front face: trough -> crest.
    t = np.clip((x[front] + p.face_length) / p.face_length, 0.0, 1.0)
    h[front] = -p.trough_amp + p.crest_height * 0.5 * (1 - np.cos(np.pi * t))
    # Falling back face: crest -> trough.
    t = np.clip(x[~front] / p.back_length, 0.0, 1.0)
    h[~front] = -p.trough_amp + p.crest_height * 0.5 * (1 + np.cos(np.pi * t))
    return h


def surface(lat: np.ndarray, fwd: np.ndarray, p: WakeParams) -> np.ndarray:
    """Analytic wake surface height (m) above still water."""
    xi = fwd - crest_line(lat, p)
    return envelope(lat, p) * _profile(xi, p)


def slope_forward(lat: np.ndarray, fwd: np.ndarray, p: WakeParams,
                  eps: float = 1e-3) -> np.ndarray:
    """dh/d(forward) by central difference on the analytic surface."""
    return (surface(lat, fwd + eps, p) - surface(lat, fwd - eps, p)) / (2 * eps)


def foam_mask(lat: np.ndarray, fwd: np.ndarray, p: WakeParams) -> np.ndarray:
    """Whitewash: the wave peels from the peak, and breaks behind the crest.

    Foam covers everything lateral of `pocket_length` from the peak, plus the
    region more than `whitewash_behind` downrange of the crest line.
    """
    if not p.foam_enabled:
        return np.zeros(np.shape(lat), dtype=bool)
    xi = fwd - crest_line(lat, p)
    beyond_pocket = (lat - p.peak_lat) > p.pocket_length
    broken = xi > p.whitewash_behind
    return beyond_pocket | broken


# ----------------------------------------------------------------------
# Ground truth -- computed from the analytic surface only.
# ----------------------------------------------------------------------

def ground_truth(
    p: WakeParams, *, n_lat: int = 361, n_fwd: int = 2001,
    lat_bounds: tuple[float, float] | None = None,
) -> dict:
    """Reference values for every Task 4 metric, from the noise-free surface.

    Computed by dense evaluation with plain numpy so it is independent of
    `wakepipe.metrics`.

    `lat_bounds` should be set to the metrics' `face_region.lateral` when
    comparing area-averaged quantities such as foam fraction, which otherwise
    average over different lateral spans.
    """
    lo, hi = lat_bounds if lat_bounds is not None else p.lat_range
    lat = np.linspace(lo, hi, n_lat)
    fwd = np.linspace(p.fwd_range[0], p.fwd_range[1], n_fwd)
    LAT, FWD = np.meshgrid(lat, fwd)
    H = surface(LAT, FWD, p)

    # Per-lateral-station crest and trough, restricted to the primary wave:
    # the trough immediately in front of the crest.
    crest_h = np.full(n_lat, np.nan)
    trough_h = np.full(n_lat, np.nan)
    crest_fwd = np.full(n_lat, np.nan)
    steep = np.full(n_lat, np.nan)

    for j in range(n_lat):
        col = H[:, j]
        cf = crest_line(np.array([lat[j]]), p)[0]
        if not (fwd[0] <= cf <= fwd[-1]):
            continue
        i_crest = int(np.argmin(np.abs(fwd - cf)))
        crest_h[j] = col[i_crest]
        crest_fwd[j] = fwd[i_crest]
        # Trough in front of the crest, within one face length.
        lo = np.searchsorted(fwd, cf - p.face_length)
        if i_crest > lo:
            trough_h[j] = col[lo:i_crest + 1].min()
            d = np.diff(col[lo:i_crest + 1]) / np.diff(fwd[lo:i_crest + 1])
            steep[j] = np.max(np.abs(d)) if d.size else np.nan

    env = envelope(lat, p)
    peak_env = env.max()
    usable = env >= 0.5 * peak_env
    width = float(lat[usable].max() - lat[usable].min()) if usable.any() else 0.0

    foam = foam_mask(LAT, FWD, p)
    # Restrict the face band to the usable width, matching how the metric
    # defines "on the face" (see metrics._pocket_and_foam).
    in_usable = np.broadcast_to(usable, LAT.shape)
    on_face = (
        (FWD >= crest_line(LAT, p) - p.face_length)
        & (FWD <= crest_line(LAT, p))
        & in_usable
    )

    return {
        "crest_height": float(np.nanmax(crest_h - trough_h)),
        "crest_height_centre": float(p.crest_height * envelope(
            np.array([p.peak_lat]), p)[0]),
        "face_steepness": float(np.nanmax(steep)),
        "wavelength": float(p.wavelength),
        "usable_width": width,
        "crest_curvature": float(p.curvature),
        "crest_forward_at_peak": float(p.crest_forward),
        "pocket_length": float(p.pocket_length),
        "foam_fraction_on_face": float(foam[on_face].mean()) if on_face.any() else 0.0,
        "has_wave": True,
    }


# ----------------------------------------------------------------------
# Point-cloud generation
# ----------------------------------------------------------------------

def wake_frame(
    p: WakeParams | None = None, *, rgb: bool = True, flat: bool = False,
    dropout: bool = True,
) -> tuple[np.ndarray, np.ndarray | None, dict]:
    """One synthetic wake frame in ZED IMAGE camera axes.

    `flat=True` gives still water (the negative control). Dropout removes points
    where the surface is steep, mimicking stereo failure on a glassy face.
    """
    p = p or WakeParams()
    rng = np.random.default_rng(p.seed)

    lat = rng.uniform(*p.lat_range, p.n_points)
    fwd = rng.uniform(*p.fwd_range, p.n_points)
    h = np.zeros_like(lat) if flat else surface(lat, fwd, p)

    if dropout and not flat and p.dropout_max > 0:
        s = np.abs(slope_forward(lat, fwd, p))
        excess = np.clip((s - p.dropout_slope) / max(p.dropout_slope, 1e-6), 0, 1)
        keep = rng.random(len(lat)) > (excess * p.dropout_max)
        lat, fwd, h = lat[keep], fwd[keep], h[keep]

    xyz = world_to_camera(lat, fwd, h, p)

    rng_m = np.linalg.norm(xyz, axis=1)
    sigma = p.noise_sigma + p.range_noise_coeff * rng_m ** 2
    direction = xyz / np.maximum(rng_m, 1e-6)[:, None]
    xyz = (xyz + direction * (rng.normal(size=len(xyz)) * sigma)[:, None]
           ).astype(np.float32)

    colours = None
    if rgb:
        foam = (np.zeros(len(lat), bool) if flat
                else foam_mask(lat, fwd, p))
        colours = np.empty((len(lat), 3), dtype=np.uint8)
        colours[:] = (38, 76, 122)          # water
        colours[foam] = (238, 243, 248)     # whitewash
        colours = (colours.astype(np.int16)
                   + rng.integers(-9, 10, colours.shape)).clip(0, 255).astype(np.uint8)

    truth = ground_truth(p) if not flat else {"has_wave": False}
    truth["n_points"] = int(len(xyz))
    return xyz, colours, truth


def wake_sequence(
    n_frames: int = 10,
    p: WakeParams | None = None,
    *,
    rgb: bool = True,
    flat: bool = False,
    jitter_pitch_deg: float = 0.4,
    drift: float = 0.03,
):
    """A held wake shape with per-frame boat rock and slight surface jitter.

    The wake shape is steady (a surf wake holds its form) while the boat rocks,
    so a per-frame datum fit is genuinely required. `drift` adds small
    frame-to-frame movement of the crest, which the variance map should show.
    """
    base = p or WakeParams()
    rng = np.random.default_rng(base.seed + 4242)
    for k in range(n_frames):
        fp = replace(
            base,
            seed=base.seed + k,
            pitch_deg=base.pitch_deg + float(rng.normal(0, jitter_pitch_deg)),
            crest_forward=base.crest_forward + float(rng.normal(0, drift)),
        )
        xyz, colours, truth = wake_frame(fp, rgb=rgb, flat=flat)
        truth["frame_id"] = k
        yield xyz, colours, truth
