"""Task 4: wave metrics from a (mean) heightmap.

Everything here operates on real data cells only. NaN dropout cells are carried
through every reduction as NaN and excluded from statistics; a `Heightmap` whose
`inpainted` mask is set is rejected outright, because an inpainted cell is a
guess about exactly the surface being measured.

Every metric reports a confidence flag. On calm water the wave detector finds no
crest with sufficient prominence and the metrics come back absent rather than
reporting whatever the noise floor happened to produce.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field, asdict

import numpy as np
import pandas as pd

from .config import Config
from .raster import Heightmap


class InpaintedDataError(ValueError):
    """Raised when metrics are asked to consume interpolated cells."""


@dataclass
class SectionMetrics:
    """Per-lateral-cross-section wave measurements. NaN where undetected."""

    lateral: float
    crest_height: float = np.nan      # m, trough-to-crest (detection trough)
    crest_forward: float = np.nan     # m, downrange position of the crest
    crest_elevation: float = np.nan   # m, crest height above datum
    trough_forward: float = np.nan    # detection trough (within one face length)
    trough_elevation: float = np.nan
    # Transom-bounded trough: the minimum between the transom (or window
    # start when capture.transom_offset_m is null) and the crest.
    trough_depth: float = np.nan          # m BELOW datum, positive down
    trough_depth_forward: float = np.nan  # m, its downrange position
    face_height: float = np.nan           # m, crest elevation - trough elevation
    # Mean slope of the face: face_height / horizontal distance trough->crest.
    face_steepness: float = np.nan
    # The old gradient-based measure: max |dh/dfwd| on the face, corrected to
    # the local crest normal at the summary level.
    steepness_datum: float = np.nan
    prominence: float = np.nan
    valid_fraction: float = np.nan
    detected: bool = False
    reason: str = ""


@dataclass
class RunMetrics:
    """Whole-run summary.

    `measurement_confidence` (high | medium | low | none) describes how much
    to trust the NUMBERS -- capture and processing quality -- not how good
    the wave is. It is always accompanied by its reason.
    """

    has_wave: bool
    measurement_confidence: str
    measurement_confidence_reason: str = ""
    crest_height: float = np.nan          # m, at the peak of the wave
    crest_height_median: float = np.nan   # m, across detected sections
    face_height_median: float = np.nan    # m, crest-to-(transom-bounded)-trough
    trough_depth_median: float = np.nan   # m below datum, positive down
    face_steepness: float = np.nan        # face height / trough->crest run
    steepness_datum: float = np.nan       # old gradient measure, crest normal
    wavelength: float = np.nan            # along the local crest normal
    usable_width: float = np.nan
    crest_curvature: float = np.nan
    crest_forward_at_peak: float = np.nan
    crest_line_rms: float = np.nan
    # Median |downrange step| between adjacent sections. Kept for continuity;
    # it no longer gates anything (a curved crest steps by its V angle).
    crest_step_median: float = np.nan
    # The smoothness gate's fitted crest-line model.
    crest_fit_kind: str = ""              # "quadratic" | "v"
    crest_fit_params: list = field(default_factory=list)
    crest_fit_rms: float = np.nan         # m, residual to the fitted model
    crest_sign_run: int = 0               # longest same-sign residual run
    crest_angle_deg: float = np.nan       # half-angle of the V from the track
    crest_vertex_lateral: float = np.nan  # m, signed (starboard +) V vertex
    surf_side: str = "none"               # capture.surf_side
    # Per-side (starboard/port) crest statistics plus surf/non-surf ratios.
    per_side: dict = field(default_factory=dict)
    # Curl indicators (provisional, never gates): per-side max face slope and
    # lip-over-face bimodality fraction from the raw point store.
    curl: dict = field(default_factory=dict)
    cleanliness_std: float = np.nan       # m, mean temporal std over the face
    pocket_length: float = np.nan         # m, arc length along the crest
    foam_fraction_on_face: float = np.nan
    n_sections: int = 0
    n_detected: int = 0
    face_fill_fraction: float = np.nan
    confidence_cap: str = ""              # which rule capped the confidence
    # Audit of every gate that can flip has_wave or degrade confidence:
    # {gate, value, op, threshold, passed, config_key, affects}.
    gates: list = field(default_factory=list)
    flags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


# ----------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------

def _nan_smooth(y: np.ndarray, window: int) -> np.ndarray:
    """Moving average that ignores NaN and keeps NaN where no data is in range."""
    if window <= 1:
        return y.astype(np.float64)
    k = int(window) | 1  # force odd
    pad = k // 2
    v = np.where(np.isfinite(y), y, 0.0).astype(np.float64)
    m = np.isfinite(y).astype(np.float64)
    kern = np.ones(k)
    num = np.convolve(np.pad(v, pad, mode="edge"), kern, mode="valid")
    den = np.convolve(np.pad(m, pad, mode="edge"), kern, mode="valid")
    out = np.divide(num, den, out=np.full_like(num, np.nan), where=den > 0)
    return out


def _nan_gradient(y: np.ndarray, dx: float) -> np.ndarray:
    """Central-difference gradient that yields NaN wherever a neighbour is NaN."""
    g = np.full_like(y, np.nan, dtype=np.float64)
    g[1:-1] = (y[2:] - y[:-2]) / (2 * dx)
    return g


def _section_columns(hm: Heightmap, cfg: Config) -> list[tuple[float, np.ndarray]]:
    """Lateral stations, each a longitudinal height profile averaged over a strip."""
    m = cfg.section("metrics")
    lat0, lat1 = m["face_region"]["lateral"]
    spacing = float(m["section_spacing"])
    half = float(m["section_halfwidth"])

    stations = np.arange(lat0, lat1 + 1e-9, spacing)
    out = []
    for s in stations:
        sel = np.abs(hm.lat_centers - s) <= half
        if not sel.any():
            continue
        block = hm.z[:, sel]
        # All-NaN rows are expected wherever the strip is fully occluded.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            prof = np.where(np.isfinite(block), block, np.nan)
            col = np.nanmedian(prof, axis=1) if prof.size else np.array([])
        out.append((float(s), col.astype(np.float64)))
    return out


def _forward_window(hm: Heightmap, cfg: Config) -> np.ndarray:
    f0, f1 = cfg.section("metrics")["face_region"]["forward"]
    return (hm.fwd_centers >= f0) & (hm.fwd_centers <= f1)


# ----------------------------------------------------------------------
# per-section detection
# ----------------------------------------------------------------------

def measure_section(
    lateral: float, profile: np.ndarray, fwd: np.ndarray, cfg: Config,
    *, search: tuple[float, float] | None = None,
) -> SectionMetrics:
    """Locate the crest and the trough in front of it in one cross-section.

    The crest is the highest point whose prominence against the trough ahead of
    it clears `metrics.min_prominence`; the face is the span between them.

    `search` restricts where the crest may lie (downrange metres). A wake is a
    periodic train, so without this an off-centre section where the envelope has
    decayed can lock onto a neighbouring period's crest and corrupt the crest
    line. `_track_crest` uses it to follow one ridge across the wave.
    """
    m = cfg.section("metrics")
    out = SectionMetrics(lateral=lateral)
    if profile.size == 0:
        out.reason = "empty section"
        return out

    valid = np.isfinite(profile)
    out.valid_fraction = float(valid.mean())
    if out.valid_fraction < float(m["min_valid_fraction"]):
        out.reason = f"only {out.valid_fraction:.0%} of cells valid"
        return out

    sm = _nan_smooth(profile, int(m["smooth_window"]))
    if not np.isfinite(sm).any():
        out.reason = "no finite cells after smoothing"
        return out

    dx = float(fwd[1] - fwd[0])
    max_face = float(m["max_face_length"])

    window = sm
    offset = 0
    if search is not None:
        sel = np.flatnonzero((fwd >= search[0]) & (fwd <= search[1]))
        if sel.size == 0 or not np.isfinite(sm[sel]).any():
            out.reason = "no valid cells in the crest search window"
            return out
        offset = int(sel[0])
        window = sm[sel]

    i_crest = offset + int(np.nanargmax(window))
    crest_h = float(sm[i_crest])

    # Search for the trough ahead of (nearer than) the crest, within one face.
    lo = max(0, i_crest - int(round(max_face / dx)))
    if i_crest <= lo:
        out.reason = "crest at the near edge of the search window"
        return out
    ahead = sm[lo:i_crest + 1]
    if not np.isfinite(ahead).any():
        out.reason = "no valid cells ahead of the crest"
        return out
    i_trough = lo + int(np.nanargmin(ahead))
    trough_h = float(sm[i_trough])

    prominence = crest_h - trough_h
    out.prominence = prominence
    out.crest_forward = float(fwd[i_crest])
    out.crest_elevation = crest_h
    out.trough_forward = float(fwd[i_trough])
    out.trough_elevation = trough_h
    out.crest_height = prominence

    if prominence < float(m["min_prominence"]):
        out.reason = (f"prominence {prominence * 100:.1f} cm below "
                      f"{float(m['min_prominence']) * 100:.1f} cm threshold")
        return out
    if i_trough >= i_crest:
        out.reason = "trough not ahead of crest"
        return out

    # Gradient-based steepness (steepness_datum): steepest descent between
    # trough and crest. The gradient is only trusted where the
    # central-difference stencil sits on cells that held real points --
    # smoothing spans small holes, and a slope measured across a gap is a
    # slope measured on interpolation.
    face = sm[i_trough:i_crest + 1]
    real = np.isfinite(profile)[i_trough:i_crest + 1]
    grad = _nan_gradient(face, dx)
    if grad.size > 2:
        supported = np.zeros_like(grad, dtype=bool)
        supported[1:-1] = real[:-2] & real[2:]
        grad = np.where(supported, grad, np.nan)
    if np.isfinite(grad).any():
        out.steepness_datum = float(np.nanmax(np.abs(grad)))

    # Transom-bounded trough: the deepest point between the transom (where
    # known) and the crest. face_height and the headline face_steepness --
    # face height over the horizontal trough->crest distance -- are measured
    # from it: that drop is what a rider actually crosses.
    transom = cfg.data.get("capture", {}).get("transom_offset_m")
    lo2 = 0
    if transom is not None:
        lo2 = int(np.searchsorted(fwd, float(transom)))
    lo2 = min(lo2, max(i_crest - 1, 0))
    behind = sm[lo2:i_crest + 1]
    if np.isfinite(behind).any():
        i_deep = lo2 + int(np.nanargmin(behind))
        out.trough_depth = float(-sm[i_deep])
        out.trough_depth_forward = float(fwd[i_deep])
        out.face_height = float(sm[i_crest] - sm[i_deep])
        run_m = (i_crest - i_deep) * dx
        if run_m > 0:
            out.face_steepness = out.face_height / run_m

    out.detected = True
    return out


def _first_crest(sm: np.ndarray, fwd: np.ndarray, cfg: Config) -> float:
    """Downrange position of the first substantial crest behind the boat.

    A wake is a train of waves, so "the highest point in the window" is
    ambiguous: successive crests have near-equal height and noise decides which
    wins, which can land the anchor on a crest clipped by the window edge. The
    wave that matters is the first one astern that clears the prominence
    threshold and sits clear of both window edges.
    """
    m = cfg.section("metrics")
    min_prom = float(m["min_prominence"])
    margin = float(m["edge_margin"])
    lo_ok, hi_ok = fwd[0] + margin, fwd[-1] - margin

    finite = np.flatnonzero(np.isfinite(sm))
    if finite.size == 0:
        return np.nan
    start = int(finite[0])
    trough = peak = float(sm[start])
    trough_i = peak_i = start

    for i in range(start, len(sm)):
        v = sm[i]
        if not np.isfinite(v):
            continue
        if v > peak:
            peak, peak_i = float(v), i
        if peak_i == trough_i and v < trough:
            trough = peak = float(v)
            trough_i = peak_i = i
        if (peak - v) >= min_prom and (peak - trough) >= min_prom:
            if lo_ok <= fwd[peak_i] <= hi_ok:
                return float(fwd[peak_i])
            trough = peak = float(v)      # clipped by an edge: keep scanning
            trough_i = peak_i = i
    return np.nan


def _track_crest(
    columns: list[tuple[float, np.ndarray]], fwd: np.ndarray, cfg: Config,
) -> list[SectionMetrics]:
    """Detect crests by following one ridge outward from the anchor section.

    The anchor is the strongest section's *first* crest (see `_first_crest`).
    Sections are then re-measured walking outward in both lateral directions,
    each constrained to a window around its neighbour's crest, so one ridge is
    followed across the wave instead of each section choosing independently.
    """
    m = cfg.section("metrics")
    half = float(m["crest_track_halfwidth"])

    free = [measure_section(lat, col, fwd, cfg) for lat, col in columns]
    if not any(s.detected for s in free):
        return free

    anchor_idx = max(range(len(free)),
                     key=lambda i: free[i].prominence if free[i].detected else -np.inf)
    sm = _nan_smooth(columns[anchor_idx][1], int(m["smooth_window"]))
    anchor_fwd = _first_crest(sm, fwd, cfg)
    if not np.isfinite(anchor_fwd):
        anchor_fwd = free[anchor_idx].crest_forward

    out = list(free)
    out[anchor_idx] = measure_section(
        columns[anchor_idx][0], columns[anchor_idx][1], fwd, cfg,
        search=(anchor_fwd - half, anchor_fwd + half))

    for direction in (1, -1):
        centre = anchor_fwd
        i = anchor_idx + direction
        while 0 <= i < len(columns):
            lat, col = columns[i]
            s = measure_section(lat, col, fwd, cfg,
                                search=(centre - half, centre + half))
            out[i] = s
            if s.detected:
                centre = s.crest_forward   # follow the ridge as it curves
            i += direction
    return out


def _crest_line_step(
    sections: list[SectionMetrics], spacing: float,
) -> float:
    """Median downrange movement of the crest between adjacent sections (m).

    A wave has a coherent crest: its downrange position varies smoothly across
    the wake. Noise crossing the prominence threshold does not -- on the real
    calm-water capture this reads 0.375 m per 0.25 m section against 0.050 m
    for a synthetic wave, which is what separates "a wave" from "some cells
    happened to clear the threshold".
    """
    if len(sections) < 3:
        return np.nan
    lat = np.array([s.lateral for s in sections])
    fwd = np.array([s.crest_forward for s in sections])
    order = np.argsort(lat)
    lat, fwd = lat[order], fwd[order]

    dl = np.diff(lat)
    df = np.abs(np.diff(fwd))
    adjacent = dl <= spacing * 1.5      # ignore gaps across undetected sections
    if adjacent.sum() < 2:
        return np.nan
    return float(np.median(df[adjacent] / dl[adjacent] * spacing))


@dataclass
class CrestFit:
    """Low-order model of the crest line fwd(lat), for the smoothness gate.

    A real wake crest is a V/horseshoe: its downrange position changes between
    sections by the V's angle, so the raw step magnitude cannot separate wake
    from noise. Smoothness can: a wake tracks a low-order curve tightly, calm
    water does not (0.16 m residual RMS on the 2026-08-26 wake against 0.51 m
    on the calm-water capture, with the same ~0.2-0.3 m raw steps).
    """

    kind: str                 # "quadratic" | "v"
    params: list[float]       # quadratic: [a, b, c]; v: [slope, lat0, offset]
    rms: float                # m, residual RMS of detected crests to the model
    resid: np.ndarray         # residuals ordered by lateral
    sign_run: int             # longest same-sign residual run

    def predict(self, lat: np.ndarray) -> np.ndarray:
        lat = np.asarray(lat, dtype=np.float64)
        if self.kind == "v":
            slope, lat0, off = self.params
            return off + slope * np.abs(lat - lat0)
        return np.polyval(self.params, lat)

    def slope(self, lat: np.ndarray) -> np.ndarray:
        """d(fwd)/d(lat) of the fitted crest line."""
        lat = np.asarray(lat, dtype=np.float64)
        if self.kind == "v":
            s, lat0, _ = self.params
            return s * np.sign(lat - lat0)
        a, b, _ = self.params
        return 2 * a * lat + b

    def angle_deg(self, lat_extent: tuple[float, float]) -> float:
        """Half-angle of the V, measured from the downrange (track) axis.

        90 deg = a straight transverse crest; small = a tight V. For the
        quadratic the arm slope is taken at the outermost detected laterals.
        """
        if self.kind == "v":
            arm = abs(self.params[0])
        else:
            arm = float(np.mean(np.abs(self.slope(np.array(lat_extent)))))
        return float(np.degrees(np.arctan2(1.0, arm)))

    def arc_length(self, lat_a: float, lat_b: float) -> float:
        """Length along the fitted crest between two laterals (m)."""
        lo, hi = sorted((float(lat_a), float(lat_b)))
        if hi - lo < 1e-9:
            return 0.0
        grid = np.linspace(lo, hi, 101)
        return float(np.trapezoid(np.sqrt(1.0 + self.slope(grid) ** 2), grid))


def _longest_sign_run(resid: np.ndarray, floor: float = 0.0) -> int:
    """Longest run of consecutive same-sign residuals (|r| <= floor breaks it).

    White jitter around a good fit flips sign often; a crest line wandering
    away from any smooth model stays on one side for long stretches.
    """
    best = cur = 0
    prev = 0.0
    for r in resid:
        s = 0.0 if abs(r) <= floor else np.sign(r)
        cur = cur + 1 if (s != 0 and s == prev) else (1 if s != 0 else 0)
        prev = s
        best = max(best, cur)
    return int(best)


def _fit_crest_model(
    lat: np.ndarray, fwd: np.ndarray, sign_floor: float = 0.0,
) -> CrestFit | None:
    """Fit a quadratic and a symmetric V to the crest points; keep the better.

    The V vertex `lat0` makes the model nonlinear, so it is grid-searched at
    5 cm resolution with (slope, offset) solved by least squares at each
    candidate. `sign_floor` (typically one raster cell) keeps quantization
    out of the sign-run statistic: crest positions snap to the grid, so a
    perfectly-tracked crest can sit a few millimetres to one side of the fit
    for many sections without wandering anywhere.
    """
    good = np.isfinite(lat) & np.isfinite(fwd)
    if good.sum() < 3:
        return None
    L, F = lat[good], fwd[good]
    order = np.argsort(L)
    L, F = L[order], F[order]

    qc = np.polyfit(L, F, 2)
    q_resid = F - np.polyval(qc, L)
    q_rms = float(np.sqrt(np.mean(q_resid ** 2)))

    v_best = None
    for lat0 in np.arange(L.min(), L.max() + 1e-9, 0.05):
        A = np.column_stack([np.abs(L - lat0), np.ones_like(L)])
        coef, *_ = np.linalg.lstsq(A, F, rcond=None)
        r = F - A @ coef
        rms = float(np.sqrt(np.mean(r ** 2)))
        if v_best is None or rms < v_best[0]:
            v_best = (rms, [float(coef[0]), float(lat0), float(coef[1])], r)

    if v_best is not None and v_best[0] < q_rms:
        rms, params, resid = v_best
        kind = "v"
    else:
        kind, params, rms, resid = "quadratic", [float(c) for c in qc], q_rms, q_resid
    return CrestFit(kind=kind, params=params, rms=rms, resid=resid,
                    sign_run=_longest_sign_run(resid, floor=sign_floor))


def _fit_crest_line(lat: np.ndarray, fwd: np.ndarray) -> tuple[float, float, float]:
    """Quadratic fit fwd = a*lat^2 + b*lat + c. Returns (curvature a, vertex, rms)."""
    good = np.isfinite(lat) & np.isfinite(fwd)
    if good.sum() < 3:
        return np.nan, np.nan, np.nan
    a, b, c = np.polyfit(lat[good], fwd[good], 2)
    resid = fwd[good] - np.polyval([a, b, c], lat[good])
    rms = float(np.sqrt(np.mean(resid ** 2)))
    vertex = float(-b / (2 * a)) if abs(a) > 1e-9 else np.nan
    return float(a), vertex, rms


def _estimate_wavelength(
    hm: Heightmap, cfg: Config, sections: list[SectionMetrics]
) -> float:
    """Longitudinal wavelength from the centreline profile's autocorrelation."""
    m = cfg.section("metrics")
    win = _forward_window(hm, cfg)
    centre = np.abs(hm.lat_centers) <= float(m["centreline_halfwidth"])
    if not centre.any() or not win.any():
        return np.nan
    block = hm.z[np.ix_(win, centre)]
    with np.errstate(invalid="ignore"):
        prof = np.nanmedian(np.where(np.isfinite(block), block, np.nan), axis=1)
    prof = _nan_smooth(prof, int(m["smooth_window"]))
    good = np.isfinite(prof)
    if good.sum() < 16:
        return np.nan

    y = prof[good] - np.nanmean(prof[good])
    dx = float(hm.fwd_centers[1] - hm.fwd_centers[0])
    ac = np.correlate(y, y, mode="full")[len(y) - 1:]
    if ac[0] <= 0:
        return np.nan
    ac = ac / ac[0]

    # First interior maximum after the autocorrelation dips below zero.
    below = np.flatnonzero(ac < 0)
    if below.size == 0:
        return np.nan
    start = int(below[0])
    if start >= len(ac) - 2:
        return np.nan
    tail = ac[start:]
    peak = start + int(np.argmax(tail))
    if peak <= start or peak >= len(ac) - 1:
        return np.nan
    return float(peak * dx)


def _usable_width(sections: list[SectionMetrics], fraction: float) -> float:
    """Lateral span over which crest height stays above `fraction` of its peak."""
    lat = np.array([s.lateral for s in sections])
    h = np.array([s.crest_height if s.detected else np.nan for s in sections])
    if not np.isfinite(h).any():
        return np.nan
    peak = np.nanmax(h)
    if not np.isfinite(peak) or peak <= 0:
        return np.nan
    good = np.isfinite(h) & (h >= fraction * peak)
    if good.sum() < 2:
        return np.nan
    return float(lat[good].max() - lat[good].min())


def _pocket_and_foam(
    hm: Heightmap, foam: np.ndarray | None, cfg: Config,
    sections: list[SectionMetrics], crest_fit: "CrestFit | None" = None,
) -> tuple[float, float]:
    """Pocket length (peak along the crest to whitewash onset) and face foam fraction.

    With a fitted crest model the pocket is the ARC LENGTH along the curved
    crest, not its lateral projection -- a rider rides the crest, not the
    lateral axis. Returns (nan, nan) when no colour is available.
    """
    if foam is None:
        return np.nan, np.nan
    m = cfg.section("metrics")
    thresh = float(m["foam"]["cell_fraction"])

    detected = [s for s in sections if s.detected]
    if not detected:
        return np.nan, np.nan

    peak = max(detected, key=lambda s: s.crest_height)
    lat_c, fwd_c = hm.lat_centers, hm.fwd_centers
    pad = max(1, int(round(float(m["foam"]["sample_halfwidth"]) / hm.cell_size)))
    runlen = int(m["foam"]["onset_run"])

    def foam_at_crest(s: SectionMetrics) -> float:
        """Foam fraction in a small patch centred on this section's crest."""
        j = int(np.argmin(np.abs(lat_c - s.lateral)))
        i = int(np.argmin(np.abs(fwd_c - s.crest_forward)))
        patch = foam[max(0, i - pad):i + pad + 1, max(0, j - pad):j + pad + 1]
        patch = patch[np.isfinite(patch)]
        return float(patch.mean()) if patch.size else np.nan

    def onset_distance(side: int) -> float:
        """Distance from the peak to whitewash, walking one way along the crest.

        Onset is the first of `onset_run` consecutive foamy sections, so a
        single noisy cell cannot end the pocket early.
        """
        walk = [s for s in detected if side * (s.lateral - peak.lateral) >= 0]
        walk.sort(key=lambda s: side * s.lateral)
        foamy = [np.isfinite(v) and v >= thresh
                 for v in (foam_at_crest(s) for s in walk)]
        for k in range(len(walk) - runlen + 1):
            if all(foamy[k:k + runlen]):
                if crest_fit is not None:
                    return crest_fit.arc_length(peak.lateral, walk[k].lateral)
                return abs(walk[k].lateral - peak.lateral)
        return np.nan

    # A wave peels one way, and which lateral sign that is depends on the
    # capture, not on our axis convention -- so search both and take the
    # nearest whitewash.
    candidates = [d for d in (onset_distance(+1), onset_distance(-1))
                  if np.isfinite(d)]
    pocket = min(candidates) if candidates else np.nan

    # Foam fraction over the usable wave face only. Averaging over the
    # vanishing outer edges of the wave, where the surface is barely above the
    # detection threshold, is not a meaningful "foam on the face".
    peak_h = max(s.crest_height for s in detected)
    usable = [s for s in detected
              if s.crest_height >= float(m["usable_width_fraction"]) * peak_h]
    vals = []
    for s in (usable or detected):
        j = int(np.argmin(np.abs(lat_c - s.lateral)))
        lo = int(np.argmin(np.abs(fwd_c - s.trough_forward)))
        hi = int(np.argmin(np.abs(fwd_c - s.crest_forward)))
        if hi <= lo:
            continue
        col = foam[lo:hi + 1, j]
        col = col[np.isfinite(col)]
        if col.size:
            vals.append((col >= thresh).mean())
    foam_frac = float(np.mean(vals)) if vals else np.nan
    return float(pocket) if np.isfinite(pocket) else np.nan, foam_frac


def _per_side_summary(
    detected: list[SectionMetrics], surf_side: str,
) -> dict:
    """Starboard/port crest statistics plus surf/non-surf ratios.

    Lateral is boat-starboard-positive (capture.camera_facing), so the split
    is a plain sign test; the centreline section (|lat| < 1 cm) joins neither.
    """
    def stats(secs: list[SectionMetrics]) -> dict:
        if not secs:
            return {"n_sections": 0}
        def med(vals):
            vals = [v for v in vals if np.isfinite(v)]
            return float(np.median(vals)) if vals else float("nan")
        peak = max(secs, key=lambda s: s.crest_height)
        return {
            "n_sections": len(secs),
            "peak_crest_height": float(peak.crest_height),
            "crest_forward_at_peak": float(peak.crest_forward),
            "median_crest_height": med([s.crest_height for s in secs]),
            "median_face_height": med([s.face_height for s in secs]),
            "median_trough_depth": med([s.trough_depth for s in secs]),
            "median_face_steepness": med([s.face_steepness for s in secs]),
            "max_face_slope": (max((s.steepness_datum for s in secs
                                    if np.isfinite(s.steepness_datum)),
                                   default=float("nan"))),
        }

    out = {
        "starboard": stats([s for s in detected if s.lateral > 1e-9]),
        "port": stats([s for s in detected if s.lateral < -1e-9]),
    }
    if surf_side in ("starboard", "port"):
        surf = out[surf_side]
        non = out["port" if surf_side == "starboard" else "starboard"]
        ratios = {}
        for key in ("peak_crest_height", "median_face_height",
                    "median_trough_depth", "median_face_steepness",
                    "max_face_slope"):
            a, b = surf.get(key, np.nan), non.get(key, np.nan)
            ratios[key] = (float(a / b)
                           if np.isfinite(a) and np.isfinite(b) and b != 0
                           else float("nan"))
        out["surf_over_nonsurf"] = ratios
    return out


def _curl_bimodality(
    points: np.ndarray, crest_fit: "CrestFit", lat_lo: float, lat_hi: float,
    *, band_halfwidth: float, gap: float, cell: float = 0.25,
    min_points: int = 30,
) -> dict[str, float]:
    """Fraction of crest-band cells whose heights split into two clusters.

    A curling lip puts points ABOVE the face at the same (lat, fwd): the
    heights in a cell near the crest separate into two groups more than `gap`
    apart. Reported per side as an indicator, never a gate.
    """
    lat, fwd, h = points[:, 0], points[:, 1], points[:, 2]
    near = (np.abs(fwd - crest_fit.predict(lat)) <= band_halfwidth) \
        & (lat >= lat_lo) & (lat <= lat_hi)
    out = {}
    for side, mask in (("starboard", near & (lat > 0)),
                       ("port", near & (lat < 0))):
        cells = np.floor(lat[mask] / cell).astype(np.int64)
        hh = h[mask]
        n_cells = n_split = 0
        for c in np.unique(cells):
            v = np.sort(hh[cells == c])
            if len(v) < min_points:
                continue
            n_cells += 1
            # Largest gap between consecutive heights, requiring a real
            # cluster (>=20% of points) on each side of the split.
            k0 = max(1, int(0.2 * len(v)))
            gaps = np.diff(v)[k0 - 1:len(v) - k0]
            if gaps.size and gaps.max() > gap:
                n_split += 1
        out[side] = float(n_split / n_cells) if n_cells else float("nan")
    return out


# ----------------------------------------------------------------------
# top level
# ----------------------------------------------------------------------

def compute_metrics(
    hm: Heightmap,
    cfg: Config,
    *,
    variance: np.ndarray | None = None,
    foam: np.ndarray | None = None,
    window_frames: int | None = None,
    calibration_corrected: bool = False,
    points_provider=None,
) -> tuple[RunMetrics, pd.DataFrame]:
    """Full Task 4 metric set. Returns (summary, per-section table).

    `window_frames` and `calibration_corrected` feed the confidence caps: a
    1-frame window can never exceed `low`, and a calibration-corrected run can
    never exceed `medium` (the binding rule is recorded in confidence_cap).
    """
    if hm.inpainted is not None and hm.inpainted.any():
        raise InpaintedDataError(
            "metrics must not run on an inpainted heightmap; "
            "inpainting is for visualisation only"
        )

    m = cfg.section("metrics")
    win = _forward_window(hm, cfg)
    fwd = hm.fwd_centers[win]

    columns = [(lat, col[win]) for lat, col in _section_columns(hm, cfg)]
    sections = _track_crest(columns, fwd, cfg)
    table = pd.DataFrame([asdict(s) for s in sections])
    detected = [s for s in sections if s.detected]

    lat_all = np.array([s.lateral for s in sections])
    face_fill = float(np.nanmean([s.valid_fraction for s in sections])) \
        if sections else np.nan

    flags: list[str] = []

    # ---- gate audit ----------------------------------------------------
    # Every check that can flip has_wave (or degrade confidence) is evaluated
    # up front and recorded -- name, measured value, threshold, pass/fail and
    # the config key that controls it -- then has_wave is decided ONCE. This
    # is deliberate structure: a stack of early returns hides the state of
    # every gate behind the first one that fires, which is how thresholds get
    # tuned one blocker at a time instead of against the whole picture.
    gates: list[dict] = []

    def gate(name: str, value: float, op: str, threshold: float,
             config_key: str, affects: str) -> bool:
        ok = bool(np.isfinite(value)
                  and (value <= threshold if op == "<=" else value >= threshold))
        gates.append({
            "gate": name, "value": (float(value) if np.isfinite(value)
                                    else float("nan")),
            "op": op, "threshold": float(threshold), "passed": ok,
            "config_key": config_key, "affects": affects,
        })
        return ok

    spacing = float(m["section_spacing"])
    step = _crest_line_step(detected, spacing) if detected else np.nan
    crest_fit = _fit_crest_model(
        np.array([s.lateral for s in detected]),
        np.array([s.crest_forward for s in detected]),
        sign_floor=float(hm.cell_size),
    ) if detected else None

    # The crest-fit tolerance is window-aware: single-frame surface texture is
    # exactly what the temporal average removes, so one frame gets a looser
    # tolerance. The 1-frame confidence cap already carries the caveat.
    single_frame = window_frames == 1
    rms_key = ("crest_fit_rms_max_single_frame" if single_frame
               else "crest_fit_rms_max")
    detect_ratio = len(detected) / max(len(sections), 1)
    cell = float(fwd[1] - fwd[0]) if len(fwd) > 1 else 0.0
    pinned = float(np.mean([
        s.crest_forward >= fwd[-1] - cell - 1e-9
        or s.crest_forward <= fwd[0] + cell + 1e-9
        for s in detected
    ])) if detected else np.nan
    line_rms_q = _fit_crest_line(
        np.array([s.lateral for s in detected]),
        np.array([s.crest_forward for s in detected]))[2] if detected else np.nan

    ok_any = gate("sections detected", float(len(detected)), ">=", 1.0,
                  "metrics.min_prominence (per section)", "has_wave")
    ok_frac = gate("detected fraction", detect_ratio, ">=",
                   float(m["crest_min_sections_fraction"]),
                   "metrics.crest_min_sections_fraction", "has_wave")
    ok_rms = gate("crest fit rms (m)",
                  crest_fit.rms if crest_fit else np.nan, "<=",
                  float(m[rms_key]),
                  f"metrics.{rms_key}"
                  + (" [1-frame window]" if single_frame else ""),
                  "has_wave")
    ok_run = gate("residual sign run",
                  float(crest_fit.sign_run) if crest_fit else np.nan, "<=",
                  float(m["crest_sign_run_max"]),
                  "metrics.crest_sign_run_max", "has_wave")
    ok_edge = gate("edge-pinned fraction", pinned, "<=",
                   float(m["max_edge_pinned_fraction"]),
                   "metrics.max_edge_pinned_fraction", "has_wave")
    gate("face fill", face_fill, ">=", float(m["min_valid_fraction"]),
         "metrics.min_valid_fraction", "confidence")
    gate("crest line rms, quadratic (m)", line_rms_q, "<=",
         float(m["max_crest_line_rms"]),
         "metrics.max_crest_line_rms", "confidence")

    if not ok_any:
        flags.append("no_wave_detected")
        return RunMetrics(
            has_wave=False, measurement_confidence="none",
            measurement_confidence_reason="no wave certified",
            n_sections=len(sections),
            n_detected=0, face_fill_fraction=face_fill,
            cleanliness_std=_cleanliness(hm, variance, cfg, sections),
            gates=gates, flags=flags,
        ), table

    if not (ok_frac and ok_rms and ok_run and ok_edge):
        # Name every failed gate, not just the first.
        if not ok_frac:
            flags.append(f"sparse_crest_line({detect_ratio:.0%}_of_sections)")
        if not ok_rms:
            flags.append(
                f"incoherent_crest_line(fit_rms={crest_fit.rms:.2f}m)"
                if crest_fit else "incoherent_crest_line(too_few_sections)")
        if not ok_run:
            flags.append(
                f"wandering_crest_line(sign_run={crest_fit.sign_run})")
        if not ok_edge:
            flags.append(
                f"crest_line_pinned_at_window_edge({pinned:.0%}_of_sections)")
        return RunMetrics(
            has_wave=False, measurement_confidence="none",
            measurement_confidence_reason="no wave certified",
            n_sections=len(sections),
            n_detected=len(detected), face_fill_fraction=face_fill,
            crest_step_median=step,
            crest_fit_kind=crest_fit.kind if crest_fit else "",
            crest_fit_params=list(crest_fit.params) if crest_fit else [],
            crest_fit_rms=crest_fit.rms if crest_fit else np.nan,
            crest_sign_run=crest_fit.sign_run if crest_fit else 0,
            cleanliness_std=_cleanliness(hm, variance, cfg, sections),
            gates=gates, flags=flags,
        ), table

    heights = np.array([s.crest_height for s in detected])
    crest_lat = np.array([s.lateral for s in detected])
    crest_fwd = np.array([s.crest_forward for s in detected])

    # A curved crest is oblique to the downrange axis, so gradients measured
    # along that axis understate the wave: the true face is crossed along the
    # LOCAL NORMAL to the fitted crest line. With crest slope s = d(fwd)/d(lat)
    # a downrange gradient is shallower than the normal gradient by
    # 1/sqrt(1+s^2), and successive (parallel) crests sit closer along the
    # normal than along the track by the same factor. Applies to the
    # gradient-based steepness_datum; the headline face_steepness is a plain
    # height-over-run ratio in the section plane.
    for s in detected:
        local = float(crest_fit.slope(np.array([s.lateral]))[0])
        if np.isfinite(s.steepness_datum):
            s.steepness_datum *= float(np.sqrt(1.0 + local ** 2))
    table = pd.DataFrame([asdict(s) for s in sections])

    # Steepness is reported where the wave is biggest, matching crest height.
    # Taking the max across all sections would instead report the noisiest
    # section: the maximum of ~40 noisy estimates is biased high.
    peak_h = float(np.nanmax(heights))

    def _core(attr: str) -> np.ndarray:
        core = [getattr(s, attr) for s in detected
                if s.crest_height >= float(m["steepness_core_fraction"]) * peak_h
                and np.isfinite(getattr(s, attr))]
        return np.array(core) if core else np.array(
            [getattr(s, attr) for s in detected])

    steep = _core("face_steepness")
    steep_old = _core("steepness_datum")

    wavelength = _estimate_wavelength(hm, cfg, sections)
    if np.isfinite(wavelength):
        strip = crest_lat[np.abs(crest_lat) <= float(m["centreline_halfwidth"])]
        if strip.size:
            s_med = float(np.median(np.abs(crest_fit.slope(strip))))
            wavelength *= 1.0 / np.sqrt(1.0 + s_med ** 2)

    curvature, vertex, line_rms = _fit_crest_line(crest_lat, crest_fwd)
    pocket, foam_frac = _pocket_and_foam(hm, foam, cfg, sections,
                                         crest_fit=crest_fit)

    if face_fill < float(m["min_valid_fraction"]):
        flags.append(f"low_fill({face_fill:.0%})")
    if foam is None:
        flags.append("no_rgb_pocket_and_foam_unavailable")
    if np.isfinite(line_rms) and line_rms > float(m["max_crest_line_rms"]):
        flags.append(f"ragged_crest_line(rms={line_rms:.2f}m)")
    if calibration_corrected:
        flags.append("calibration_corrected")

    # Measurement confidence -- how much to trust the NUMBERS, not how good
    # the wave is. Quality flags cap it at low as before; two structural
    # rules sit on top, in RunMetrics.confidence_cap so the report can name
    # them: a calibration-corrected run can never exceed medium (heights
    # include a fitted error model), and a 1-frame window can never exceed
    # low (no temporal evidence at all).
    quality = [f for f in flags if f != "calibration_corrected"]
    confidence = "high" if not quality else "low"
    rank = {"none": 0, "low": 1, "medium": 2, "high": 3}
    ceilings = []
    if calibration_corrected:
        ceilings.append(("medium", "calibration corrected"))
    if window_frames == 1:
        ceilings.append(("low", "1-frame window"))
    cap = ""
    if ceilings:
        level, name = min(ceilings, key=lambda c: rank[c[0]])
        if rank[level] <= rank[confidence]:
            # Recorded even when flags already sit at the ceiling: the rule is
            # a hard limit the reader should see next to the value.
            confidence, cap = level, name
    reasons = []
    if cap:
        reasons.append(cap)
    if calibration_corrected and cap != "calibration corrected":
        reasons.append("calibration corrected")
    if confidence == "low" and not cap and quality:
        reasons.extend(quality)
    reason = ", ".join(reasons) if reasons else "no caveats"

    surf_side = str(cfg.data.get("capture", {}).get("surf_side", "none"))
    per_side = _per_side_summary(detected, surf_side)

    # Curl indicators. (a) is per-side max face slope, already in per_side;
    # (b) needs the raw point store, supplied lazily so calm-water runs never
    # pay for loading it.
    ccfg = m.get("curl", {})
    curl: dict = {"max_face_slope": {
        side: per_side[side].get("max_face_slope", float("nan"))
        for side in ("starboard", "port")}}
    points = points_provider() if points_provider is not None else None
    if points is not None:
        curl["bimodal_fraction"] = _curl_bimodality(
            np.asarray(points, dtype=np.float64), crest_fit,
            float(crest_lat.min()), float(crest_lat.max()),
            band_halfwidth=float(ccfg.get("band_halfwidth", 0.5)),
            gap=float(ccfg.get("bimodal_gap", 0.15)),
        )
    else:
        curl["bimodal_fraction"] = {"starboard": float("nan"),
                                    "port": float("nan")}
    slope_thr = float(ccfg.get("max_face_slope", 1.0))
    frac_thr = float(ccfg.get("bimodal_fraction", 0.1))
    for side in ("starboard", "port"):
        a = curl["max_face_slope"].get(side, float("nan"))
        b = curl["bimodal_fraction"].get(side, float("nan"))
        if (np.isfinite(a) and a > slope_thr) or (np.isfinite(b)
                                                  and b > frac_thr):
            flags.append(f"possible_curl({side})")

    summary = RunMetrics(
        has_wave=True,
        measurement_confidence=confidence,
        measurement_confidence_reason=reason,
        # The wave's height is the height at its peak -- that is what a rider
        # meets. The median across sections is reported alongside it.
        crest_height=float(np.nanmax(heights)),
        crest_height_median=float(np.nanmedian(heights)),
        face_height_median=float(np.nanmedian(
            [s.face_height for s in detected])),
        trough_depth_median=float(np.nanmedian(
            [s.trough_depth for s in detected])),
        face_steepness=(float(np.nanmedian(steep))
                        if np.isfinite(steep).any() else np.nan),
        steepness_datum=(float(np.nanmedian(steep_old))
                         if np.isfinite(steep_old).any() else np.nan),
        wavelength=wavelength,
        usable_width=_usable_width(sections, float(m["usable_width_fraction"])),
        crest_curvature=curvature,
        crest_forward_at_peak=float(crest_fwd[np.nanargmax(heights)]),
        crest_line_rms=line_rms,
        crest_step_median=step,
        crest_fit_kind=crest_fit.kind,
        crest_fit_params=list(crest_fit.params),
        crest_fit_rms=crest_fit.rms,
        crest_sign_run=crest_fit.sign_run,
        crest_angle_deg=crest_fit.angle_deg(
            (float(crest_lat.min()), float(crest_lat.max()))),
        crest_vertex_lateral=(float(crest_fit.params[1])
                              if crest_fit.kind == "v" else vertex),
        surf_side=surf_side,
        per_side=per_side,
        curl=curl,
        cleanliness_std=_cleanliness(hm, variance, cfg, sections),
        pocket_length=pocket,
        foam_fraction_on_face=foam_frac,
        n_sections=len(sections),
        n_detected=len(detected),
        face_fill_fraction=face_fill,
        confidence_cap=cap,
        gates=gates,
        flags=flags,
    )
    del lat_all
    return summary, table


def _cleanliness(
    hm: Heightmap, variance: np.ndarray | None, cfg: Config,
    sections: list[SectionMetrics],
) -> float:
    """Mean temporal std (m) over the face region -- lower is cleaner."""
    if variance is None:
        return np.nan
    detected = [s for s in sections if s.detected]
    lat_c, fwd_c = hm.lat_centers, hm.fwd_centers
    if detected:
        mask = np.zeros_like(variance, dtype=bool)
        for s in detected:
            j = int(np.argmin(np.abs(lat_c - s.lateral)))
            lo = int(np.argmin(np.abs(fwd_c - s.trough_forward)))
            hi = int(np.argmin(np.abs(fwd_c - s.crest_forward)))
            if hi >= lo:
                mask[lo:hi + 1, j] = True
    else:
        # Calm water: report the variance over the whole analysis window.
        win = _forward_window(hm, cfg)
        mask = np.zeros_like(variance, dtype=bool)
        mask[win, :] = True

    vals = variance[mask & np.isfinite(variance)]
    if not vals.size:
        return np.nan
    return float(np.sqrt(np.mean(vals)))


def foam_from_rgb(rgb: np.ndarray, cfg: Config) -> np.ndarray:
    """Per-point foam flag by whiteness threshold.

    Whitewash is bright and desaturated, so requiring every channel above a
    floor rejects bright-but-blue specular water.
    """
    m = cfg.section("metrics")["foam"]
    a = np.asarray(rgb, dtype=np.int16)
    bright = a.min(axis=1) >= int(m["min_channel"])
    spread = a.max(axis=1) - a.min(axis=1)
    return bright & (spread <= int(m["max_channel_spread"]))
