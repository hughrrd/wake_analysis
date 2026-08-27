"""Task 2: water-plane datum via RANSAC.

Per frame, fit the still-water plane to the *undisturbed* water at the lateral
edges of the field of view, then express every point as (lateral, forward,
height) with height=0 at the still-water surface. This removes boat pitch and
roll without any IMU.

Orientation note: the plane normal's sign is resolved by requiring the camera
origin to lie above the water, not by trusting an axis convention. The ZED
IMAGE export has Y pointing DOWN, and getting that sign wrong silently swaps
crests for troughs.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np

from .config import Config


@dataclass(frozen=True)
class PlaneFrame:
    """Orthonormal boat frame anchored to the fitted water plane.

    Origin is the point on the plane directly below the camera, so `forward`
    is downrange from the camera nadir and `lateral` is signed off-centreline.
    """

    normal: np.ndarray    # unit, points up (away from water, toward camera)
    d: float              # plane: normal . p + d = 0; d = camera height (m)
    forward: np.ndarray
    lateral: np.ndarray

    def height(self, xyz: np.ndarray) -> np.ndarray:
        """Signed height above the still-water plane, in meters."""
        return xyz @ self.normal + self.d

    def project(self, xyz: np.ndarray) -> np.ndarray:
        """(N,3) -> columns (lateral, forward, height), all meters."""
        return np.column_stack([
            xyz @ self.lateral,
            xyz @ self.forward,
            self.height(xyz),
        ])


@dataclass
class PlaneFit:
    """A fitted datum plus its quality diagnostics."""

    frame: PlaneFrame
    inlier_fraction: float
    residual_rms: float       # m, over inliers
    camera_height: float      # m
    tilt_deg: float           # angle between normal and the config up axis
    n_fit_points: int
    ok: bool
    flags: tuple[str, ...] = ()
    # Human-readable record of the region the plane was actually fit to, so a
    # report can never present a datum without saying what water defined it.
    fit_region: str = ""

    def diagnostics(self) -> dict:
        d = {k: v for k, v in asdict(self).items() if k != "frame"}
        d["normal"] = self.frame.normal.tolist()
        # Persisted so the frame can be rebuilt without the capture config:
        # the forward hint differs per export convention (+z image, -z SDK),
        # and the lateral sign depends on capture.camera_facing.
        d["forward"] = self.frame.forward.tolist()
        d["lateral"] = self.frame.lateral.tolist()
        d["flags"] = list(self.flags)
        return d


def fit_plane_ransac(
    points: np.ndarray,
    *,
    threshold: float = 0.03,
    iterations: int = 500,
    seed: int = 0,
    subsample: int = 200_000,
) -> tuple[np.ndarray, float, np.ndarray]:
    """RANSAC plane fit refined by SVD on the consensus set.

    Returns (normal, d, inlier_mask) with the plane as normal . p + d = 0.
    The inlier mask is over `points` as given.
    """
    rng = np.random.default_rng(seed)
    P = np.asarray(points, dtype=np.float64)
    if len(P) < 3:
        raise ValueError(f"need >= 3 points to fit a plane, got {len(P)}")

    fit_set = P
    if subsample and len(P) > subsample:
        fit_set = P[rng.choice(len(P), subsample, replace=False)]

    best_count, best = -1, None
    for _ in range(iterations):
        a, b, c = fit_set[rng.choice(len(fit_set), 3, replace=False)]
        n = np.cross(b - a, c - a)
        norm = np.linalg.norm(n)
        if norm < 1e-9:
            continue
        n /= norm
        d = -float(n @ a)
        count = int((np.abs(fit_set @ n + d) < threshold).sum())
        if count > best_count:
            best_count, best = count, (n, d)

    if best is None:
        raise RuntimeError("RANSAC failed to find any candidate plane")

    # Refine on the consensus set: total-least-squares via SVD.
    n, d = best
    inl = np.abs(fit_set @ n + d) < threshold
    Q = fit_set[inl]
    centroid = Q.mean(axis=0)
    _, _, vt = np.linalg.svd(Q - centroid, full_matrices=False)
    n = vt[-1]
    n /= np.linalg.norm(n)
    d = -float(n @ centroid)

    return n, d, np.abs(P @ n + d) < threshold


def _orient(n: np.ndarray, d: float) -> tuple[np.ndarray, float]:
    """Flip the plane so the camera origin is on the positive (up) side.

    Signed height of the camera origin is `d`, so d > 0 means the camera is
    above the water -- always true for a boat-mounted camera.
    """
    return (-n, -d) if d < 0 else (n, d)


def _build_frame(
    n: np.ndarray, d: float, forward_hint: np.ndarray,
    facing: str = "forward",
) -> PlaneFrame:
    """Complete the basis: `forward` is the camera axis projected onto the plane.

    Lateral is BOAT-STARBOARD-positive. cross(forward, up-normal) yields the
    camera-RIGHT direction (for both supported ZED conventions), which is boat
    starboard only when the camera faces forward; an aft-facing camera (the
    wake mount) sees starboard on its LEFT, so the axis is negated. Decided
    here, once, from capture.camera_facing -- never by per-file flips.
    """
    f = forward_hint - n * float(n @ forward_hint)
    norm = np.linalg.norm(f)
    if norm < 1e-6:
        raise ValueError(
            "forward axis is parallel to the plane normal; check capture.forward_axis"
        )
    f /= norm
    lat = np.cross(f, n)          # camera-right, projected into the plane
    if facing == "aft":
        lat = -lat                # aft-facing camera: starboard is camera-left
    lat /= np.linalg.norm(lat)
    return PlaneFrame(normal=n, d=float(d), forward=f, lateral=lat)


def roi_mask(proj: np.ndarray, roi: dict) -> np.ndarray:
    """Points on the undisturbed flanks: central wake excluded, flanks kept."""
    lat, fwd = np.abs(proj[:, 0]), proj[:, 1]
    return (
        (lat >= roi["lateral_exclude"])
        & (lat <= roi["lateral_max"])
        & (fwd >= roi["forward_min"])
        & (fwd <= roi["forward_max"])
    )


def _describe_roi(roi: dict) -> str:
    s = (f"{roi['lateral_exclude']:g}<=|lat|<={roi['lateral_max']:g} m, "
         f"fwd {roi['forward_min']:g}-{roi['forward_max']:g} m")
    if roi.get("range_max") is not None:
        s += f", range<={roi['range_max']:g} m"
    return s


def fit_datum(xyz: np.ndarray, cfg: Config) -> PlaneFit:
    """Two-pass datum fit for one frame.

    Pass 1 fits a coarse plane to everything, purely to establish the frame
    needed to evaluate the ROI. Pass 2 refits on the undisturbed flanks only,
    so wake energy in the centre cannot tilt the datum.
    """
    rp = cfg.section("datum", "ransac")
    roi = cfg.section("datum", "roi")
    qual = cfg.section("datum", "quality")

    coarse_n, coarse_d, _ = fit_plane_ransac(
        xyz, threshold=rp["threshold"], iterations=rp["iterations"],
        seed=rp["seed"], subsample=rp["subsample"],
    )
    coarse_n, coarse_d = _orient(coarse_n, coarse_d)
    coarse = _build_frame(coarse_n, coarse_d, cfg.forward_vector(),
                          facing=cfg.camera_facing)

    mask = roi_mask(coarse.project(xyz), roi)
    # Stereo depth error grows quadratically with range and can bow the whole
    # far field; datum.roi.range_max keeps those points out of the fit.
    range_max = roi.get("range_max")
    if range_max is not None:
        mask &= np.linalg.norm(xyz, axis=1) <= float(range_max)
    fit_region = _describe_roi(roi)
    flags: list[str] = []
    if mask.sum() < 1000:
        flags.append(f"roi_too_sparse({int(mask.sum())})")
        fit_pts = xyz
        fit_region = f"ALL points (ROI too sparse; wanted {fit_region})"
    else:
        fit_pts = xyz[mask]

    n, d, inl = fit_plane_ransac(
        fit_pts, threshold=rp["threshold"], iterations=rp["iterations"],
        seed=rp["seed"], subsample=rp["subsample"],
    )
    n, d = _orient(n, d)
    frame = _build_frame(n, d, cfg.forward_vector(), facing=cfg.camera_facing)

    resid = fit_pts @ n + d
    rms = float(np.sqrt(np.mean(resid[inl] ** 2))) if inl.any() else float("nan")
    inlier_fraction = float(inl.mean())
    tilt = float(np.degrees(np.arccos(np.clip(abs(n @ cfg.up_vector()), 0, 1))))

    if inlier_fraction < qual["min_inlier_fraction"]:
        flags.append(f"low_inliers({inlier_fraction:.2f})")
    if not np.isfinite(rms) or rms > qual["max_residual_rms"]:
        flags.append(f"high_residual({rms:.3f}m)")

    return PlaneFit(
        frame=frame,
        inlier_fraction=inlier_fraction,
        residual_rms=rms,
        camera_height=float(d),
        tilt_deg=tilt,
        n_fit_points=int(len(fit_pts)),
        ok=not flags,
        flags=tuple(flags),
        fit_region=fit_region,
    )


def flag_outlier_tilts(fits: list[PlaneFit], max_deviation_deg: float) -> list[PlaneFit]:
    """Flag frames whose normal deviates from the sequence median normal.

    A single frame can fit a locally-flat wake face and produce a plausible but
    wrong datum; comparing against the sequence catches it.
    """
    if not fits:
        return fits
    normals = np.array([f.frame.normal for f in fits])
    # Component-wise median, not mean: one badly-tilted frame must not drag the
    # reference far enough to flag the good frames alongside it.
    median = np.median(normals, axis=0)
    median /= np.linalg.norm(median)
    out = []
    for f in fits:
        dev = float(np.degrees(np.arccos(np.clip(abs(f.frame.normal @ median), 0, 1))))
        flags = f.flags
        if dev > max_deviation_deg:
            flags = flags + (f"tilt_deviation({dev:.1f}deg)",)
        out.append(PlaneFit(
            frame=f.frame, inlier_fraction=f.inlier_fraction,
            residual_rms=f.residual_rms, camera_height=f.camera_height,
            tilt_deg=f.tilt_deg, n_fit_points=f.n_fit_points,
            ok=not flags, flags=flags, fit_region=f.fit_region,
        ))
    return out
