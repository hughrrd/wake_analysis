"""Task 3: heightmap rasterisation and temporal averaging.

Per-cell median height on a regular boat-frame grid, with per-cell point
counts carried through. Cells with no returns stay NaN -- the glassy wave face
drops out of a stereo match, and filling those holes silently would fabricate
exactly the surface the metrics are meant to measure. Inpainting exists, but
it is tagged and is for visualisation only.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import Config


@dataclass
class Heightmap:
    """Regular grid of water-surface height in the boat frame.

    `z[i, j]` is the median height (m) of cell (forward i, lateral j); NaN
    where no points landed. Row 0 is the near edge, column 0 the port edge.
    """

    z: np.ndarray             # (n_fwd, n_lat) float32, NaN where empty
    count: np.ndarray         # (n_fwd, n_lat) int32
    lat_edges: np.ndarray
    fwd_edges: np.ndarray
    cell_size: float
    inpainted: np.ndarray | None = None  # bool mask; True where z was filled

    @property
    def extent(self) -> tuple[float, float, float, float]:
        """(left, right, bottom, top) for matplotlib imshow/pcolormesh."""
        return (float(self.lat_edges[0]), float(self.lat_edges[-1]),
                float(self.fwd_edges[0]), float(self.fwd_edges[-1]))

    @property
    def lat_centers(self) -> np.ndarray:
        return 0.5 * (self.lat_edges[:-1] + self.lat_edges[1:])

    @property
    def fwd_centers(self) -> np.ndarray:
        return 0.5 * (self.fwd_edges[:-1] + self.fwd_edges[1:])

    @property
    def fill_fraction(self) -> float:
        return float(np.isfinite(self.z).mean())


def grid_edges(cfg: Config) -> tuple[np.ndarray, np.ndarray, float]:
    r = cfg.section("raster")
    cell = float(r["cell_size"])
    lat0, lat1 = r["bounds"]["lateral"]
    fwd0, fwd1 = r["bounds"]["forward"]
    lat_edges = np.arange(lat0, lat1 + cell, cell, dtype=np.float64)
    fwd_edges = np.arange(fwd0, fwd1 + cell, cell, dtype=np.float64)
    return lat_edges, fwd_edges, cell


def rasterize(proj: np.ndarray, cfg: Config) -> Heightmap:
    """Rasterise projected points (lateral, forward, height) to a heightmap.

    Median per cell -- robust to the stereo speckle that would drag a mean up
    or down at long range.
    """
    lat_edges, fwd_edges, cell = grid_edges(cfg)
    n_lat, n_fwd = len(lat_edges) - 1, len(fwd_edges) - 1
    min_count = int(cfg.section("raster", "min_points_per_cell"))

    lat, fwd, h = proj[:, 0], proj[:, 1], proj[:, 2]
    keep = (
        (lat >= lat_edges[0]) & (lat < lat_edges[-1])
        & (fwd >= fwd_edges[0]) & (fwd < fwd_edges[-1])
        & np.isfinite(h)
    )
    z = np.full((n_fwd, n_lat), np.nan, dtype=np.float32)
    count = np.zeros((n_fwd, n_lat), dtype=np.int32)
    if not keep.any():
        return Heightmap(z, count, lat_edges, fwd_edges, cell)

    j = np.floor((lat[keep] - lat_edges[0]) / cell).astype(np.int64)
    i = np.floor((fwd[keep] - fwd_edges[0]) / cell).astype(np.int64)
    np.clip(j, 0, n_lat - 1, out=j)
    np.clip(i, 0, n_fwd - 1, out=i)
    flat = i * n_lat + j

    df = pd.DataFrame({"cell": flat, "h": h[keep].astype(np.float32)})
    g = df.groupby("cell", sort=True)["h"]
    med, cnt = g.median(), g.size()

    cells = med.index.to_numpy()
    count.reshape(-1)[cells] = cnt.to_numpy().astype(np.int32)
    vals = med.to_numpy().astype(np.float32)
    if min_count > 1:
        vals = np.where(cnt.to_numpy() >= min_count, vals, np.nan)
    z.reshape(-1)[cells] = vals

    return Heightmap(z, count, lat_edges, fwd_edges, cell)


def rasterize_scalar(
    proj: np.ndarray, values: np.ndarray, cfg: Config, *, reducer: str = "mean"
) -> np.ndarray:
    """Rasterise a per-point scalar onto the same grid as `rasterize`.

    Used for foam fraction: pass a boolean per-point foam flag with
    reducer='mean' to get the fraction of foam points in each cell. Cells with
    no points are NaN, matching the heightmap's dropout convention.
    """
    lat_edges, fwd_edges, cell = grid_edges(cfg)
    n_lat, n_fwd = len(lat_edges) - 1, len(fwd_edges) - 1

    lat, fwd = proj[:, 0], proj[:, 1]
    v = np.asarray(values, dtype=np.float64)
    keep = (
        (lat >= lat_edges[0]) & (lat < lat_edges[-1])
        & (fwd >= fwd_edges[0]) & (fwd < fwd_edges[-1])
        & np.isfinite(v)
    )
    out = np.full((n_fwd, n_lat), np.nan, dtype=np.float32)
    if not keep.any():
        return out

    j = np.clip(np.floor((lat[keep] - lat_edges[0]) / cell).astype(np.int64),
                0, n_lat - 1)
    i = np.clip(np.floor((fwd[keep] - fwd_edges[0]) / cell).astype(np.int64),
                0, n_fwd - 1)
    df = pd.DataFrame({"cell": i * n_lat + j, "v": v[keep]})
    agg = getattr(df.groupby("cell", sort=True)["v"], reducer)()
    out.reshape(-1)[agg.index.to_numpy()] = agg.to_numpy().astype(np.float32)
    return out


@dataclass
class TemporalStack:
    """Mean heightmap and per-cell temporal variance over a frame window."""

    mean: Heightmap
    variance: np.ndarray       # (n_fwd, n_lat) float32, m^2; NaN where < min frames
    n_frames: np.ndarray       # (n_fwd, n_lat) int32, contributing frames per cell
    window: int
    foam: np.ndarray | None = None  # (n_fwd, n_lat) float32 foam fraction, if RGB
    frame_ids: np.ndarray | None = None  # int64 ids the average actually consumed

    @property
    def std(self) -> np.ndarray:
        return np.sqrt(self.variance)


def temporal_average(
    maps: list[Heightmap], *, min_frames_per_cell: int = 3
) -> TemporalStack:
    """Mean height and temporal variance across a window of heightmaps.

    Variance is the cleanliness input: a clean, repeatable wave has low
    frame-to-frame variance on the face; a churned one does not.
    """
    if not maps:
        raise ValueError("temporal_average requires at least one heightmap")
    shapes = {m.z.shape for m in maps}
    if len(shapes) != 1:
        raise ValueError(f"heightmaps must share a grid, got shapes {shapes}")

    stack = np.stack([m.z for m in maps])           # (T, n_fwd, n_lat)
    valid = np.isfinite(stack)
    n = valid.sum(axis=0).astype(np.int32)

    # All-NaN columns are expected (permanently occluded cells); they are
    # handled by the min_frames_per_cell gate below.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mean = np.nanmean(stack, axis=0).astype(np.float32)
        var = np.nanvar(stack, axis=0, ddof=1).astype(np.float32)

    thin = n < max(1, min_frames_per_cell)
    mean[thin] = np.nan
    var[n < 2] = np.nan
    var[thin] = np.nan

    ref = maps[0]
    counts = np.sum([m.count for m in maps], axis=0).astype(np.int32)
    mean_map = Heightmap(mean, counts, ref.lat_edges, ref.fwd_edges, ref.cell_size)
    return TemporalStack(mean=mean_map, variance=var, n_frames=n, window=len(maps))


def inpaint(hm: Heightmap, max_iter: int = 64) -> Heightmap:
    """Fill NaN holes by iterative neighbour diffusion. VISUALISATION ONLY.

    The returned map carries an `inpainted` mask so no metric can consume a
    filled cell by accident.
    """
    z = hm.z.astype(np.float32).copy()
    holes = ~np.isfinite(z)
    if not holes.any():
        return Heightmap(z, hm.count, hm.lat_edges, hm.fwd_edges, hm.cell_size,
                         inpainted=np.zeros_like(holes))

    filled = z.copy()
    filled[holes] = 0.0
    known = (~holes).astype(np.float32)

    for _ in range(max_iter):
        if not holes.any():
            break
        num = np.zeros_like(filled)
        den = np.zeros_like(known)
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            num += np.roll(filled * known, (dy, dx), axis=(0, 1))
            den += np.roll(known, (dy, dx), axis=(0, 1))
        newly = holes & (den > 0)
        if not newly.any():
            break
        filled[newly] = num[newly] / den[newly]
        known[newly] = 1.0
        holes = holes & ~newly

    out = np.where(np.isfinite(hm.z), hm.z, filled).astype(np.float32)
    return Heightmap(out, hm.count, hm.lat_edges, hm.fwd_edges, hm.cell_size,
                     inpainted=~np.isfinite(hm.z))
