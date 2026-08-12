"""Streaming reader for large .xyz / CSV point-cloud exports.

The ZED export used here is a 33 GB CSV with header `Frame,X,Y,Z`, ordered by
frame. Nothing in this module holds more than one frame plus one read block in
memory. Colour columns are optional and carried through when present, so an
XYZRGB re-export needs no code change.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
import pyarrow as pa
from pyarrow import csv as pacsv

# Column-name synonyms, lowercased.
_FRAME_NAMES = {"frame", "frame_id", "frameid", "f"}
_XYZ_NAMES = (("x",), ("y",), ("z",))
_RGB_NAMES = (("r", "red"), ("g", "green"), ("b", "blue"))


class SchemaError(ValueError):
    """The file's columns could not be interpreted as a point cloud."""


@dataclass(frozen=True)
class XyzSchema:
    """Resolved column layout of a point-cloud text file."""

    columns: list[str]
    delimiter: str
    has_header: bool
    frame_col: str | None
    xyz_cols: tuple[str, str, str]
    rgb_cols: tuple[str, str, str] | None

    @property
    def has_rgb(self) -> bool:
        return self.rgb_cols is not None

    @property
    def is_sequence(self) -> bool:
        return self.frame_col is not None


def _sniff_delimiter(line: str) -> str:
    counts = {d: line.count(d) for d in (",", "\t", ";", " ")}
    delim, n = max(counts.items(), key=lambda kv: kv[1])
    if n == 0:
        raise SchemaError(f"no delimiter found in first line: {line!r}")
    return delim


def sniff_schema(path: str | Path) -> XyzSchema:
    """Inspect the first two lines to resolve the column layout."""
    with open(path, "rb") as fh:
        first = fh.readline().decode("utf-8", "replace").rstrip("\r\n")
        second = fh.readline().decode("utf-8", "replace").rstrip("\r\n")
    if not first:
        raise SchemaError(f"{path} is empty")

    delim = _sniff_delimiter(first)
    fields = [f.strip() for f in first.split(delim)]

    # A header row is one whose fields are not all numeric.
    def numeric(s: str) -> bool:
        return re.fullmatch(r"[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?|nan|inf|-inf",
                            s.strip(), re.IGNORECASE) is not None

    has_header = not all(numeric(f) for f in fields if f)
    if has_header:
        columns = fields
    else:
        n = len(fields)
        if n == 3:
            columns = ["x", "y", "z"]
        elif n == 4:
            columns = ["frame", "x", "y", "z"]
        elif n == 6:
            columns = ["x", "y", "z", "r", "g", "b"]
        elif n == 7:
            columns = ["frame", "x", "y", "z", "r", "g", "b"]
        else:
            raise SchemaError(
                f"headerless file with {n} columns is ambiguous; expected 3, 4, 6 or 7"
            )

    lower = [c.lower() for c in columns]

    def find(names: tuple[str, ...]) -> str | None:
        for i, c in enumerate(lower):
            if c in names:
                return columns[i]
        return None

    frame_col = next((columns[i] for i, c in enumerate(lower)
                      if c in _FRAME_NAMES), None)

    xyz = tuple(find(n) for n in _XYZ_NAMES)
    if any(c is None for c in xyz):
        # Fall back to positional: the three columns after any frame column.
        rest = [c for c in columns if c != frame_col]
        if len(rest) < 3:
            raise SchemaError(f"cannot locate x/y/z among columns {columns}")
        xyz = tuple(rest[:3])

    rgb = tuple(find(n) for n in _RGB_NAMES)
    rgb_cols = tuple(rgb) if all(c is not None for c in rgb) else None

    del second  # only needed to confirm a header exists; layout comes from line 1
    return XyzSchema(
        columns=columns,
        delimiter=delim,
        has_header=has_header,
        frame_col=frame_col,
        xyz_cols=tuple(xyz),          # type: ignore[arg-type]
        rgb_cols=rgb_cols,            # type: ignore[arg-type]
    )


@dataclass
class Frame:
    """One frame's points, in meters, in the original (camera) axes."""

    frame_id: int
    xyz: np.ndarray               # (N, 3) float32, meters
    rgb: np.ndarray | None = None  # (N, 3) uint8

    def __len__(self) -> int:
        return len(self.xyz)


def _read_options(schema: XyzSchema, block_size: int) -> tuple:
    ro = pacsv.ReadOptions(block_size=block_size)
    if not schema.has_header:
        ro.column_names = schema.columns
        ro.autogenerate_column_names = False
    po = pacsv.ParseOptions(delimiter=schema.delimiter)
    wanted = list(schema.xyz_cols)
    if schema.frame_col:
        wanted.insert(0, schema.frame_col)
    if schema.rgb_cols:
        wanted.extend(schema.rgb_cols)
    co = pacsv.ConvertOptions(include_columns=wanted)
    return ro, po, co


def iter_frames(
    path: str | Path,
    *,
    unit_scale: float = 1e-3,
    block_size: int = 256 << 20,
    schema: XyzSchema | None = None,
) -> Iterator[Frame]:
    """Yield frames in file order, streaming the file in blocks.

    Rows are assumed ordered by the frame column (true of the ZED export). A
    frame is emitted as soon as a higher frame id is seen, so peak memory is
    one frame plus one block.
    """
    schema = schema or sniff_schema(path)
    ro, po, co = _read_options(schema, block_size)

    pending_xyz: list[np.ndarray] = []
    pending_rgb: list[np.ndarray] = []
    current: int | None = None

    def flush() -> Frame | None:
        if current is None or not pending_xyz:
            return None
        xyz = np.concatenate(pending_xyz) if len(pending_xyz) > 1 else pending_xyz[0]
        rgb = None
        if pending_rgb:
            rgb = (np.concatenate(pending_rgb) if len(pending_rgb) > 1
                   else pending_rgb[0])
        return Frame(frame_id=current, xyz=xyz, rgb=rgb)

    with pacsv.open_csv(str(path), read_options=ro, parse_options=po,
                        convert_options=co) as reader:
        for batch in reader:
            cols = {name: batch.column(name) for name in batch.schema.names}
            xyz_b = np.column_stack([
                _to_f32(cols[c]) for c in schema.xyz_cols
            ]) * np.float32(unit_scale)
            rgb_b = None
            if schema.rgb_cols:
                rgb_b = np.column_stack([
                    _to_u8(cols[c]) for c in schema.rgb_cols
                ])

            if not schema.is_sequence:
                pending_xyz.append(xyz_b)
                if rgb_b is not None:
                    pending_rgb.append(rgb_b)
                current = 0
                continue

            fid = np.asarray(cols[schema.frame_col].to_numpy(zero_copy_only=False),
                             dtype=np.int64)
            # Rows are frame-ordered: split where the id changes.
            bounds = np.flatnonzero(np.diff(fid)) + 1
            starts = np.concatenate(([0], bounds))
            ends = np.concatenate((bounds, [len(fid)]))

            for s, e in zip(starts, ends):
                this = int(fid[s])
                if current is not None and this != current:
                    out = flush()
                    pending_xyz.clear()
                    pending_rgb.clear()
                    if out is not None:
                        yield out
                current = this
                pending_xyz.append(xyz_b[s:e])
                if rgb_b is not None:
                    pending_rgb.append(rgb_b[s:e])

    out = flush()
    if out is not None:
        yield out


def _to_f32(col: pa.ChunkedArray | pa.Array) -> np.ndarray:
    return np.asarray(col.to_numpy(zero_copy_only=False), dtype=np.float32)


def _to_u8(col: pa.ChunkedArray | pa.Array) -> np.ndarray:
    a = np.asarray(col.to_numpy(zero_copy_only=False))
    if np.issubdtype(a.dtype, np.floating):
        # Some exporters write colour as 0..1 floats.
        if np.nanmax(a) <= 1.0:
            a = a * 255.0
        a = np.rint(a)
    return np.clip(a, 0, 255).astype(np.uint8)
