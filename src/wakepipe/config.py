"""Configuration loading.

A single YAML file drives every stage. `load_config` merges the user's file
over the packaged defaults so a config need only state what it overrides.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "default.yaml"

UNIT_SCALE = {"mm": 1e-3, "m": 1.0}
AXIS_INDEX = {"x": 0, "y": 1, "z": 2}


def parse_axis(spec: str) -> tuple[int, float]:
    """Parse an axis spec like 'y', '+z', '-y' into (index, sign).

    The ZED IMAGE convention exports Y pointing DOWN, so the up axis is '-y'.
    """
    s = str(spec).strip().lower()
    sign = 1.0
    if s and s[0] in "+-":
        sign = -1.0 if s[0] == "-" else 1.0
        s = s[1:]
    try:
        return AXIS_INDEX[s], sign
    except KeyError:
        raise ConfigError(f"axis must be one of x/y/z with optional sign, got {spec!r}") from None


class ConfigError(ValueError):
    """Raised when a config is internally inconsistent."""


def _deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


@dataclass(frozen=True)
class Config:
    """Parsed config. Access nested values via attribute-style sections."""

    data: dict[str, Any] = field(repr=False)
    source: Path | None = None

    def __getitem__(self, key: str) -> Any:
        return self.data[key]

    def section(self, *keys: str) -> Any:
        node: Any = self.data
        for k in keys:
            node = node[k]
        return node

    # -- derived helpers -------------------------------------------------

    @property
    def unit_scale(self) -> float:
        """Multiplier converting source units to meters."""
        units = self.section("capture", "units")
        try:
            return UNIT_SCALE[units]
        except KeyError:
            raise ConfigError(
                f"capture.units must be one of {sorted(UNIT_SCALE)}, got {units!r}"
            ) from None

    @property
    def up_axis(self) -> tuple[int, float]:
        """(index, sign) of the approximate up direction in source axes."""
        return parse_axis(self.section("capture", "up_axis"))

    @property
    def forward_axis(self) -> tuple[int, float]:
        return parse_axis(self.section("capture", "forward_axis"))

    def up_vector(self) -> np.ndarray:
        i, s = self.up_axis
        v = np.zeros(3, np.float64)
        v[i] = s
        return v

    def forward_vector(self) -> np.ndarray:
        i, s = self.forward_axis
        v = np.zeros(3, np.float64)
        v[i] = s
        return v

    @property
    def camera_facing(self) -> str:
        """Which way the camera looks along the boat: 'aft' (default) or
        'forward'. Decides the lateral sign: boat starboard is camera-LEFT
        for an aft-facing camera and camera-right for a forward-facing one."""
        v = str(self.data.get("capture", {}).get("camera_facing", "aft")).lower()
        if v not in ("aft", "forward"):
            raise ConfigError(
                f"capture.camera_facing must be 'aft' or 'forward', got {v!r}")
        return v

    @property
    def fps(self) -> float | None:
        return self.section("capture", "fps")

    def window_frames(self) -> int:
        """Temporal averaging window in frames.

        The .xyz export carries no timestamps, so a second-based window is only
        meaningful once capture.fps is supplied.
        """
        frames = self.section("temporal", "window_frames")
        seconds = self.section("temporal", "window_seconds")
        if frames is not None and seconds is not None:
            raise ConfigError(
                "set exactly one of temporal.window_frames / temporal.window_seconds"
            )
        if seconds is not None:
            if not self.fps:
                raise ConfigError(
                    "temporal.window_seconds requires capture.fps, which is null. "
                    "The ZED .xyz export has no timestamps -- set capture.fps "
                    "explicitly or use temporal.window_frames."
                )
            return max(1, round(seconds * self.fps))
        if frames is None:
            raise ConfigError(
                "set one of temporal.window_frames / temporal.window_seconds"
            )
        return int(frames)

    def frame_bounds(self) -> tuple[int | None, int | None]:
        """Inclusive (start, end) frame-id bounds for temporal averaging.

        Either side may be None (unbounded). Set from the GUI's Inspect tab to
        average over a hand-picked stretch of good frames.
        """
        t = self.data.get("temporal", {})
        start, end = t.get("frame_start"), t.get("frame_end")
        start = None if start is None else int(start)
        end = None if end is None else int(end)
        if start is not None and end is not None and start > end:
            raise ConfigError(
                f"temporal.frame_start ({start}) must not exceed "
                f"temporal.frame_end ({end})"
            )
        return start, end


def load_config(path: str | Path | None = None) -> Config:
    """Load `path` merged over the packaged defaults."""
    with open(DEFAULT_CONFIG_PATH) as fh:
        data = yaml.safe_load(fh)
    if path is None:
        return Config(data=data, source=None)
    p = Path(path)
    with open(p) as fh:
        data = _deep_merge(data, yaml.safe_load(fh) or {})
    cfg = Config(data=data, source=p)
    cfg.unit_scale  # validate eagerly
    return cfg
