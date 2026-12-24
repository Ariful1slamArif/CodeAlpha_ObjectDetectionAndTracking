"""Lane zones, legal directions and the counting line, stored as JSON."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from roadguard.errors import ConfigError

Point = tuple[float, float]


@dataclass(frozen=True)
class Lane:
    """One lane zone and its rules.

    `direction` is an arrow (start, end) showing the legal way to drive.
    The last three values set the congestion level, see analytics.py.
    """

    name: str
    polygon: tuple[Point, ...]
    direction: tuple[Point, Point]
    medium_count: int = 5
    high_count: int = 10
    slow_px_per_s: float = 40.0

    @property
    def direction_vector(self) -> Point:
        """Unit vector of the legal direction."""
        (x1, y1), (x2, y2) = self.direction
        length = math.hypot(x2 - x1, y2 - y1)
        return ((x2 - x1) / length, (y2 - y1) / length)

    def contains(self, point: Point) -> bool:
        """Ray casting: a point is inside if a ray from it crosses an odd
        number of polygon edges."""
        x, y = point
        inside = False
        previous = self.polygon[-1]
        for current in self.polygon:
            (x1, y1), (x2, y2) = previous, current
            if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
                inside = not inside
            previous = current
        return inside


@dataclass(frozen=True)
class CameraConfig:
    """Everything RoadGuard needs to know about one camera view."""

    camera: str
    frame_size: tuple[int, int]  # width, height the points were drawn on
    lanes: tuple[Lane, ...] = ()
    counting_line: tuple[Point, Point] | None = None
    # Optional names for the two ways across the line, e.g. {"down": "inbound"}
    direction_labels: dict[str, str] = field(default_factory=dict)

    def lane_at(self, point: Point) -> Lane | None:
        """Return the first lane that contains the point."""
        return next((lane for lane in self.lanes if lane.contains(point)), None)

    def scaled_to(self, width: int, height: int) -> "CameraConfig":
        """Fit the config to the same view at another resolution."""
        old_width, old_height = self.frame_size
        if (width, height) == (old_width, old_height):
            return self
        if abs(width / height - old_width / old_height) > 0.02:
            raise ConfigError(
                f"Lane config '{self.camera}' was drawn on {old_width}x{old_height} "
                f"video but this video is {width}x{height}. The shapes do not match, "
                "so draw the lanes again for this camera."
            )
        k = width / old_width

        def scale(points: Any) -> Any:
            return tuple((x * k, y * k) for x, y in points)

        lanes = tuple(
            Lane(
                lane.name,
                scale(lane.polygon),
                scale(lane.direction),
                lane.medium_count,
                lane.high_count,
                lane.slow_px_per_s * k,
            )
            for lane in self.lanes
        )
        line = scale(self.counting_line) if self.counting_line else None
        return CameraConfig(
            self.camera, (width, height), lanes, line, self.direction_labels
        )

    # ------------------------------------------------------------- JSON
    def to_dict(self) -> dict[str, Any]:
        """Plain dictionary, ready for JSON."""
        return {
            "camera": self.camera,
            "frame_size": list(self.frame_size),
            "lanes": [
                {
                    "name": lane.name,
                    "polygon": [list(p) for p in lane.polygon],
                    "direction": [list(p) for p in lane.direction],
                    "medium_count": lane.medium_count,
                    "high_count": lane.high_count,
                    "slow_px_per_s": lane.slow_px_per_s,
                }
                for lane in self.lanes
            ],
            "counting_line": (
                [list(p) for p in self.counting_line] if self.counting_line else None
            ),
            "direction_labels": self.direction_labels,
        }

    def save(self, path: str | Path) -> None:
        """Write the config as readable JSON."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CameraConfig":
        """Build and check a config. Raises ConfigError when it is not usable."""
        try:
            lanes = tuple(
                Lane(
                    name=str(item["name"]),
                    polygon=_points(item["polygon"]),
                    direction=_points(item["direction"]),  # type: ignore[arg-type]
                    medium_count=int(item.get("medium_count", 5)),
                    high_count=int(item.get("high_count", 10)),
                    slow_px_per_s=float(item.get("slow_px_per_s", 40.0)),
                )
                for item in data["lanes"]
            )
            raw_line = data.get("counting_line")
            config = cls(
                camera=str(data["camera"]),
                frame_size=(int(data["frame_size"][0]), int(data["frame_size"][1])),
                lanes=lanes,
                counting_line=_points(raw_line) if raw_line else None,  # type: ignore[arg-type]
                direction_labels=dict(data.get("direction_labels") or {}),
            )
        except (KeyError, TypeError, ValueError, IndexError) as error:
            raise ConfigError(f"Lane config is not valid: {error!r}") from error

        if min(config.frame_size) <= 0:
            raise ConfigError("Lane config is not valid: frame_size must be positive")
        names = [lane.name for lane in config.lanes]
        if len(set(names)) != len(names):
            raise ConfigError("Lane config is not valid: lane names must be unique")
        for lane in config.lanes:
            if len(lane.polygon) < 3:
                raise ConfigError(f"Lane '{lane.name}' needs at least 3 corner points")
            if len(lane.direction) != 2 or lane.direction[0] == lane.direction[1]:
                raise ConfigError(f"Lane '{lane.name}' needs a direction arrow")
        line = config.counting_line
        if line is not None and (len(line) != 2 or line[0] == line[1]):
            raise ConfigError("The counting line needs two different points")
        return config

    @classmethod
    def load(cls, path: str | Path) -> "CameraConfig":
        """Read a config file, with a helpful message when it is missing."""
        source = Path(path)
        if not source.is_file():
            raise ConfigError(
                f"Lane config not found: {source}\n"
                "Create one with:  python -m roadguard.lane_setup "
                f"--source <video or webcam number> --output {source}"
            )
        try:
            data = json.loads(source.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError) as error:
            raise ConfigError(f"{source} is not valid JSON: {error}") from error
        if not isinstance(data, dict):
            raise ConfigError(f"{source} is not a lane config")
        return cls.from_dict(data)


def _points(raw: Any) -> tuple[Point, ...]:
    points = tuple((float(x), float(y)) for x, y in raw)
    if not all(math.isfinite(v) for point in points for v in point):
        raise ValueError("points must be finite numbers")
    return points
