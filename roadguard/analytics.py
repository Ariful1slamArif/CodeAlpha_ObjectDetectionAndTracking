"""Turn tracks into traffic information: wrong way, counts and congestion.

Every rule uses time in seconds, not frames, so results do not depend on how
fast the computer is. Speeds are in pixels because the camera is not calibrated.
"""

from __future__ import annotations

import math
from collections import Counter, deque
from dataclasses import dataclass, field
from statistics import median
from typing import Iterable

from roadguard.detector import VEHICLE_CLASSES
from roadguard.lane_config import CameraConfig, Lane, Point
from roadguard.sort_tracker import TrackedObject

WINDOW_S = 0.5  # movement is measured over this long
FORGET_AFTER_S = 5.0  # drop the memory of tracks not seen for this long


# --------------------------------------------------------------------------
# Motion of one track
# --------------------------------------------------------------------------
class TrackMotion:
    """Movement of one track, smoothed over the last `WINDOW_S` seconds.

    A single box jumps by a few pixels from frame to frame. Fitting a straight
    line through half a second of positions averages that jitter away. Old
    positions leave the window completely, so a vehicle that stops is also seen
    as stopped soon afterwards.
    """

    def __init__(self) -> None:
        self.history: deque[tuple[float, float, float]] = deque()  # t, x, y
        self.width = 0.0
        self.last_seen = 0.0

    def add(self, t: float, centre: Point, width: float) -> None:
        """Add the box centre seen at time `t`."""
        if self.history and t <= self.history[-1][0]:
            return
        self.history.append((t, *centre))
        self.width = width
        self.last_seen = t
        # Keep one point at or just before the window start.
        while len(self.history) > 2 and self.history[1][0] <= t - WINDOW_S:
            self.history.popleft()

    @property
    def position(self) -> Point:
        """Average position in the window."""
        n = len(self.history)
        return sum(x for _, x, _ in self.history) / n, sum(y for _, _, y in self.history) / n

    @property
    def velocity(self) -> Point | None:
        """Velocity in px/s from a least-squares line, or None with too little data."""
        if self.history[-1][0] - self.history[0][0] < WINDOW_S * 0.8 - 1e-6:
            return None
        mean_t = sum(t for t, _, _ in self.history) / len(self.history)
        mean_x, mean_y = self.position
        spread = sum((t - mean_t) ** 2 for t, _, _ in self.history)
        vx = sum((t - mean_t) * (x - mean_x) for t, x, _ in self.history) / spread
        vy = sum((t - mean_t) * (y - mean_y) for t, _, y in self.history) / spread
        return vx, vy

    @property
    def speed(self) -> float | None:
        """Speed in px/s."""
        velocity = self.velocity
        return None if velocity is None else math.hypot(*velocity)


def angle_between(a: Point, b: Point) -> float:
    """Angle in degrees (0 to 180) between two directions."""
    cosine = (a[0] * b[0] + a[1] * b[1]) / (math.hypot(*a) * math.hypot(*b))
    return math.degrees(math.acos(max(-1.0, min(1.0, cosine))))


# --------------------------------------------------------------------------
# Wrong-way detection
# --------------------------------------------------------------------------
@dataclass
class _WrongWayStreak:
    lane: str
    start_time: float
    start_position: Point


class WrongWayDetector:
    """Flag a vehicle that keeps driving against its lane's legal direction.

    All of these must hold at the same time:
      * smoothed movement is more than `max_angle` degrees off the legal way,
      * this has been true without a break for `min_duration` seconds,
      * the vehicle has travelled at least one box-width in that time.
    A parked car's box only trembles around one place. It never travels a
    box-width, so it cannot trigger an alert.
    """

    def __init__(
        self,
        max_angle: float = 120.0,
        min_duration: float = 1.0,
        min_box_widths: float = 1.0,
        min_speed_widths: float = 0.1,
    ) -> None:
        self.max_angle = max_angle
        self.min_duration = min_duration
        self.min_box_widths = min_box_widths
        # Below this speed (box-widths per second) the direction is just noise.
        self.min_speed_widths = min_speed_widths
        self.alerted: set[int] = set()
        self._streaks: dict[int, _WrongWayStreak] = {}

    def update(
        self, track_id: int, motion: TrackMotion, lane: Lane | None, t: float
    ) -> bool:
        """Return True once, at the moment a track becomes a violation."""
        if track_id in self.alerted:
            return False
        if lane is None or not self._is_opposing(motion, lane):
            self._streaks.pop(track_id, None)
            return False

        streak = self._streaks.get(track_id)
        if streak is None or streak.lane != lane.name:
            self._streaks[track_id] = _WrongWayStreak(lane.name, t, motion.position)
            return False

        travelled = math.dist(streak.start_position, motion.position)
        # The tiny tolerance absorbs floating point error in frame times.
        long_enough = t - streak.start_time >= self.min_duration - 1e-6
        if long_enough and travelled >= self.min_box_widths * motion.width:
            self.alerted.add(track_id)
            del self._streaks[track_id]
            return True
        return False

    def _is_opposing(self, motion: TrackMotion, lane: Lane) -> bool:
        velocity = motion.velocity
        if velocity is None:
            return False
        if math.hypot(*velocity) < max(self.min_speed_widths * motion.width, 1e-6):
            return False
        return angle_between(velocity, lane.direction_vector) > self.max_angle

    def forget(self, track_id: int) -> None:
        """Drop the running state of a finished track."""
        self._streaks.pop(track_id, None)


# --------------------------------------------------------------------------
# Counting
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Crossing:
    """One vehicle crossing the counting line."""

    track_id: int
    class_name: str
    direction: str


class LineCounter:
    """Count each vehicle once when it crosses the counting line."""

    def __init__(
        self,
        line: tuple[Point, Point],
        labels: dict[str, str] | None = None,
        margin_widths: float = 0.1,
    ) -> None:
        self.start, self.end = line
        self.margin_widths = margin_widths
        self.counts: Counter[tuple[str, str]] = Counter()  # (class, direction)
        self._counted: set[int] = set()
        self._last: dict[int, tuple[int, Point]] = {}  # last clear side, position
        self._names = self._direction_names(labels or {})

    def _direction_names(self, labels: dict[str, str]) -> dict[int, str]:
        """Name the two ways across the line after how they look on screen."""
        dx, dy = self.end[0] - self.start[0], self.end[1] - self.start[1]
        # (-dy, dx) is perpendicular to the line and points to side +1.
        if abs(dx) >= abs(dy):
            names = {1: "down", -1: "up"} if dx > 0 else {1: "up", -1: "down"}
        else:
            names = {1: "left", -1: "right"} if dy > 0 else {1: "right", -1: "left"}
        return {side: labels.get(name, name) for side, name in names.items()}

    @property
    def direction_names(self) -> list[str]:
        """Names of both directions."""
        return [self._names[1], self._names[-1]]

    def update(self, track: TrackedObject) -> Crossing | None:
        """Return a Crossing the first time this track passes the line."""
        if track.track_id in self._counted:
            return None
        x1, _, x2, y2 = track.box
        point = ((x1 + x2) / 2, y2)  # where the vehicle touches the road

        dx, dy = self.end[0] - self.start[0], self.end[1] - self.start[1]
        length = math.hypot(dx, dy)
        # The cross product gives the signed distance from the line.
        distance = (dx * (point[1] - self.start[1]) - dy * (point[0] - self.start[0])) / length
        # Too close to the line to be sure of the side. Ignoring this band
        # stops a vehicle that waits on the line from being counted by jitter.
        if abs(distance) <= max(1.0, self.margin_widths * (x2 - x1)):
            return None

        side = 1 if distance > 0 else -1
        previous = self._last.get(track.track_id)
        self._last[track.track_id] = (side, point)
        if previous is None or previous[0] == side:
            return None
        if not self._passes_between_ends(previous[1], point):
            return None  # went around the end of the line

        crossing = Crossing(track.track_id, track.class_name, self._names[side])
        self._counted.add(track.track_id)
        self.counts[(crossing.class_name, crossing.direction)] += 1
        return crossing

    def _passes_between_ends(self, a: Point, b: Point) -> bool:
        """True if the path a->b cuts the line between its two end points."""
        path = (b[0] - a[0], b[1] - a[1])

        def side_of_path(p: Point) -> float:
            return path[0] * (p[1] - a[1]) - path[1] * (p[0] - a[0])

        return side_of_path(self.start) * side_of_path(self.end) <= 0

    def forget(self, track_id: int) -> None:
        """Drop the running state of a finished track."""
        self._last.pop(track_id, None)


# --------------------------------------------------------------------------
# Congestion
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class LaneStatus:
    """Congestion of one lane."""

    lane: str
    level: str  # Low, Medium or High
    vehicles: int
    speed_px_per_s: float | None


class CongestionMeter:
    """Rate a lane from its vehicle count and typical speed.

      Low     fewer than `medium_count` vehicles
      High    at least `high_count` vehicles AND slower than `slow_px_per_s`
      Medium  everything else (busy but still moving, or filling up)

    Counts and speeds are averaged for a few seconds so the level is steady.
    """

    def __init__(self, lane: Lane, window_s: float = 3.0) -> None:
        self.lane = lane
        self.window_s = window_s
        self._samples: deque[tuple[float, int, float | None]] = deque()

    def update(self, t: float, speeds: list[float | None]) -> LaneStatus:
        """Add one frame. `speeds` has one entry per vehicle in the lane."""
        known = [s for s in speeds if s is not None]
        self._samples.append((t, len(speeds), median(known) if known else None))
        while self._samples[0][0] < t - self.window_s:
            self._samples.popleft()

        vehicles = round(sum(n for _, n, _ in self._samples) / len(self._samples))
        lane_speeds = [s for _, _, s in self._samples if s is not None]
        speed = median(lane_speeds) if lane_speeds else None

        if vehicles < self.lane.medium_count:
            level = "Low"
        elif (
            vehicles >= self.lane.high_count
            and speed is not None
            and speed < self.lane.slow_px_per_s
        ):
            level = "High"
        else:
            level = "Medium"
        return LaneStatus(self.lane.name, level, vehicles, speed)


# --------------------------------------------------------------------------
# Everything together
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Alert:
    """A wrong-way vehicle."""

    track_id: int
    class_name: str
    lane: str
    box: tuple[float, float, float, float]


@dataclass
class FrameAnalysis:
    """What the analytics found in one frame."""

    alerts: list[Alert] = field(default_factory=list)
    crossings: list[Crossing] = field(default_factory=list)
    congestion: list[LaneStatus] = field(default_factory=list)


class TrafficAnalyzer:
    """Run all rules for one camera. Pedestrians are tracked but not judged."""

    def __init__(self, config: CameraConfig) -> None:
        self.config = config
        self.wrong_way = WrongWayDetector()
        self.counter = (
            LineCounter(config.counting_line, config.direction_labels)
            if config.counting_line
            else None
        )
        self._meters = [CongestionMeter(lane) for lane in config.lanes]
        self._motion: dict[int, TrackMotion] = {}

    def update(self, tracks: Iterable[TrackedObject], t: float) -> FrameAnalysis:
        """Analyse the tracks of one frame taken at time `t` (seconds)."""
        result = FrameAnalysis()
        lane_speeds: dict[str, list[float | None]] = {
            lane.name: [] for lane in self.config.lanes
        }
        for track in tracks:
            if track.class_name not in VEHICLE_CLASSES:
                continue
            x1, y1, x2, y2 = track.box
            motion = self._motion.setdefault(track.track_id, TrackMotion())
            motion.add(t, ((x1 + x2) / 2, (y1 + y2) / 2), x2 - x1)

            # The bottom centre is where the vehicle stands on the road.
            lane = self.config.lane_at(((x1 + x2) / 2, y2))
            if lane:
                lane_speeds[lane.name].append(motion.speed)
            if self.wrong_way.update(track.track_id, motion, lane, t) and lane:
                result.alerts.append(
                    Alert(track.track_id, track.class_name, lane.name, track.box)
                )
            if self.counter and (crossing := self.counter.update(track)):
                result.crossings.append(crossing)

        result.congestion = [m.update(t, lane_speeds[m.lane.name]) for m in self._meters]
        self._forget_old_tracks(t)
        return result

    def _forget_old_tracks(self, t: float) -> None:
        old = [i for i, m in self._motion.items() if t - m.last_seen > FORGET_AFTER_S]
        for track_id in old:
            del self._motion[track_id]
            self.wrong_way.forget(track_id)
            if self.counter:
                self.counter.forget(track_id)
