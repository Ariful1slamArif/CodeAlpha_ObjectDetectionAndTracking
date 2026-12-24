"""Everything that is drawn on top of the video."""

from __future__ import annotations

from collections import deque
from typing import Iterable

import cv2
import numpy as np

from roadguard.analytics import LaneStatus, LineCounter
from roadguard.lane_config import CameraConfig, Point
from roadguard.sort_tracker import TrackedObject

# OpenCV colours are Blue, Green, Red.
RED = (40, 40, 235)
WHITE = (255, 255, 255)
YELLOW = (0, 215, 255)
CLASS_COLOURS = {
    "person": (200, 120, 255),
    "bicycle": (230, 220, 60),
    "car": (255, 170, 50),
    "motorcycle": (80, 220, 250),
    "bus": (120, 230, 120),
    "truck": (60, 160, 255),
}
LEVEL_COLOURS = {"Low": (110, 200, 90), "Medium": (0, 190, 250), "High": RED}
FONT = cv2.FONT_HERSHEY_SIMPLEX


class Overlay:
    """Draw boxes, trails, lanes, counts and FPS."""

    def __init__(self, config: CameraConfig, trail_length: int = 40) -> None:
        self.config = config
        # Text and lines grow with the video so they stay readable.
        self.scale = max(config.frame_size[1] / 720, 0.6)
        self.thickness = max(round(1.5 * self.scale), 1)
        self.trail_length = trail_length
        self._trails: dict[int, deque[tuple[int, int]]] = {}
        self._unseen: dict[int, int] = {}

    def draw(
        self,
        frame: np.ndarray,
        tracks: Iterable[TrackedObject],
        wrong_way_ids: set[int],
        congestion: list[LaneStatus],
        counter: LineCounter | None,
        fps: float,
    ) -> np.ndarray:
        """Return an annotated copy of the frame."""
        image = frame.copy()
        self._draw_lanes(image, {s.lane: s.level for s in congestion})
        tracks = list(tracks)
        self._update_trails(tracks)
        for track in tracks:
            self._draw_track(image, track, track.track_id in wrong_way_ids)
        self._draw_panel(image, len(tracks), len(wrong_way_ids), congestion, counter, fps)
        return image

    # ------------------------------------------------------------- parts
    def _draw_lanes(self, image: np.ndarray, levels: dict[str, str]) -> None:
        if self.config.lanes:
            # Blend only the part of the image that contains lanes: much faster.
            corners = np.vstack([_ints(lane.polygon) for lane in self.config.lanes])
            left, top = corners.min(axis=0).clip(0).tolist()
            right, bottom = corners.max(axis=0).tolist()
            region = image[top:bottom, left:right]
            tint = region.copy()
            for lane in self.config.lanes:
                colour = LEVEL_COLOURS[levels.get(lane.name, "Low")]
                cv2.fillPoly(tint, [_ints(lane.polygon) - (left, top)], colour)
            image[top:bottom, left:right] = cv2.addWeighted(tint, 0.15, region, 0.85, 0)
        for lane in self.config.lanes:
            colour = LEVEL_COLOURS[levels.get(lane.name, "Low")]
            cv2.polylines(image, [_ints(lane.polygon)], True, colour, self.thickness, cv2.LINE_AA)
            start, end = _ints(lane.direction)
            cv2.arrowedLine(
                image, start.tolist(), end.tolist(), WHITE, self.thickness * 2, cv2.LINE_AA,
                tipLength=0.2,
            )
            self._text(image, lane.name, (int(start[0]) + 8, int(start[1])), WHITE)
        if self.config.counting_line:
            start, end = _ints(self.config.counting_line)
            cv2.line(image, start.tolist(), end.tolist(), YELLOW, self.thickness * 2, cv2.LINE_AA)

    def _update_trails(self, tracks: list[TrackedObject]) -> None:
        for track_id in self._trails:
            self._unseen[track_id] += 1
        for track in tracks:
            x1, _, x2, y2 = track.box
            trail = self._trails.setdefault(track.track_id, deque(maxlen=self.trail_length))
            trail.append((int((x1 + x2) / 2), int(y2)))
            self._unseen[track.track_id] = 0
        for track_id in [i for i, n in self._unseen.items() if n > 60]:
            del self._trails[track_id], self._unseen[track_id]

    def _draw_track(self, image: np.ndarray, track: TrackedObject, wrong_way: bool) -> None:
        colour = RED if wrong_way else CLASS_COLOURS.get(track.class_name, WHITE)
        x1, y1, x2, y2 = (int(v) for v in track.box)
        thickness = self.thickness * (2 if wrong_way else 1)
        trail = np.array(self._trails[track.track_id], dtype=np.int32)
        cv2.polylines(image, [trail], False, colour, thickness, cv2.LINE_AA)
        cv2.rectangle(image, (x1, y1), (x2, y2), colour, thickness)
        label = f"#{track.track_id} {track.class_name} {track.confidence:.2f}"
        if wrong_way:
            label = "WRONG WAY " + label
        self._text(image, label, (x1, y1 - 5), (0, 0, 0), background=colour, size=0.42)

    def _draw_panel(
        self,
        image: np.ndarray,
        visible: int,
        violations: int,
        congestion: list[LaneStatus],
        counter: LineCounter | None,
        fps: float,
    ) -> None:
        lines: list[tuple[str, tuple[int, int, int]]] = [
            (f"FPS {fps:.1f}   Objects {visible}", WHITE)
        ]
        if self.config.lanes:
            lines.append((f"Wrong-way alerts: {violations}", RED if violations else WHITE))
        for status in congestion:
            speed = "-" if status.speed_px_per_s is None else f"{status.speed_px_per_s:.0f}"
            lines.append((
                f"{status.lane}: {status.level} ({status.vehicles} veh, {speed} px/s)",
                LEVEL_COLOURS[status.level],
            ))
        if counter:
            for direction in counter.direction_names:
                by_class = {c: n for (c, d), n in counter.counts.items() if d == direction}
                detail = ", ".join(f"{c} {n}" for c, n in sorted(by_class.items()))
                total = sum(by_class.values())
                lines.append((f"Count {direction}: {total}" + (f" ({detail})" if detail else ""), YELLOW))

        size = 0.5 * self.scale
        row = int(24 * self.scale)
        width = max(cv2.getTextSize(text, FONT, size, max(round(self.scale), 1))[0][0] for text, _ in lines) + 2 * row
        height = row * len(lines) + row // 2
        corner = image[:height, :width]
        corner[:] = (corner * 0.3).astype(np.uint8)  # dark background
        for index, (text, colour) in enumerate(lines, start=1):
            cv2.putText(
                image, text, (row // 2, row * index), FONT, size, colour,
                max(round(self.scale), 1), cv2.LINE_AA,
            )

    def _text(
        self,
        image: np.ndarray,
        text: str,
        origin: tuple[int, int],
        colour: tuple[int, int, int],
        background: tuple[int, int, int] = (50, 50, 50),
        size: float = 0.5,
    ) -> None:
        size *= self.scale
        (width, height), base = cv2.getTextSize(text, FONT, size, 1)
        x = min(max(origin[0], 0), max(image.shape[1] - width - 4, 0))
        y = max(origin[1], height + 4)
        cv2.rectangle(image, (x, y - height - 4), (x + width + 4, y + base), background, -1)
        cv2.putText(image, text, (x + 2, y - 1), FONT, size, colour, 1, cv2.LINE_AA)


def _ints(points: Iterable[Point]) -> np.ndarray:
    return np.array(list(points)).round().astype(np.int32)
