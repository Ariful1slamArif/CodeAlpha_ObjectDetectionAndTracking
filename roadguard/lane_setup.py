"""Draw lanes with the mouse.  Run:  python -m roadguard.lane_setup --help

For each lane: click its corners, press Enter, then click the START and the END
of an arrow that shows the legal driving direction. Press L to click the two
ends of the counting line, and S to save.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

from roadguard.errors import ConfigError, RoadGuardError
from roadguard.lane_config import CameraConfig, Lane, Point
from roadguard.video import VideoSource

WINDOW = "RoadGuard lane setup"
MAX_VIEW_WIDTH = 1280


class LaneSetup:
    """The drawing steps, kept apart from the window so they can be tested."""

    def __init__(self, names: list[str] | None = None) -> None:
        self.names = names or []
        self.lanes: list[Lane] = []
        self.line: tuple[Point, Point] | None = None
        self.mode = "corners"  # corners -> direction -> corners ..., or line
        self.points: list[Point] = []
        self.corners: list[Point] = []

    @property
    def hint(self) -> str:
        """What the user should do now."""
        return {
            "corners": f"{self._next_name()}: click corners, ENTER when done | "
                       "L counting line | U undo | S save | Q quit",
            "direction": f"{self._next_name()}: click START then END of the legal direction | U undo",
            "line": "Counting line: click both ends | U undo",
        }[self.mode]

    def _next_name(self) -> str:
        index = len(self.lanes)
        return self.names[index] if index < len(self.names) else f"Lane {index + 1}"

    def click(self, point: Point) -> None:
        """Handle a left click."""
        if self.points and self.points[-1] == point:
            return  # ignore accidental double clicks
        self.points.append(point)
        if self.mode == "direction" and len(self.points) == 2:
            self.lanes.append(
                Lane(self._next_name(), tuple(self.corners), (self.points[0], self.points[1]))
            )
            self._reset()
        elif self.mode == "line" and len(self.points) == 2:
            self.line = (self.points[0], self.points[1])
            self._reset()

    def finish_corners(self) -> None:
        """Enter key: close the lane shape and ask for its direction."""
        if self.mode == "corners" and len(self.points) >= 3:
            self.corners, self.points, self.mode = self.points, [], "direction"

    def start_line(self) -> None:
        """L key: draw the counting line next."""
        if self.mode == "corners" and not self.points:
            self.mode = "line"

    def undo(self) -> None:
        """U key: take back the last step."""
        if self.points:
            self.points.pop()
        elif self.mode == "direction":
            self.points, self.corners, self.mode = self.corners, [], "corners"
        elif self.mode == "line":
            self.mode = "corners"
        elif self.lanes:
            self.lanes.pop()

    def _reset(self) -> None:
        self.points, self.corners, self.mode = [], [], "corners"

    def build(self, camera: str, frame_size: tuple[int, int]) -> CameraConfig:
        """Create the config. Raises ConfigError when something is missing."""
        if not self.lanes:
            raise ConfigError("Draw at least one lane before saving")
        if self.line is None:
            raise ConfigError("Draw the counting line (press L) before saving")
        config = CameraConfig(camera, frame_size, tuple(self.lanes), self.line)
        return CameraConfig.from_dict(config.to_dict())  # runs all checks


def _render(frame: np.ndarray, setup: LaneSetup, message: str) -> np.ndarray:
    """Draw the current state on the (already resized) first frame."""
    image = frame.copy()

    def ints(points) -> np.ndarray:
        return np.array(points).round().astype(np.int32)

    for lane in setup.lanes:
        cv2.polylines(image, [ints(lane.polygon)], True, (90, 200, 110), 2, cv2.LINE_AA)
        start, end = ints(lane.direction).tolist()
        cv2.arrowedLine(image, start, end, (255, 255, 255), 3, cv2.LINE_AA, tipLength=0.2)
        cv2.putText(image, lane.name, start, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    if setup.line:
        start, end = ints(setup.line).tolist()
        cv2.line(image, start, end, (0, 215, 255), 3, cv2.LINE_AA)
    if setup.corners:
        cv2.polylines(image, [ints(setup.corners)], True, (0, 190, 250), 2, cv2.LINE_AA)
    if setup.points:
        points = ints(setup.points)
        cv2.polylines(image, [points], False, (0, 190, 250), 2, cv2.LINE_AA)
        for point in points.tolist():
            cv2.circle(image, point, 5, (0, 190, 250), -1)
    cv2.rectangle(image, (0, 0), (image.shape[1], 56), (30, 30, 30), -1)
    cv2.putText(image, setup.hint, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(image, message, (10, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 215, 255), 1, cv2.LINE_AA)
    return image


def run(source_name: str, output: Path, names: list[str]) -> bool:
    """Open the window. Returns True when a config was saved."""
    with VideoSource(source_name) as source:
        frame = source.first_frame
    height, width = frame.shape[:2]
    # Large videos are shown smaller. The config remembers this size and is
    # scaled to the real video later.
    if width > MAX_VIEW_WIDTH:
        frame = cv2.resize(frame, (MAX_VIEW_WIDTH, round(height * MAX_VIEW_WIDTH / width)),
                           interpolation=cv2.INTER_AREA)
    size = (frame.shape[1], frame.shape[0])
    setup = LaneSetup(names)
    message = "File exists and will be replaced when you save" if output.exists() else ""

    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)

    def on_mouse(event: int, x: int, y: int, *_: object) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            setup.click((float(x), float(y)))

    cv2.setMouseCallback(WINDOW, on_mouse)
    try:
        while True:
            cv2.imshow(WINDOW, _render(frame, setup, message))
            key = cv2.waitKey(20) & 0xFF
            if key in (13, 10):
                setup.finish_corners()
            elif key in (ord("l"), ord("L")):
                setup.start_line()
            elif key in (ord("u"), ord("U")):
                setup.undo()
            elif key in (ord("s"), ord("S")):
                try:
                    setup.build(output.stem, size).save(output)
                    return True
                except ConfigError as error:
                    message = str(error)
            elif key in (ord("q"), ord("Q"), 27):
                return False
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                return False
    finally:
        cv2.destroyAllWindows()


def main() -> int:
    """Entry point."""
    parser = argparse.ArgumentParser(description="Draw lanes, directions and the counting line")
    parser.add_argument("--source", default="0", help="webcam number or video file")
    parser.add_argument("--output", required=True, help="JSON file to write")
    parser.add_argument("--names", default="", help='lane names, e.g. "Inbound,Outbound"')
    args = parser.parse_args()
    names = [name.strip() for name in args.names.split(",") if name.strip()]
    try:
        saved = run(args.source, Path(args.output), names)
    except RoadGuardError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    print(f"Saved {args.output}" if saved else "Closed without saving")
    return 0


if __name__ == "__main__":
    sys.exit(main())
