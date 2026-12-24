"""Lane setup with a few simple choices, for people who cannot draw lanes."""

from __future__ import annotations

from roadguard.lane_config import CameraConfig, Lane

# Movement on the screen for each choice.
DIRECTIONS = {
    "Towards the camera": (0, 1),
    "Away from the camera": (0, -1),
    "Left to right": (1, 0),
    "Right to left": (-1, 0),
}


def build_layout(
    size: tuple[int, int],
    directions: list[str],
    divider_top: float = 0.5,
    divider_bottom: float = 0.5,
    line_position: float = 0.6,
) -> CameraConfig:
    """Build lanes that cover the whole picture.

    One direction makes a one-way road. Two directions make a left and a right
    side, separated by a line from `divider_top` to `divider_bottom`. All
    positions are fractions of the picture, from 0 to 1.
    """
    width, height = size
    top, bottom = divider_top * width, divider_bottom * width
    if len(directions) == 1:
        areas = [("Road", ((0, 0), (width, 0), (width, height), (0, height)))]
    else:
        areas = [
            ("Left side", ((0, 0), (top, 0), (bottom, height), (0, height))),
            ("Right side", ((top, 0), (width, 0), (width, height), (bottom, height))),
        ]
    lanes = []
    for (name, polygon), direction in zip(areas, directions):
        dx, dy = DIRECTIONS[direction]
        x = sum(p[0] for p in polygon) / 4
        y = height * 0.75
        reach = 0.1 * height
        lanes.append(Lane(
            name, polygon,
            ((x - dx * reach, y - dy * reach), (x + dx * reach, y + dy * reach)),
        ))
    # The counting line must cross the traffic, not run along with it.
    if DIRECTIONS[directions[0]][0]:
        x = line_position * width
        line = ((x, 0), (x, height))
        labels = {"right": "to the right", "left": "to the left"}
    else:
        y = line_position * height
        line = ((0, y), (width, y))
        labels = {"down": "towards camera", "up": "away from camera"}
    config = CameraConfig("Simple setup", size, tuple(lanes), line, labels)
    return CameraConfig.from_dict(config.to_dict())  # runs all checks
