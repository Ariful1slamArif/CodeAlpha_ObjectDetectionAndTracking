"""Shared helpers that build synthetic tracks, so no model or video is needed."""

from __future__ import annotations

import random
from collections.abc import Callable

import pytest

from roadguard.lane_config import CameraConfig, Lane
from roadguard.sort_tracker import TrackedObject

FPS = 30
Path = Callable[[float], tuple[float, float]]


def make_config() -> CameraConfig:
    """One lane where the legal direction is DOWN, and a line at y=300."""
    lane = Lane(
        name="Lane 1",
        polygon=((0, 0), (400, 0), (400, 600), (0, 600)),
        direction=((200, 100), (200, 500)),
    )
    return CameraConfig("test", (400, 600), (lane,), ((0, 300), (400, 300)))


def vehicle(
    centre: tuple[float, float], track_id: int = 1, class_name: str = "car",
    width: float = 40, height: float = 30,
) -> TrackedObject:
    """A tracked box around a centre point."""
    x, y = centre
    box = (x - width / 2, y - height / 2, x + width / 2, y + height / 2)
    return TrackedObject(track_id, box, class_name, 0.9)


@pytest.fixture
def config() -> CameraConfig:
    return make_config()


@pytest.fixture
def rng() -> random.Random:
    return random.Random(7)  # fixed seed: the tests always see the same noise
