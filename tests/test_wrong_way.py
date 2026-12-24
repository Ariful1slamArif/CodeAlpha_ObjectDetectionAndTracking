"""Wrong-way rule. The legal direction of the test lane is down (+y)."""

from __future__ import annotations

import math

import pytest

from roadguard.analytics import Alert, TrafficAnalyzer
from tests.conftest import FPS, vehicle


def run(config, path, seconds=4.0, hidden=lambda t: False, fps=FPS, **kwargs):
    """Drive one vehicle along `path(t)`. Returns [(time, alert), ...]."""
    analyzer = TrafficAnalyzer(config)
    alerts: list[tuple[float, Alert]] = []
    for frame in range(int(seconds * fps)):
        t = frame / fps
        tracks = [] if hidden(t) else [vehicle(path(t), **kwargs)]
        alerts += [(t, a) for a in analyzer.update(tracks, t).alerts]
    return alerts


def test_correct_way_has_no_alert(config):
    assert run(config, lambda t: (200, 50 + 120 * t)) == []


def test_wrong_way_alerts_exactly_once(config):
    alerts = run(config, lambda t: (200, 550 - 120 * t))
    assert len(alerts) == 1
    t, alert = alerts[0]
    assert alert.track_id == 1 and alert.lane == "Lane 1"
    # 0.5 s to measure movement plus 1 s of sustained wrong-way driving.
    assert 1.0 <= t <= 2.0


@pytest.mark.parametrize("fps", [5, 10, 60])
def test_rule_does_not_depend_on_frame_rate(config, fps):
    alerts = run(config, lambda t: (200, 550 - 120 * t), fps=fps)
    assert len(alerts) == 1
    assert 1.0 <= alerts[0][0] <= 2.0


def test_parked_vehicle_has_no_alert(config):
    assert run(config, lambda t: (200, 300), seconds=60) == []


@pytest.mark.parametrize("noise", [2, 5, 10])
def test_jittering_parked_vehicle_has_no_alert(config, rng, noise):
    def jitter(t):
        return 200 + rng.uniform(-noise, noise), 300 + rng.uniform(-noise, noise)

    assert run(config, jitter, seconds=120) == []


def test_slow_swaying_box_has_no_alert(config):
    # Drifts back and forth by less than one box-width (40 px).
    assert run(config, lambda t: (200, 300 + 15 * math.sin(t)), seconds=60) == []


def test_less_than_one_box_width_has_no_alert(config):
    # Creeps 30 px the wrong way over 3 s, then stops.
    assert run(config, lambda t: (200, 300 - 10 * min(t, 3)), seconds=8) == []


def test_short_wrong_way_movement_has_no_alert(config):
    # Fast enough to cover a box-width, but only for 0.7 s.
    assert run(config, lambda t: (200, 400 - 150 * min(t, 0.7)), seconds=5) == []


def test_sideways_lane_change_has_no_alert(config):
    assert run(config, lambda t: (20 + 90 * t, 300)) == []


@pytest.mark.parametrize(("angle", "expected"), [(110, 0), (130, 1)])
def test_angle_limit_is_120_degrees(config, angle, expected):
    # Angle measured from the legal direction, which is straight down.
    dx, dy = math.sin(math.radians(angle)), math.cos(math.radians(angle))
    alerts = run(config, lambda t: (50 + 80 * dx * t, 400 + 80 * dy * t), seconds=3)
    assert len(alerts) == expected


def test_briefly_hidden_correct_vehicle_has_no_alert(config):
    alerts = run(config, lambda t: (200, 50 + 120 * t), hidden=lambda t: 1.5 < t < 2.0)
    assert alerts == []


def test_briefly_hidden_wrong_way_vehicle_alerts_once(config):
    alerts = run(config, lambda t: (200, 550 - 120 * t), hidden=lambda t: 1.0 < t < 1.5)
    assert len(alerts) == 1


def test_outside_every_lane_has_no_alert(config):
    assert run(config, lambda t: (450, 550 - 120 * t)) == []


def test_pedestrian_has_no_alert(config):
    assert run(config, lambda t: (200, 550 - 120 * t), class_name="person") == []
