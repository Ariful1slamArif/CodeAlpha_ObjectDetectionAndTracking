"""Line counting and congestion level."""

from __future__ import annotations

from roadguard.analytics import CongestionMeter, LineCounter
from tests.conftest import vehicle

LINE = ((0.0, 300.0), (400.0, 300.0))


def drive(counter, ys, **kwargs):
    return [c for y in ys if (c := counter.update(vehicle((200, y), **kwargs)))]


def test_counts_once_per_vehicle_with_class_and_direction():
    counter = LineCounter(LINE)
    drive(counter, range(200, 400, 5), track_id=1, class_name="car")
    drive(counter, range(200, 400, 5), track_id=2, class_name="car")
    drive(counter, range(400, 200, -5), track_id=3, class_name="bus")
    assert counter.counts == {("car", "down"): 2, ("bus", "up"): 1}


def test_vehicle_that_reverses_over_the_line_is_not_counted_again():
    counter = LineCounter(LINE)
    path = [*range(200, 400, 5), *range(400, 200, -5), *range(200, 400, 5)]
    assert len(drive(counter, path)) == 1


def test_vehicle_waiting_on_the_line_is_not_counted(rng):
    counter = LineCounter(LINE)
    # Box bottom = centre + 15, so 285 puts it exactly on the line.
    assert drive(counter, [285 + rng.uniform(-3, 3) for _ in range(500)]) == []


def test_vehicle_that_stops_before_the_line_is_not_counted():
    assert drive(LineCounter(LINE), range(100, 270, 5)) == []


def test_vehicle_hidden_while_crossing_is_still_counted():
    path = [*range(200, 270, 5), *range(310, 400, 5)]
    assert len(drive(LineCounter(LINE), path)) == 1


def test_passing_beside_the_line_is_not_counted():
    counter = LineCounter(((0.0, 300.0), (100.0, 300.0)))
    assert drive(counter, range(200, 400, 5)) == []


def test_direction_names_do_not_depend_on_drawing_order():
    forward = LineCounter(LINE)
    backward = LineCounter((LINE[1], LINE[0]))
    for counter in (forward, backward):
        assert drive(counter, range(200, 400, 5))[0].direction == "down"

    vertical = ((200.0, 0.0), (200.0, 600.0))
    for line in (vertical, vertical[::-1]):
        counter = LineCounter(line)
        for x in range(100, 300, 5):
            counter.update(vehicle((x, 300)))
        assert counter.counts == {("car", "right"): 1}


def test_custom_direction_labels():
    counter = LineCounter(LINE, {"down": "inbound"})
    assert drive(counter, range(200, 400, 5))[0].direction == "inbound"


def level(config, count, speed):
    meter = CongestionMeter(config.lanes[0])  # medium 5, high 10, slow 40 px/s
    for frame in range(90):
        status = meter.update(frame / 30, [speed] * count)
    return status.level


def test_congestion_levels(config):
    assert level(config, 0, None) == "Low"
    assert level(config, 2, 0.0) == "Low"
    assert level(config, 6, 100.0) == "Medium"
    assert level(config, 12, 100.0) == "Medium"  # busy, but it flows
    assert level(config, 12, 10.0) == "High"
