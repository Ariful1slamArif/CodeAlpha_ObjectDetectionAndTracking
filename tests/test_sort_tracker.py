"""The SORT tracker on synthetic detections."""

from __future__ import annotations

import numpy as np
import pytest

from roadguard.detector import Detection, remove_duplicate_vehicles
from roadguard.sort_tracker import KalmanBoxFilter, SortTracker, iou_matrix


def det(x, y, class_name="car", width=40, height=30, confidence=0.9):
    return Detection((x, y, x + width, y + height), class_name, confidence)


def ids(tracks):
    return [t.track_id for t in tracks]


def test_iou_matrix_values():
    result = iou_matrix([[0, 0, 10, 10]], [[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]])
    assert result[0] == pytest.approx([1.0, 1 / 3, 0.0])


def test_kalman_filter_learns_velocity():
    kalman = KalmanBoxFilter([0, 0, 40, 30])
    for step in range(1, 20):
        kalman.predict()
        kalman.update([5 * step, 0, 40 + 5 * step, 30])
    assert kalman.x[4] == pytest.approx(5, abs=0.1)
    assert kalman.predict() == pytest.approx([100, 0, 140, 30], abs=1)


def test_id_is_stable_while_moving():
    tracker = SortTracker()
    seen = set()
    for step in range(60):
        seen.update(ids(tracker.update([det(10 + 6 * step, 100)])))
    assert seen == {1}


def test_new_track_needs_three_hits():
    tracker = SortTracker(min_hits=3)
    assert tracker.update([det(0, 0)]) == []
    assert tracker.update([det(0, 0)]) == []
    assert ids(tracker.update([det(0, 0)])) == [1]


def test_single_frame_noise_gets_no_id():
    tracker = SortTracker()
    tracker.update([det(0, 0)])
    for _ in range(5):
        assert tracker.update([]) == []
    for _ in range(3):
        tracks = tracker.update([det(200, 200)])
    assert ids(tracks) == [1]  # the noise did not use up an ID


def test_briefly_hidden_vehicle_keeps_its_id():
    tracker = SortTracker(max_age=30)
    for step in range(50):
        hidden = 20 <= step < 35
        tracks = tracker.update([] if hidden else [det(10 + 6 * step, 100)])
        assert not (hidden and tracks)  # not reported while unseen
    assert ids(tracks) == [1]


def test_vehicle_gone_too_long_gets_a_new_id():
    tracker = SortTracker(max_age=10)
    for _ in range(5):
        tracker.update([det(100, 100)])
    for _ in range(11):
        tracker.update([])
    for _ in range(3):
        tracks = tracker.update([det(100, 100)])
    assert ids(tracks) == [2]


def test_passing_vehicles_do_not_swap_ids():
    tracker = SortTracker()
    for step in range(80):
        right = det(10 + 5 * step, 100)
        left = det(410 - 5 * step, 125)  # overlaps the other while passing
        # Change the order to prove the match does not depend on it.
        tracks = tracker.update([right, left] if step % 2 else [left, right])
        if step == 10:
            before = {t.track_id: t.box[1] for t in tracks}
    after = {t.track_id: t.box[1] for t in tracks}
    assert set(before) == set(after) == {1, 2}
    for track_id in before:
        assert after[track_id] == pytest.approx(before[track_id], abs=3)


def test_jittering_parked_vehicle_keeps_one_id(rng):
    tracker = SortTracker()
    seen = set()
    for _ in range(300):
        box = det(100 + rng.uniform(-3, 3), 100 + rng.uniform(-3, 3))
        seen.update(ids(tracker.update([box])))
    assert seen == {1}


def test_class_flicker_gives_one_stable_label():
    tracker = SortTracker()
    for step in range(20):
        name = "truck" if step % 5 == 0 else "car"
        tracks = tracker.update([det(100, 100, name)])
    assert ids(tracks) == [1] and tracks[0].class_name == "car"


def test_rider_and_motorcycle_are_separate_tracks():
    tracker = SortTracker()
    for _ in range(5):
        tracks = tracker.update([det(100, 100, "motorcycle"), det(100, 95, "person")])
    assert {t.class_name for t in tracks} == {"motorcycle", "person"}
    # The person is missed: their track must not jump onto the motorcycle.
    tracks = tracker.update([det(100, 100, "motorcycle")])
    assert [t.class_name for t in tracks] == ["motorcycle"]


def test_empty_frames_are_fine():
    assert SortTracker().update([]) == []


def test_boxes_stay_finite_for_shrinking_vehicle():
    tracker = SortTracker()
    for step in range(100):
        size = max(80 - step, 2)
        tracks = tracker.update([det(100, 100, width=size, height=size)])
        assert all(np.isfinite(t.box).all() for t in tracks)


def test_duplicate_vehicle_boxes_are_merged():
    boxes = [det(0, 0, "truck", confidence=0.4), det(1, 0, "car"), det(1, 0, "person")]
    assert [d.class_name for d in remove_duplicate_vehicles(boxes)] == ["car", "person"]
