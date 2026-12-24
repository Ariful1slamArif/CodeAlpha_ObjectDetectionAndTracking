"""SORT (Simple Online and Realtime Tracking), written from scratch.

The detector only answers "what is in THIS frame?". It has no memory, so it
cannot tell that the car in frame 10 is the same car as in frame 11. SORT adds
that memory. For every new frame it does four things:

1. PREDICT  - a Kalman filter guesses where each known object should be now.
2. COMPARE  - IoU measures how well each guess overlaps each new detection.
3. MATCH    - the Hungarian algorithm picks the best one-to-one pairing.
4. UPDATE   - matched tracks are corrected with the real detection, unmatched
              detections start new tracks, and tracks unseen for too long die.

Reference: Bewley et al., "Simple Online and Realtime Tracking", 2016
(https://arxiv.org/abs/1602.00763).
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment

from roadguard.detector import Detection


# --------------------------------------------------------------------------
# Box helpers
# --------------------------------------------------------------------------
def iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Return the IoU of every box in A with every box in B.

    IoU (Intersection over Union) = shared area / total covered area.
    1.0 means identical boxes, 0.0 means they do not touch.
    Boxes are rows of [x1, y1, x2, y2]. The result has shape (len(A), len(B)).
    """
    a = np.asarray(boxes_a, dtype=float).reshape(-1, 4)
    b = np.asarray(boxes_b, dtype=float).reshape(-1, 4)
    # a[:, None] and b[None, :] let numpy compare all pairs without a loop.
    top_left = np.maximum(a[:, None, :2], b[None, :, :2])
    bottom_right = np.minimum(a[:, None, 2:], b[None, :, 2:])
    overlap = np.clip(bottom_right - top_left, 0, None)
    intersection = overlap[..., 0] * overlap[..., 1]
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - intersection
    return intersection / np.maximum(union, 1e-9)


def box_to_measurement(box: Sequence[float]) -> np.ndarray:
    """Convert [x1, y1, x2, y2] to [centre x, centre y, area, aspect ratio]."""
    x1, y1, x2, y2 = box
    width, height = max(x2 - x1, 1e-3), max(y2 - y1, 1e-3)
    return np.array([x1 + width / 2, y1 + height / 2, width * height, width / height])


def measurement_to_box(z: np.ndarray) -> np.ndarray:
    """Convert [centre x, centre y, area, aspect ratio] to [x1, y1, x2, y2]."""
    area, ratio = max(float(z[2]), 1e-3), max(float(z[3]), 1e-3)
    width = np.sqrt(area * ratio)
    height = area / width
    return np.array(
        [z[0] - width / 2, z[1] - height / 2, z[0] + width / 2, z[1] + height / 2]
    )


# --------------------------------------------------------------------------
# Kalman filter
# --------------------------------------------------------------------------
class KalmanBoxFilter:
    """Constant-velocity Kalman filter for one bounding box.

    The state x holds 7 numbers:
        [cx, cy, area, ratio, v_cx, v_cy, v_area]
    We can only MEASURE the first four (from YOLO). The three velocities are
    hidden, and the filter works them out from how the box moves over time.

    P is the uncertainty of the state. A large P means "I am not sure, trust
    the next detection"; a small P means "I am confident, trust my prediction".
    """

    # F: motion model. Each step: position += velocity (one frame of time).
    F = np.eye(7)
    F[0, 4] = F[1, 5] = F[2, 6] = 1.0

    # H: picks out the part of the state that the detector can see.
    H = np.eye(4, 7)

    # Q: how much the real motion may differ from "constant velocity"
    # (braking, turning, perspective). Larger = the filter adapts faster.
    Q = np.diag([1.0, 1.0, 1.0, 0.01, 0.05, 0.05, 0.01])

    # R: how noisy the detector's boxes are. Area and ratio are noisier.
    R = np.diag([1.0, 1.0, 10.0, 10.0])

    def __init__(self, box: Sequence[float]) -> None:
        self.x = np.zeros(7)
        self.x[:4] = box_to_measurement(box)
        # One box says nothing about speed, so the velocities start with a
        # huge uncertainty and are learned from the next few detections.
        self.P = np.diag([10.0, 10.0, 10.0, 10.0, 1e4, 1e4, 1e4])

    def predict(self) -> np.ndarray:
        """Move the state one frame ahead and return the predicted box."""
        # A shrinking box must not reach zero or negative area.
        if self.x[2] + self.x[6] <= 0:
            self.x[6] = 0.0
        self.x = self.F @ self.x
        # Uncertainty always grows when we predict without looking.
        self.P = self.F @ self.P @ self.F.T + self.Q
        return self.box

    def update(self, box: Sequence[float]) -> None:
        """Correct the prediction with a real detection."""
        # Innovation: how far the detection is from what we predicted.
        innovation = box_to_measurement(box) - self.H @ self.x
        # S: total uncertainty of that difference (prediction + detector).
        S = self.H @ self.P @ self.H.T + self.R
        # K, the Kalman gain: how much of the difference to believe.
        # Near 1 = follow the detection, near 0 = keep the prediction.
        K = np.linalg.solve(S, self.H @ self.P).T
        self.x = self.x + K @ innovation
        # Seeing a real detection makes us more certain again.
        self.P = (np.eye(7) - K @ self.H) @ self.P

    @property
    def box(self) -> np.ndarray:
        """Current box estimate as [x1, y1, x2, y2]."""
        return measurement_to_box(self.x[:4])


# --------------------------------------------------------------------------
# Tracks
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class TrackedObject:
    """One confirmed object in the current frame, ready for analytics."""

    track_id: int
    box: tuple[float, float, float, float]
    class_name: str
    confidence: float


class _Track:
    """Internal bookkeeping for one object being followed."""

    def __init__(self, detection: Detection) -> None:
        self.filter = KalmanBoxFilter(detection.box)
        self.track_id: int | None = None  # given only once confirmed
        self.hits = 0  # number of detections matched so far
        self.misses = 0  # frames in a row without a detection
        self.confidence = detection.confidence
        self._votes: dict[str, float] = defaultdict(float)
        self._record(detection)

    def _record(self, detection: Detection) -> None:
        self.hits += 1
        self.misses = 0
        self.confidence = detection.confidence
        # YOLO may say "car" then "truck" for the same van. Summing the
        # confidence per class gives one stable label per track.
        self._votes[detection.class_name] += detection.confidence

    def update(self, detection: Detection) -> None:
        self.filter.update(detection.box)
        self._record(detection)

    @property
    def class_name(self) -> str:
        return max(self._votes, key=self._votes.__getitem__)

    @property
    def is_person(self) -> bool:
        return self.class_name == "person"


# --------------------------------------------------------------------------
# The tracker
# --------------------------------------------------------------------------
class SortTracker:
    """Give every detected object a stable ID across frames.

    Args:
        max_age: frames a track may stay unseen before it is deleted. This is
            what lets an ID survive a short occlusion.
        min_hits: detections in a row needed before a track is confirmed. This
            stops one-frame false detections from getting an ID.
        iou_threshold: minimum overlap for a prediction and a detection to be
            accepted as the same object.
    """

    def __init__(
        self, max_age: int = 30, min_hits: int = 3, iou_threshold: float = 0.25
    ) -> None:
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self._tracks: list[_Track] = []
        self._next_id = 1

    def update(self, detections: Sequence[Detection]) -> list[TrackedObject]:
        """Process one frame. Call this for every frame, even an empty one."""
        # 1. PREDICT where each known object should be in this frame.
        predicted = np.array([t.filter.predict() for t in self._tracks]).reshape(-1, 4)

        # 2 + 3. COMPARE predictions with detections and MATCH them.
        matches, new_detections, lost_tracks = self._match(predicted, detections)

        # 4a. UPDATE matched tracks with the real detection.
        for track_index, detection_index in matches:
            self._tracks[track_index].update(detections[detection_index])
        for track_index in lost_tracks:
            self._tracks[track_index].misses += 1

        # 4b. Delete tracks unseen for too long. A track that was never
        #     confirmed is dropped on its first miss: it was probably noise.
        self._tracks = [
            t
            for t in self._tracks
            if t.misses <= (self.max_age if t.track_id is not None else 0)
        ]

        # 4c. Every unmatched detection might be a new object.
        self._tracks += [_Track(detections[i]) for i in new_detections]

        # Report only confirmed tracks that were really seen in this frame.
        visible: list[TrackedObject] = []
        for track in self._tracks:
            if track.track_id is None and track.hits >= self.min_hits:
                track.track_id = self._next_id
                self._next_id += 1
            if track.track_id is not None and track.misses == 0:
                visible.append(
                    TrackedObject(
                        track_id=track.track_id,
                        box=tuple(float(v) for v in track.filter.box),
                        class_name=track.class_name,
                        confidence=track.confidence,
                    )
                )
        return visible

    def _match(
        self, predicted: np.ndarray, detections: Sequence[Detection]
    ) -> tuple[list[tuple[int, int]], list[int], list[int]]:
        """Pair predictions with detections.

        Returns (matches, unmatched detection indices, unmatched track indices).
        """
        if len(predicted) == 0 or len(detections) == 0:
            return [], list(range(len(detections))), list(range(len(predicted)))

        overlap = iou_matrix(predicted, np.array([d.box for d in detections]))

        # A rider overlaps their motorcycle, so a person must never be matched
        # to a vehicle track. Vehicle classes may still swap (car <-> truck).
        track_is_person = np.array([t.is_person for t in self._tracks])
        detection_is_person = np.array([d.class_name == "person" for d in detections])
        overlap[track_is_person[:, None] != detection_is_person[None, :]] = 0.0

        # The Hungarian algorithm finds the pairing with the best TOTAL
        # overlap. Greedily taking each track's best box could give two cars
        # the same detection; this cannot. scipy minimises cost, so negate IoU.
        rows, cols = linear_sum_assignment(-overlap)

        # It always pairs as many as it can, even badly, so drop weak pairs.
        matches = [
            (int(r), int(c))
            for r, c in zip(rows, cols)
            if overlap[r, c] >= self.iou_threshold
        ]
        matched_tracks = {r for r, _ in matches}
        matched_detections = {c for _, c in matches}
        return (
            matches,
            [i for i in range(len(detections)) if i not in matched_detections],
            [i for i in range(len(predicted)) if i not in matched_tracks],
        )
