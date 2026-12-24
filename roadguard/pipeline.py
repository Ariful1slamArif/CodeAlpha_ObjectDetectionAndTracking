"""Connect all parts: frame -> detect -> track -> analyse -> save -> draw."""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from roadguard.analytics import FrameAnalysis, TrafficAnalyzer
from roadguard.detector import YoloDetector
from roadguard.lane_config import CameraConfig
from roadguard.overlay import Overlay
from roadguard.sort_tracker import SortTracker, TrackedObject
from roadguard.storage import EvidenceStore
from roadguard.video import VideoSource

MAX_HIDDEN_S = 1.0  # a track survives being hidden for this long
CONGESTION_SAMPLE_S = 1.0  # how often congestion is written to the database


@dataclass
class FrameResult:
    """The outcome of one processed frame."""

    time_s: float
    image: np.ndarray
    tracks: list[TrackedObject]
    fps: float
    analysis: FrameAnalysis = field(default_factory=FrameAnalysis)


class RoadGuardPipeline:
    """Process the frames of one video source."""

    def __init__(
        self,
        source: VideoSource,
        detector: YoloDetector,
        config: CameraConfig | None = None,
        store: EvidenceStore | None = None,
        stride: int = 1,
    ) -> None:
        size = (source.width, source.height)
        # Without a lane config only detection and tracking run.
        self.config = config.scaled_to(*size) if config else CameraConfig("no lanes", size)
        self.detector = detector
        self.tracker = SortTracker(max_age=max(round(MAX_HIDDEN_S * source.fps / stride), 3))
        self.analyzer = TrafficAnalyzer(self.config)
        self.overlay = Overlay(self.config)
        self.store = store
        self.run_id = store.start_run(source.name, self.config.camera) if store else None
        self._durations: deque[float] = deque(maxlen=30)
        self._last_sample = 0.0  # no track is confirmed yet at t=0

    @property
    def fps(self) -> float:
        """Processing speed over the last 30 frames."""
        total = sum(self._durations)
        return len(self._durations) / total if total else 0.0

    def process(self, frame: np.ndarray, t: float) -> FrameResult:
        """Run every step on one frame taken at time `t` (seconds)."""
        started = time.perf_counter()
        tracks = self.tracker.update(self.detector.detect(frame))
        analysis = self.analyzer.update(tracks, t)
        self._save(frame, t, analysis)
        image = self.overlay.draw(
            frame, tracks, self.analyzer.wrong_way.alerted, analysis.congestion,
            self.analyzer.counter, self.fps,
        )
        self._durations.append(time.perf_counter() - started)
        return FrameResult(t, image, tracks, self.fps, analysis)

    def _save(self, frame: np.ndarray, t: float, analysis: FrameAnalysis) -> None:
        if self.store is None or self.run_id is None:
            return
        for alert in analysis.alerts:
            self.store.add_alert(self.run_id, t, alert, frame)
        for crossing in analysis.crossings:
            self.store.add_crossing(self.run_id, t, crossing)
        if analysis.congestion and t - self._last_sample >= CONGESTION_SAMPLE_S:
            self.store.add_congestion(self.run_id, t, analysis.congestion)
            self._last_sample = t
