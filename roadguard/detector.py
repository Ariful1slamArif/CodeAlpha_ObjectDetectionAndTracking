"""Object detection with a pre-trained Ultralytics YOLO model."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from roadguard.errors import WeightsError

DEFAULT_WEIGHTS = "yolo26n.pt"
VEHICLE_CLASSES = frozenset({"bicycle", "car", "motorcycle", "bus", "truck"})
KEPT_CLASSES = VEHICLE_CLASSES | {"person"}


@dataclass(frozen=True)
class Detection:
    """One detected object. The box is (x1, y1, x2, y2) in pixels."""

    box: tuple[float, float, float, float]
    class_name: str
    confidence: float


def remove_duplicate_vehicles(
    detections: list[Detection], iou_threshold: float = 0.7
) -> list[Detection]:
    """Keep one box when a vehicle is reported twice, e.g. as car AND truck."""
    kept: list[Detection] = []
    for candidate in sorted(detections, key=lambda d: d.confidence, reverse=True):
        is_duplicate = candidate.class_name in VEHICLE_CLASSES and any(
            other.class_name in VEHICLE_CLASSES
            and _iou(candidate.box, other.box) > iou_threshold
            for other in kept
        )
        if not is_duplicate:
            kept.append(candidate)
    return kept


def _iou(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    if width <= 0 or height <= 0:
        return 0.0
    intersection = width * height
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return intersection / (area_a + area_b - intersection)


def pick_device() -> str:
    """Return the GPU if PyTorch can use one, otherwise the CPU."""
    import torch

    if torch.cuda.is_available():
        return "cuda:0"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class YoloDetector:
    """Wrap a YOLO model and return only road users."""

    def __init__(
        self,
        weights: str = DEFAULT_WEIGHTS,
        confidence: float = 0.2,
        image_size: int = 640,
        device: str | None = None,
    ) -> None:
        # A bare name such as "yolo26s.pt" is downloaded by Ultralytics.
        # Anything with a folder in it must already exist.
        path = Path(weights)
        if path.parent != Path(".") and not path.exists():
            raise WeightsError(f"Model weights not found: {weights}")

        from ultralytics import YOLO  # slow import, so only when needed

        try:
            self.model = YOLO(weights)
        except Exception as error:
            raise WeightsError(f"Could not load weights '{weights}': {error}") from error
        self.confidence = confidence
        self.image_size = image_size
        self.device = device or pick_device()
        self.class_ids = [
            index for index, name in self.model.names.items() if name in KEPT_CLASSES
        ]
        if not self.class_ids:
            raise WeightsError(
                f"'{weights}' knows none of these classes: {sorted(KEPT_CLASSES)}"
            )

    def detect(self, frame: np.ndarray) -> list[Detection]:
        """Detect road users in one BGR frame."""
        result = self.model.predict(
            frame,
            conf=self.confidence,
            imgsz=self.image_size,
            classes=self.class_ids,
            device=self.device,
            verbose=False,
        )[0]
        boxes = result.boxes.xyxy.cpu().numpy()
        scores = result.boxes.conf.cpu().numpy()
        classes = result.boxes.cls.cpu().numpy().astype(int)
        return remove_duplicate_vehicles(
            [
                Detection(
                    tuple(float(v) for v in box), self.model.names[int(cls)], float(score)
                )
                for box, score, cls in zip(boxes, scores, classes)
            ]
        )
