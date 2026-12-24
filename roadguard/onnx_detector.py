"""YOLO through ONNX Runtime: the same model without PyTorch.

The website runs on a small free server. PyTorch alone would use most of its
memory, so the website uses this lighter detector instead of YoloDetector.
"""

from __future__ import annotations

import ast
import hashlib
import urllib.request
from pathlib import Path

import cv2
import numpy as np

from roadguard.detector import KEPT_CLASSES, Detection, remove_duplicate_vehicles
from roadguard.errors import WeightsError

MODEL_URL = (
    "https://github.com/Ariful1slamArif/CodeAlpha_ObjectDetectionAndTracking"
    "/releases/download/model-v1/yolo26n.onnx"
)
MODEL_SHA256 = "84b908f83f98b02d97c69892c1a621663a3abadefb10f6418037c013c3e95826"
MODEL_PATH = Path("weights/yolo26n.onnx")


def download_model(path: Path = MODEL_PATH) -> Path:
    """Download the model once and check that it is the expected file."""
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with urllib.request.urlopen(MODEL_URL, timeout=60) as response:
                data = response.read()
        except OSError as error:
            raise WeightsError(f"Could not download the model: {error}") from error
        if hashlib.sha256(data).hexdigest() != MODEL_SHA256:
            raise WeightsError("The downloaded model is damaged. Please try again.")
        path.write_bytes(data)
    return path


class OnnxDetector:
    """Same interface as YoloDetector. Can be shared between threads."""

    def __init__(self, path: str | Path, confidence: float = 0.2, threads: int = 2) -> None:
        import onnxruntime

        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = threads
        try:
            self.session = onnxruntime.InferenceSession(
                str(path), options, providers=["CPUExecutionProvider"]
            )
        except Exception as error:
            raise WeightsError(f"Could not load '{path}': {error}") from error
        self.confidence = confidence
        self.device = "cpu"
        model_input = self.session.get_inputs()[0]
        self.input_name = model_input.name
        self.size = int(model_input.shape[2])
        names = ast.literal_eval(self.session.get_modelmeta().custom_metadata_map["names"])
        self.classes = {i: name for i, name in names.items() if name in KEPT_CLASSES}

    def detect(self, frame: np.ndarray) -> list[Detection]:
        """Detect road users in one BGR frame."""
        # Fit the frame into a grey square without changing its proportions.
        height, width = frame.shape[:2]
        scale = self.size / max(height, width)
        new_width, new_height = round(width * scale), round(height * scale)
        left, top = (self.size - new_width) // 2, (self.size - new_height) // 2
        square = np.full((self.size, self.size, 3), 114, np.uint8)
        square[top : top + new_height, left : left + new_width] = cv2.resize(
            frame, (new_width, new_height)
        )
        # The model wants RGB, channels first, values from 0 to 1.
        tensor = square[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255
        output = self.session.run(None, {self.input_name: np.ascontiguousarray(tensor)})[0][0]

        # Output: 4 box numbers and one score per class, for 8400 candidates.
        ids = np.array(list(self.classes))
        class_scores = output[4 + ids]
        best = class_scores.argmax(axis=0)
        scores = class_scores.max(axis=0)
        keep = scores >= self.confidence
        centre_x, centre_y, box_width, box_height = output[:4, keep]
        x1 = (centre_x - box_width / 2 - left) / scale
        y1 = (centre_y - box_height / 2 - top) / scale
        w, h = box_width / scale, box_height / scale
        scores, best = scores[keep], best[keep]
        if len(scores) == 0:
            return []
        # Several candidates describe the same object. Keep the best of each.
        chosen = cv2.dnn.NMSBoxesBatched(
            np.stack([x1, y1, w, h], axis=1).tolist(), scores.tolist(), best.tolist(),
            self.confidence, 0.6,
        )
        return remove_duplicate_vehicles([
            Detection(
                (
                    float(max(x1[i], 0)), float(max(y1[i], 0)),
                    float(min(x1[i] + w[i], width)), float(min(y1[i] + h[i], height)),
                ),
                self.classes[int(ids[best[i]])],
                float(scores[i]),
            )
            for i in np.asarray(chosen).flatten()
        ])
