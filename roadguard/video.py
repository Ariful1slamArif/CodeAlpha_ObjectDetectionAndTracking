"""Reading and writing video with clear errors."""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Iterator

import cv2
import imageio_ffmpeg
import numpy as np

from roadguard.errors import OutputError, SourceError

FALLBACK_FPS = 30.0


class VideoSource:
    """A webcam (source "0", "1", ...) or a video file."""

    def __init__(self, source: str | int, max_side: int | None = None) -> None:
        self.name = str(source)
        self._max_side = max_side  # shrink larger frames to this size
        self.is_webcam = self.name.isdigit()
        if self.is_webcam:
            # DirectShow opens webcams much faster than the Windows default.
            backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
            self._capture = cv2.VideoCapture(int(self.name), backend)
            # Keep only the newest frame so the live view does not lag behind.
            self._capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            problem = (
                f"Webcam {self.name} could not be opened. Check that it is connected, "
                "not used by another program and allowed in your privacy settings, "
                "or try another number such as --source 1."
            )
        else:
            path = Path(self.name)
            if not path.is_file():
                raise SourceError(f"Video file not found: {path}")
            self._capture = cv2.VideoCapture(str(path))
            problem = f"OpenCV cannot read this as a video: {path}"

        # Reading one frame is the only reliable test that a source works.
        ok, first = self._capture.read() if self._capture.isOpened() else (False, None)
        if not ok:
            self._capture.release()
            raise SourceError(problem)
        first = self._shrink(first)
        self._first: np.ndarray | None = first
        self.height, self.width = first.shape[:2]
        fps = self._capture.get(cv2.CAP_PROP_FPS)
        self.fps = fps if 1 <= fps <= 240 else FALLBACK_FPS
        frames = int(self._capture.get(cv2.CAP_PROP_FRAME_COUNT))
        self.frame_count = frames if not self.is_webcam and frames > 0 else None

    @property
    def first_frame(self) -> np.ndarray:
        """The first frame, only available before frames() is used."""
        if self._first is None:
            raise RuntimeError("The first frame was already consumed")
        return self._first

    def frames(self, stride: int = 1) -> Iterator[tuple[float, np.ndarray]]:
        """Yield (time in seconds, frame). `stride` 2 means every 2nd frame.

        Files use their own clock, so slow processing does not change the
        analytics. A webcam uses the real clock.
        """
        start = time.monotonic()
        index = 0
        frame = self._first
        self._first = None
        while frame is not None:
            if index % stride == 0:
                t = time.monotonic() - start if self.is_webcam else index / self.fps
                yield t, self._shrink(frame)
            index += 1
            ok, frame = self._capture.read()
            if not ok:
                break

    def _shrink(self, frame: np.ndarray) -> np.ndarray:
        """Make a frame smaller if its longest side is over the limit."""
        longest = max(frame.shape[:2])
        if self._max_side is None or longest <= self._max_side:
            return frame
        scale = self._max_side / longest
        size = (round(frame.shape[1] * scale), round(frame.shape[0] * scale))
        return cv2.resize(frame, size, interpolation=cv2.INTER_AREA)

    def close(self) -> None:
        """Release the camera or file."""
        self._capture.release()

    def __enter__(self) -> "VideoSource":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


class VideoWriter:
    """Write H.264 MP4, which browsers and phones can play.

    OpenCV's own MP4 writer uses a codec that browsers refuse, so frames are
    piped to the ffmpeg program that comes with imageio-ffmpeg.
    """

    def __init__(self, path: str | Path, width: int, height: int, fps: float) -> None:
        self.path = target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        # H.264 needs even sizes, so crop one pixel if necessary.
        self._size = (width - width % 2, height - height % 2)
        self._pipe = imageio_ffmpeg.write_frames(
            str(target), self._size, pix_fmt_in="bgr24", fps=fps, quality=6,
            macro_block_size=1,
        )
        self._pipe.send(None)  # start ffmpeg

    def write(self, frame: np.ndarray) -> None:
        """Add one BGR frame."""
        width, height = self._size
        try:
            self._pipe.send(np.ascontiguousarray(frame[:height, :width]).tobytes())
        except OSError as error:
            raise OutputError(f"Could not write the video {self.path}. Is the disk full?") from error

    def close(self) -> None:
        """Finish the file."""
        self._pipe.close()
