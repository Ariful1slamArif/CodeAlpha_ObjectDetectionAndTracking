"""Public traffic cameras that anyone may view.

Two kinds are used:
  * "stream": a real live video stream (Caltrans, California)
  * "clip":   a 10 second clip that the operator replaces every few minutes
              (Transport for London)

Visitors choose from this fixed list. The website never opens an address typed
by a visitor.
"""

from __future__ import annotations

import threading
import time
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from queue import Empty, Full, Queue
from tempfile import TemporaryDirectory
from typing import Iterator
from urllib.parse import urljoin

import cv2
import numpy as np

from roadguard.errors import SourceError

CALTRANS = "Live video: California Department of Transportation (Caltrans)"
TFL = "Powered by TfL Open Data"
TIMEOUT_S = 20


@dataclass(frozen=True)
class Camera:
    """One public camera."""

    name: str
    kind: str  # "stream" or "clip"
    url: str
    timezone: str
    credit: str
    picture: str  # address of the newest still picture
    drives_on_left: bool = False


def _caltrans(name: str, path: str, district: str, picture: str) -> Camera:
    return Camera(
        f"California: {name}", "stream",
        f"https://wzmedia.dot.ca.gov/{path}.stream/playlist.m3u8",
        "America/Los_Angeles", CALTRANS,
        f"https://cwwp2.dot.ca.gov/data/{district}/cctv/image/{picture}/{picture}.jpg",
    )


def _tfl(name: str, camera_id: str) -> Camera:
    address = f"https://s3-eu-west-1.amazonaws.com/jamcams.tfl.gov.uk/{camera_id}"
    return Camera(
        f"London: {name}", "clip", f"{address}.mp4", "Europe/London", TFL, f"{address}.jpg", drives_on_left=True,
    )


CAMERAS = (
    _caltrans("I-5 at San Juan Creek", "D12/NB5SanJuanCreek",
              "d12", "i5233valleroadonsanjuancreek"),
    _caltrans("I-405 at Newland Street", "D12/NB405Newland",
              "d12", "i405225southofnewlandstreet"),
    _caltrans("I-405 at Harbor Boulevard", "D12/SB405Harbor", "d12", "i405165harbor"),
    _caltrans("I-105 at Douglas Street", "D7/CCTV-302", "d7", "i105302douglasst"),
    _tfl("A12 Temple Mills", "00002.00821"),
    _tfl("A12 Carradale House", "00002.00323"),
    _tfl("A12 Colville Road", "00002.00823"),
    _tfl("A2 Falconwood", "00002.00335"),
)


def download_clip(camera: Camera, folder: Path) -> tuple[Path, datetime]:
    """Get the newest clip. Returns the file and when it was published."""
    target = folder / "clip.mp4"
    try:
        with urllib.request.urlopen(camera.url, timeout=20) as response:
            target.write_bytes(response.read(20_000_000))
            published = parsedate_to_datetime(response.headers["Last-Modified"])
    except (OSError, TypeError, ValueError) as error:
        raise SourceError(f"{camera.name} is not available right now. Try another camera.") from error
    return target, published.astimezone(timezone.utc)


def _get(url: str) -> bytes:
    """Download with Python, which checks the certificate of the server."""
    with urllib.request.urlopen(url, timeout=TIMEOUT_S) as response:
        return response.read(50_000_000)


def _playlist(url: str) -> tuple[list[str], bool]:
    """Addresses in a stream's playlist, and whether the stream has ended."""
    lines = [line.strip() for line in _get(url).decode("utf-8", "replace").splitlines()]
    entries = [urljoin(url, line) for line in lines if line and not line.startswith("#")]
    if not entries:
        raise ValueError("empty playlist")
    return entries, "#EXT-X-ENDLIST" in lines


class LiveStream:
    """A live stream (HLS) that always delivers the newest frame.

    Live video arrives as a playlist of short video files. One background
    thread downloads them. A second one plays them at normal speed, and frames
    that the detector has no time for are skipped. This keeps the picture live
    even on a slow computer.
    """

    is_webcam = True

    def __init__(self, camera: Camera) -> None:
        self.name = camera.name
        self._folder = TemporaryDirectory(prefix="roadguard_live_", ignore_cleanup_errors=True)
        self._stop = threading.Event()
        self._parts: Queue[Path | None] = Queue(maxsize=2)  # None means the end
        try:
            # The first playlist only lists the available picture sizes.
            self._url = _playlist(camera.url)[0][0]
            entries, _ = _playlist(self._url)
            # Start one part behind the newest, so there is always a next one.
            self._done = entries[:-2]
            first = self._download(entries[len(self._done)])
            capture = cv2.VideoCapture(str(first))
            ok, frame = capture.read()
            capture.release()
            if not ok:
                raise ValueError("no picture")
        except (OSError, ValueError) as error:
            self._folder.cleanup()
            raise SourceError(f"{camera.name} is offline right now. Try another camera.") from error
        self._parts.put(first)
        self.height, self.width = frame.shape[:2]
        # The rate at which frames are expected to be processed, not the
        # stream's own rate. The tracker uses it to know how long 1 second is.
        self.fps = 8.0
        self._latest: tuple[float, np.ndarray] | None = None
        self._ended = False
        self._news = threading.Condition()
        threading.Thread(target=self._fetch, daemon=True).start()
        threading.Thread(target=self._play, daemon=True).start()

    def _download(self, url: str) -> Path:
        """Save one part of the stream and remember that it is done."""
        path = Path(self._folder.name) / f"{time.monotonic_ns()}.ts"
        path.write_bytes(_get(url))
        self._done = [*self._done, url][-50:]
        return path

    def _hand_over(self, part: Path | None) -> None:
        """Wait for space in the queue, but not after close()."""
        while not self._stop.is_set():
            try:
                return self._parts.put(part, timeout=0.5)
            except Full:
                continue

    def _fetch(self) -> None:
        """First background thread: download new parts as they appear."""
        try:
            last_news = time.monotonic()
            while not self._stop.is_set() and time.monotonic() - last_news < TIMEOUT_S:
                entries, ended = _playlist(self._url)
                new = [url for url in entries if url not in self._done]
                for url in new:
                    self._hand_over(self._download(url))
                    last_news = time.monotonic()
                if ended:
                    break
                self._stop.wait(2)
        except (OSError, ValueError):
            pass  # the player shows what it has and then ends
        self._hand_over(None)

    def _play(self) -> None:
        """Second background thread: release each frame at its due time."""
        clock = time.monotonic()
        t = 0.0
        while not self._stop.is_set():
            try:
                part = self._parts.get(timeout=0.5)
            except Empty:
                continue
            if part is None:
                break
            capture = cv2.VideoCapture(str(part))
            rate = capture.get(cv2.CAP_PROP_FPS)
            step = 1 / rate if 1 <= rate <= 120 else 1 / 25
            while not self._stop.is_set():
                ok, frame = capture.read()
                if not ok:
                    break
                wait = clock + t - time.monotonic()
                if wait > 0:
                    time.sleep(wait)
                elif wait < -1:
                    clock -= wait  # the stream paused, so continue from now
                with self._news:
                    self._latest = (t, frame)
                    self._news.notify_all()
                t += step
            capture.release()
            part.unlink(missing_ok=True)
        with self._news:
            self._ended = True
            self._news.notify_all()
        self._folder.cleanup()

    def frames(self, stride: int = 1) -> Iterator[tuple[float, np.ndarray]]:
        """Yield (time in seconds, newest frame) until the stream ends."""
        while True:
            with self._news:
                self._news.wait_for(
                    lambda: self._latest is not None or self._ended, timeout=TIMEOUT_S
                )
                item, self._latest = self._latest, None
            if item is None:
                raise SourceError(f"{self.name} stopped sending video. Try another camera.")
            yield item

    def close(self) -> None:
        """Stop the background threads, which then delete their files."""
        self._stop.set()

    def __enter__(self) -> "LiveStream":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
