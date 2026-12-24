"""Evidence log in SQLite, with CSV export."""

from __future__ import annotations

import csv
import io
import sqlite3
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from roadguard.analytics import Alert, Crossing, LaneStatus

DEFAULT_DB = Path("data/roadguard.db")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY,
    started_at TEXT NOT NULL,
    source TEXT NOT NULL,
    camera TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS alerts (
    id INTEGER PRIMARY KEY,
    run_id INTEGER NOT NULL REFERENCES runs(id),
    logged_at TEXT NOT NULL,
    video_time_s REAL NOT NULL,
    track_id INTEGER NOT NULL,
    class_name TEXT NOT NULL,
    lane TEXT NOT NULL,
    snapshot TEXT NOT NULL,
    UNIQUE (run_id, track_id)
);
CREATE TABLE IF NOT EXISTS crossings (
    id INTEGER PRIMARY KEY,
    run_id INTEGER NOT NULL REFERENCES runs(id),
    video_time_s REAL NOT NULL,
    track_id INTEGER NOT NULL,
    class_name TEXT NOT NULL,
    direction TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS congestion (
    id INTEGER PRIMARY KEY,
    run_id INTEGER NOT NULL REFERENCES runs(id),
    video_time_s REAL NOT NULL,
    lane TEXT NOT NULL,
    level TEXT NOT NULL,
    vehicles INTEGER NOT NULL,
    speed_px_per_s REAL
);
"""

ALERT_COLUMNS = (
    "id", "run_id", "logged_at", "video_time_s", "track_id", "class_name", "lane", "snapshot",
)


class EvidenceStore:
    """Save alerts, counts and congestion samples for later review."""

    def __init__(self, db_path: str | Path = DEFAULT_DB) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.snapshot_dir = self.db_path.parent / "snapshots"
        self._db = sqlite3.connect(self.db_path)
        self._db.row_factory = sqlite3.Row
        self._db.executescript(_SCHEMA)

    def __enter__(self) -> "EvidenceStore":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        """Close the database."""
        self._db.close()

    def start_run(self, source: str, camera: str) -> int:
        """Register a new processing run and return its ID."""
        with self._db:
            cursor = self._db.execute(
                "INSERT INTO runs (started_at, source, camera) VALUES (?, ?, ?)",
                (_now(), source, camera),
            )
        return int(cursor.lastrowid)

    def add_alert(self, run_id: int, t: float, alert: Alert, frame: np.ndarray) -> Path:
        """Save the alert and a snapshot of the vehicle. Returns the image path."""
        self.snapshot_dir.mkdir(parents=True, exist_ok=True)
        path = self.snapshot_dir / f"run{run_id}_track{alert.track_id}.jpg"
        image = _crop_with_context(frame, alert.box)
        # imencode + write_bytes also works for paths with non-English letters.
        path.write_bytes(cv2.imencode(".jpg", image)[1].tobytes())
        with self._db:
            self._db.execute(
                "INSERT INTO alerts (run_id, logged_at, video_time_s, track_id, "
                "class_name, lane, snapshot) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (run_id, _now(), round(t, 2), alert.track_id, alert.class_name,
                 alert.lane, path.as_posix()),
            )
        return path

    def add_crossing(self, run_id: int, t: float, crossing: Crossing) -> None:
        """Save one counted vehicle."""
        with self._db:
            self._db.execute(
                "INSERT INTO crossings (run_id, video_time_s, track_id, class_name, "
                "direction) VALUES (?, ?, ?, ?, ?)",
                (run_id, round(t, 2), crossing.track_id, crossing.class_name,
                 crossing.direction),
            )

    def add_congestion(self, run_id: int, t: float, lanes: list[LaneStatus]) -> None:
        """Save one congestion sample per lane."""
        with self._db:
            self._db.executemany(
                "INSERT INTO congestion (run_id, video_time_s, lane, level, vehicles, "
                "speed_px_per_s) VALUES (?, ?, ?, ?, ?, ?)",
                [(run_id, round(t, 2), s.lane, s.level, s.vehicles, s.speed_px_per_s)
                 for s in lanes],
            )

    def rows(self, table: str, run_id: int | None = None) -> list[dict]:
        """Read a table, optionally for one run only."""
        if table not in {"runs", "alerts", "crossings", "congestion"}:
            raise ValueError(f"Unknown table: {table}")
        query, values = f"SELECT * FROM {table}", ()
        if run_id is not None:
            query += " WHERE run_id = ?" if table != "runs" else " WHERE id = ?"
            values = (run_id,)
        return [dict(row) for row in self._db.execute(query + " ORDER BY id", values)]

    def alerts_csv(self, run_id: int | None = None) -> str:
        """Return the alerts as CSV text."""
        buffer = io.StringIO(newline="")
        writer = csv.DictWriter(buffer, fieldnames=ALERT_COLUMNS)
        writer.writeheader()
        writer.writerows(self.rows("alerts", run_id))
        return buffer.getvalue()

    def export_alerts_csv(self, path: str | Path, run_id: int | None = None) -> None:
        """Write the alerts to a CSV file that Excel opens correctly."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8-sig", newline="") as file:
            file.write(self.alerts_csv(run_id))


def _now() -> str:
    return datetime.now().isoformat(sep=" ", timespec="seconds")


def _crop_with_context(
    frame: np.ndarray, box: tuple[float, float, float, float]
) -> np.ndarray:
    """Cut out the vehicle plus some road around it, with a red box."""
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = box
    pad = max(x2 - x1, y2 - y1)
    left, top = max(int(x1 - pad), 0), max(int(y1 - pad), 0)
    right, bottom = min(int(x2 + pad), width), min(int(y2 + pad), height)
    crop = frame[top:bottom, left:right].copy()
    corner_a, corner_b = (int(x1) - left, int(y1) - top), (int(x2) - left, int(y2) - top)
    cv2.rectangle(crop, corner_a, corner_b, (0, 0, 255), 2)
    return crop
