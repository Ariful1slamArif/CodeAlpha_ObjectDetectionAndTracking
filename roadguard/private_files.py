"""Private temporary folders for website visitors, with guaranteed clean-up."""

from __future__ import annotations

import os
import shutil
import tempfile
import threading
import time
from pathlib import Path

KEEP_SECONDS = 30 * 60
SWEEP_SECONDS = 60


class PrivateFolders:
    """Creates folders and deletes each one after it is not used for a while."""

    def __init__(self, root: Path | None = None, keep_seconds: float = KEEP_SECONDS) -> None:
        self.root = root or Path(tempfile.gettempdir()) / "roadguard_visits"
        self.keep_seconds = keep_seconds
        # Nobody can be using files from before a restart.
        shutil.rmtree(self.root, ignore_errors=True)
        self.root.mkdir(parents=True, exist_ok=True)

    def open(self, folder: Path | None) -> Path:
        """Mark a folder as used just now. Creates one if it is missing."""
        if folder is None or not folder.is_dir():
            return Path(tempfile.mkdtemp(dir=self.root))
        os.utime(folder)
        return folder

    def sweep(self) -> None:
        """Delete every folder that was not used recently."""
        limit = time.time() - self.keep_seconds
        for folder in self.root.iterdir():
            try:
                if folder.stat().st_mtime < limit:
                    shutil.rmtree(folder, ignore_errors=True)
            except OSError:
                continue  # already gone

    def sweep_forever(self) -> None:
        """Start a background thread that sweeps every minute."""
        def work() -> None:
            while True:
                time.sleep(SWEEP_SECONDS)
                self.sweep()

        threading.Thread(target=work, daemon=True).start()
