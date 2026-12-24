"""Download the demo clip from Wikimedia Commons.

"I495 towards i270 spur from bradley blvd" by G. Edward Johnson, CC BY 4.0
https://commons.wikimedia.org/wiki/File:I495_towards_i270_spur_from_bradley_blvd_20201123_171152609.webm
"""

from __future__ import annotations

import shutil
import sys
import urllib.request
from pathlib import Path

NAME = "I495_towards_i270_spur_from_bradley_blvd_20201123_171152609.webm"
URL = f"https://upload.wikimedia.org/wikipedia/commons/transcoded/d/d6/{NAME}/{NAME}.1080p.vp9.webm"
TARGET = Path("data/videos/i495_demo.webm")


def main() -> int:
    """Download once. A partial download never looks like a finished one."""
    if TARGET.exists():
        print(f"Already there: {TARGET}")
        return 0
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    partial = TARGET.with_suffix(".part")
    # Wikimedia refuses requests without a descriptive user agent.
    request = urllib.request.Request(URL, headers={"User-Agent": "RoadGuard-demo/1.0"})
    try:
        with urllib.request.urlopen(request, timeout=60) as response, partial.open("wb") as file:
            shutil.copyfileobj(response, file)
    except OSError as error:
        print(f"Error: download failed: {error}", file=sys.stderr)
        return 1
    partial.replace(TARGET)
    print(f"Saved {TARGET}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
