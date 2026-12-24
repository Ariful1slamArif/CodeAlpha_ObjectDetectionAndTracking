"""RoadGuard website.  Run:  streamlit run webapp/app.py

Made for many visitors on one small server, so unlike dashboard.py it
  * keeps every visitor's files in a private temporary folder,
  * limits how long and how many analyses run at the same time,
  * only opens cameras from a fixed list.
"""

from __future__ import annotations

import sys
import threading
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from zoneinfo import ZoneInfo

import cv2
import numpy as np
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # the roadguard package is one folder up

from roadguard.analytics import LineCounter  # noqa: E402
from roadguard.detector import VEHICLE_CLASSES  # noqa: E402
from roadguard.errors import RoadGuardError  # noqa: E402
from roadguard.lane_config import CameraConfig  # noqa: E402
from roadguard.live_cameras import CAMERAS, Camera, LiveStream, download_clip  # noqa: E402
from roadguard.onnx_detector import OnnxDetector, download_model  # noqa: E402
from roadguard.overlay import Overlay  # noqa: E402
from roadguard.pipeline import RoadGuardPipeline  # noqa: E402
from roadguard.private_files import KEEP_SECONDS, PrivateFolders  # noqa: E402
from roadguard.results_view import (  # noqa: E402
    LEVEL_ICONS, show_alerts, show_counts, show_downloads,
)
from roadguard.simple_layout import DIRECTIONS, build_layout  # noqa: E402
from roadguard.storage import EvidenceStore  # noqa: E402
from roadguard.video import VideoSource, VideoWriter  # noqa: E402

REPO = "https://github.com/Ariful1slamArif/CodeAlpha_ObjectDetectionAndTracking"
MAX_SECONDS = 60  # of video per analysis
MAX_WAIT_SECONDS = 300  # real time per analysis, so nobody blocks a place
MAX_SIDE = 1280  # larger videos are made smaller
TARGET_FPS = 10  # frames analysed per second of an uploaded video
MAX_AT_ONCE = 2  # analyses at the same time on the whole server
PREVIEW_INTERVAL_S = 0.2
LIVE, CLIP, UPLOAD = "stream", "clip", "upload"


# --------------------------------------------------------------------------
# Shared by all visitors
# --------------------------------------------------------------------------
@st.cache_resource(show_spinner="Starting the detector. The first visit takes a moment...")
def get_detector() -> OnnxDetector:
    """Load the model once for everybody."""
    return OnnxDetector(download_model(ROOT / "weights" / "yolo26n.onnx"))


@st.cache_resource
def get_slots() -> threading.BoundedSemaphore:
    """Free places for running analyses."""
    return threading.BoundedSemaphore(MAX_AT_ONCE)


@st.cache_resource
def get_folders() -> PrivateFolders:
    """Folders of all visitors, with one clean-up thread."""
    folders = PrivateFolders()
    folders.sweep_forever()
    return folders


@st.cache_data(ttl=300, max_entries=16, show_spinner="Getting a picture from the camera...")
def camera_picture(index: int) -> np.ndarray:
    """One frame of a public camera, for the lane setup."""
    camera = CAMERAS[index]
    if camera.kind == LIVE:
        with LiveStream(camera) as source:
            return next(source.frames())[1]
    with TemporaryDirectory() as folder:
        path, _ = download_clip(camera, Path(folder))
        with VideoSource(str(path)) as source:
            return source.first_frame.copy()


# --------------------------------------------------------------------------
# Sign in
# --------------------------------------------------------------------------
def sign_in_ready() -> bool:
    """True when the owner has set up Google sign-in in the app secrets."""
    try:
        return "auth" in st.secrets
    except FileNotFoundError:
        return False


def signed_in() -> bool:
    """True when this visitor is signed in."""
    return sign_in_ready() and bool(st.user.is_logged_in)


def show_account() -> None:
    """Who is signed in, with a button to sign out."""
    if signed_in():
        name = st.user.get("name") or st.user.get("email")
        with st.container(horizontal=True, vertical_alignment="center"):
            st.caption(f"Signed in as {name}")
            st.button("Sign out", on_click=st.logout, type="tertiary")


# --------------------------------------------------------------------------
# This visitor's private files
# --------------------------------------------------------------------------
def private_folder() -> Path:
    """Temporary folder that only this visit knows. Unused folders are deleted."""
    before = st.session_state.get("folder")
    folder = get_folders().open(before)
    if folder != before:  # new visit, or the old folder was cleaned up
        st.session_state.folder = folder
        st.session_state.pop("result", None)
        st.session_state.pop("upload_id", None)
    return folder


def forget_results() -> None:
    """Drop the results of an earlier analysis, including its files."""
    st.session_state.pop("result", None)
    folder = private_folder()
    for path in [folder / "result.mp4", *folder.glob("snapshots/*.jpg"), *folder.glob("*.db")]:
        path.unlink(missing_ok=True)


# --------------------------------------------------------------------------
# Lane setup
# --------------------------------------------------------------------------
def choose_layout(picture: np.ndarray, drives_on_left: bool = True) -> CameraConfig:
    """Simple questions about the road, with a live preview.

    Where people drive on the left, as in Bangladesh and the UK, the left side
    of the picture normally drives away from the camera.
    """
    controls, preview = st.columns([1, 2])
    size = (picture.shape[1], picture.shape[0])
    options = list(DIRECTIONS)
    with controls:
        two_way = st.radio("Road", ["One-way", "Two-way"], index=1, horizontal=True) == "Two-way"
        first = st.selectbox(
            "Left side drives" if two_way else "Traffic drives", options, index=int(drives_on_left)
        )
        if two_way:
            second = st.selectbox("Right side drives", options, index=int(not drives_on_left))
            top = st.slider("Divider at the top", 0, 100, 50, format="%d%%") / 100
            bottom = st.slider("Divider at the bottom", 0, 100, 50, format="%d%%") / 100
            directions = [first, second]
        else:
            top = bottom = 0.5
            directions = [first]
        line = st.slider("Counting line", 10, 90, 60, format="%d%%") / 100
    config = build_layout(size, directions, top, bottom, line)
    image = Overlay(config).draw(picture, [], set(), [], LineCounter(config.counting_line), 0.0)
    with preview:
        st.image(image, channels="BGR", caption="The arrows must show the legal driving direction.")
    return config


# --------------------------------------------------------------------------
# Analysis
# --------------------------------------------------------------------------
def analyse(kind: str, source: VideoSource | LiveStream, config: CameraConfig | None) -> None:
    """Process the source, show it live and keep the results for this visitor."""
    folder = private_folder()
    seen: dict[int, str] = {}
    st.button("Stop", help="Stops here and keeps the results so far")
    picture, status = st.empty(), st.empty()
    with EvidenceStore(folder / "roadguard.db") as store:
        stride = 1 if kind == LIVE else max(round(source.fps / TARGET_FPS), 1)
        pipeline = RoadGuardPipeline(source, get_detector(), config, store, stride)
        # Operators do not keep their footage, so neither do we. Only a
        # visitor's own video can be downloaded with the boxes on it.
        writer = (
            VideoWriter(folder / "result.mp4", source.width, source.height, source.fps / stride)
            if kind == UPLOAD else None
        )
        st.session_state.result = {
            "run_id": pipeline.run_id, "kind": kind, "seen": seen, "lanes": config is not None,
        }
        last_preview = 0.0
        started = time.monotonic()
        try:
            for t, frame in source.frames(stride):
                if t > MAX_SECONDS or time.monotonic() - started > MAX_WAIT_SECONDS:
                    break
                result = pipeline.process(frame, t)
                seen.update({track.track_id: track.class_name for track in result.tracks})
                if writer:
                    writer.write(result.image)
                for alert in result.analysis.alerts:
                    st.toast(f"Possible wrong way: {alert.class_name} #{alert.track_id}", icon="🚨")
                if time.monotonic() - last_preview >= PREVIEW_INTERVAL_S:
                    last_preview = time.monotonic()
                    picture.image(result.image, channels="BGR", width="stretch")
                    levels = "".join(
                        f"  |  {s.lane}: {LEVEL_ICONS[s.level]} {s.level}"
                        for s in result.analysis.congestion
                    )
                    status.caption(f"{t:.0f} of {MAX_SECONDS} s  |  {result.fps:.1f} FPS{levels}")
        finally:
            if writer:
                writer.close()


def run_analysis(kind: str, open_source, config: CameraConfig | None) -> None:
    """Take a free place, run the analysis and give the place back."""
    forget_results()
    slots = get_slots()
    if not slots.acquire(blocking=False):
        st.warning("Other visitors are using all places right now. Please try again in a minute.")
        return
    try:
        with st.spinner("Connecting..."):
            source = open_source()
        with source:
            analyse(kind, source, config)
    finally:
        slots.release()
    st.rerun()  # replaces the live picture with the finished results


def show_results() -> None:
    """Results of this visitor's last analysis."""
    folder = private_folder()  # first, because it drops results that were cleaned up
    result = st.session_state.get("result")
    if not result:
        return
    st.divider()
    st.header("Results")
    vehicles = Counter(name for name in result["seen"].values() if name in VEHICLE_CLASSES)
    people = sum(name == "person" for name in result["seen"].values())
    columns = st.columns(4)
    columns[0].metric("Vehicles tracked", sum(vehicles.values()))
    for column, (name, number) in zip(columns[1:], vehicles.most_common(3)):
        column.metric(name.capitalize(), number)
    if people:
        st.caption(f"People tracked: {people}")
    st.caption("A vehicle that is hidden for a while can get a new ID and be tracked twice.")

    with EvidenceStore(folder / "roadguard.db") as store:
        names = (["Counts and congestion", "Alerts"] if result["lanes"] else []) + (
            ["Downloads"] if result["kind"] == UPLOAD else []
        )
        for name, tab in zip(names, st.tabs(names) if names else []):
            with tab:
                if name == "Alerts":
                    st.caption("An alert is only a hint. Always check the picture yourself.")
                    show_alerts(store, result["run_id"])
                elif name == "Downloads":
                    show_downloads(store, result["run_id"], folder / "result.mp4")
                else:
                    show_counts(store, result["run_id"])


# --------------------------------------------------------------------------
# Pages
# --------------------------------------------------------------------------
def local_time(camera: Camera) -> datetime:
    """The time at the camera."""
    return datetime.now(ZoneInfo(camera.timezone))


def is_daytime(camera: Camera) -> bool:
    """Rough check that works in winter too."""
    return 8 <= local_time(camera).hour < 16


def live_page() -> None:
    """Watch a public camera."""
    # Open on the camera where it is closest to noon. Keep the choice after that.
    if "camera" not in st.session_state:
        st.session_state.camera = min(
            range(len(CAMERAS)), key=lambda i: abs(local_time(CAMERAS[i]).hour - 12)
        )
    # A widget's value is lost when its page is hidden, so store it again.
    st.session_state.camera = st.session_state.camera
    index = st.selectbox(
        "Camera", range(len(CAMERAS)), format_func=lambda i: CAMERAS[i].name,
        key="camera", on_change=forget_results,
    )
    camera = CAMERAS[index]
    kind = (
        "Live video stream." if camera.kind == LIVE
        else "Newest 10-second clip. The operator replaces it every few minutes."
    )
    st.caption(f"{kind} Local time there: {local_time(camera):%H:%M}. {camera.credit}.")
    if not is_daytime(camera):
        st.info("It may be dark there now, so fewer vehicles will be found. "
                "Daytime cameras work much better.")
    config = None
    if st.toggle("Also check lanes (wrong way, counting, congestion)"):
        st.caption("Operators can turn these cameras, so check that the arrows fit the road.")
        config = choose_layout(camera_picture(index), camera.drives_on_left)
    if st.button("Start watching", type="primary"):
        def open_source() -> VideoSource | LiveStream:
            if camera.kind == LIVE:
                return LiveStream(camera)
            path, published = download_clip(camera, private_folder())
            minutes = max(int((datetime.now(timezone.utc) - published).total_seconds() // 60), 0)
            st.caption(f"This clip was published {minutes} minutes ago.")
            return VideoSource(str(path))

        run_analysis(camera.kind, open_source, config)


def upload_page() -> None:
    """Check the visitor's own video."""
    if sign_in_ready() and not signed_in():
        st.write("Sign in to check your own road video. It is free.")
        st.button("Sign in with Google", type="primary", on_click=st.login)
        st.caption("Only used to let you in. RoadGuard does not save your name or email address.")
        return
    st.caption(
        f"Up to 100 MB. The first {MAX_SECONDS} seconds are analysed. Your video is only used "
        f"for this and is deleted {KEEP_SECONDS // 60} minutes after you last used the page. "
        "Upload only videos you may use."
    )
    upload = st.file_uploader("Road video", ["mp4", "mov", "avi", "mkv", "webm"])
    if upload is None:
        return
    path = private_folder() / "upload.video"  # never use the visitor's file name
    if st.session_state.get("upload_id") != upload.file_id:
        forget_results()
        path.write_bytes(upload.getbuffer())
        st.session_state.upload_id = upload.file_id
    with VideoSource(str(path), MAX_SIDE) as source:
        picture = source.first_frame.copy()
    config = None
    if st.toggle("Check lanes (wrong way, counting, congestion)", value=True):
        config = choose_layout(picture)
    if st.button("Start checking", type="primary"):
        run_analysis(UPLOAD, lambda: VideoSource(str(path), MAX_SIDE), config)


def about_page() -> None:
    """What it is and what it cannot do."""
    st.image(str(ROOT / "docs" / "demo.gif"))
    st.caption(
        "Simulated example: everyone in this clip drives correctly. The legal direction of the "
        "middle lane was reversed to show what an alert looks like. Clip: G. Edward Johnson, "
        "[CC BY 4.0](https://creativecommons.org/licenses/by/4.0), "
        "[source](https://commons.wikimedia.org/wiki/File:I495_towards_i270_spur_from_bradley_blvd_20201123_171152609.webm), "
        "boxes added."
    )
    st.markdown(f"""
RoadGuard finds vehicles with the YOLO26 model, follows each one with a SORT tracker and warns
when a vehicle keeps driving against its lane.

**What it cannot do**
- It does not know rickshaws or CNG auto-rickshaws, so it can miss them or give them a wrong name.
- It misses more vehicles at night, in rain and far from the camera.
- It makes mistakes. Do not use it to accuse or fine anybody.

**Privacy**: no face recognition, no number plate reading. Files are deleted
{KEEP_SECONDS // 60} minutes after you last used the page.

Built by Ariful Islam Arif for the CodeAlpha AI internship. The code is open source under AGPL-3.0:
[GitHub]({REPO}).
""")


def main() -> None:
    """Page layout."""
    st.set_page_config("RoadGuard", "🚦", layout="wide")
    st.title("RoadGuard")
    st.write("Watch real traffic cameras, or check your own road video for wrong-way driving and congestion.")
    show_account()
    pages = {"Live cameras": live_page, "My video": upload_page, "About": about_page}
    choice = st.segmented_control(
        "Page", list(pages), default="Live cameras", required=True, label_visibility="collapsed",
        on_change=forget_results,
    )
    try:
        pages[choice]()
    except RoadGuardError as error:
        st.error(str(error))
    if choice != "About":
        show_results()


main()
