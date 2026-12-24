"""RoadGuard website.  Run:  streamlit run webapp/app.py

Made for many visitors on one small server, so unlike dashboard.py it
  * keeps every visitor's files in a private temporary folder,
  * limits how long and how many analyses run at the same time,
  * only opens cameras from a fixed list.
"""

from __future__ import annotations

import base64
import sys
import threading
import time
from collections import Counter
from collections.abc import Mapping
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
from roadguard.results_view import show_alerts, show_counts, show_downloads  # noqa: E402
from roadguard.simple_layout import DIRECTIONS, build_layout  # noqa: E402
from roadguard.storage import EvidenceStore  # noqa: E402
from roadguard.video import VideoSource, VideoWriter  # noqa: E402

STATIC = Path(__file__).resolve().parent / "static"
REPO = "https://github.com/Ariful1slamArif/CodeAlpha_ObjectDetectionAndTracking"
MAX_SECONDS = 60  # of video per analysis
MAX_WAIT_SECONDS = 300  # real time per analysis, so nobody blocks a place
MAX_SIDE = 1280  # larger videos are made smaller
TARGET_FPS = 10  # frames analysed per second of an uploaded video
MAX_AT_ONCE = 2  # analyses at the same time on the whole server
PREVIEW_INTERVAL_S = 0.3
PREVIEW_WIDTH = 720
LIVE, UPLOAD = "stream", "upload"
AUTH_KEYS = ("redirect_uri", "cookie_secret", "client_id", "client_secret", "server_metadata_url")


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
def sign_in_problem() -> str | None:
    """None when Google sign-in is set up, else what is wrong.

    An empty text means that the owner has not set it up at all. The text only
    names the settings and never contains their values.
    """
    try:
        auth = st.secrets.get("auth")
    except FileNotFoundError as error:  # Streamlit also uses this for a broken file
        return "" if "No secrets found" in str(error) else "The secrets are not valid TOML."
    if auth is None:
        return ""
    if not isinstance(auth, Mapping):
        return "`auth` must be a section that starts with `[auth]`."
    missing = [key for key in AUTH_KEYS if not str(auth.get(key, "")).strip()]
    return f"Missing in `[auth]`: {', '.join(f'`{key}`' for key in missing)}." if missing else None


def signed_in() -> bool:
    """True when this visitor is signed in."""
    return sign_in_problem() is None and bool(st.user.get("is_logged_in"))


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
    """Simple questions about the road.

    Where people drive on the left, as in Bangladesh and the UK, the left side
    of the picture normally drives away from the camera.
    """
    options = list(DIRECTIONS)
    two_way = st.radio("Road", ["One-way", "Two-way"], index=1, horizontal=True) == "Two-way"
    first = st.selectbox(
        "Left side drives" if two_way else "Traffic drives", options, index=int(drives_on_left)
    )
    top = bottom = 50
    directions = [first]
    if two_way:
        directions.append(
            st.selectbox("Right side drives", options, index=int(not drives_on_left))
        )
    with st.expander("Move the lines"):
        if two_way:
            top = st.slider("Divider at the top", 0, 100, 50, format="%d%%")
            bottom = st.slider("Divider at the bottom", 0, 100, 50, format="%d%%")
        line = st.slider("Counting line", 10, 90, 60, format="%d%%")
    st.caption("The arrows on the picture must show the legal driving direction.")
    size = (picture.shape[1], picture.shape[0])
    return build_layout(size, directions, top / 100, bottom / 100, line / 100)


def draw_layout(picture: np.ndarray, config: CameraConfig) -> np.ndarray:
    """The picture with the lanes, arrows and counting line on it."""
    counter = LineCounter(config.counting_line, config.direction_labels)
    return Overlay(config).draw(picture, [], set(), [], counter, 0.0)


# --------------------------------------------------------------------------
# Analysis
# --------------------------------------------------------------------------
def show_live(slot, image: np.ndarray) -> None:
    """Send a picture inside the page's own connection.

    st.image makes the browser download every picture separately. Far from the
    server, the next picture arrives before that download ends, so the visitor
    would see a frozen image.
    """
    scale = min(PREVIEW_WIDTH / image.shape[1], 1)
    small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    data = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 70])[1].tobytes()
    source = "data:image/jpeg;base64," + base64.b64encode(data).decode()
    slot.html(f'<img class="live" alt="Live picture with detected vehicles" src="{source}">')


def analyse(kind: str, source: VideoSource | LiveStream, config: CameraConfig | None, screen) -> None:
    """Process the source, show it live and keep the results for this visitor."""
    folder = private_folder()
    seen: dict[int, str] = {}
    with screen.container():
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
            "picture": None,
        }
        length = MAX_SECONDS
        if kind != LIVE:
            length = min(source.frame_count / source.fps, length) if source.frame_count else length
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
                    st.toast(f"Possible wrong way: {alert.class_name} #{alert.track_id}", icon=":material/warning:")
                if time.monotonic() - last_preview >= PREVIEW_INTERVAL_S:
                    last_preview = time.monotonic()
                    show_live(picture, result.image)
                    st.session_state.result["picture"] = result.image
                    levels = "".join(
                        f", {s.lane.lower()} traffic {s.level.lower()}"
                        for s in result.analysis.congestion
                    )
                    status.progress(
                        min(t / length, 1.0), f"{t:.0f} of {length:.0f} s, {result.fps:.1f} FPS{levels}"
                    )
        finally:
            if writer:
                writer.close()


def run_analysis(kind: str, open_source, config: CameraConfig | None, screen, action) -> None:
    """Take a free place, run the analysis and give the place back."""
    forget_results()
    slots = get_slots()
    if not slots.acquire(blocking=False):
        st.session_state.notice = "All places are in use right now. Please try again in a minute."
        st.rerun()
    action.button("Stop and show results", icon=":material/stop_circle:", width="stretch")
    try:
        with screen, st.spinner("Connecting to the video..."):
            source = open_source()
        with source:
            analyse(kind, source, config, screen)
    except RoadGuardError as error:
        st.session_state.notice = str(error)
    finally:
        slots.release()
    st.rerun()  # back to the normal page, now with the results


def show_screen(screen, idle) -> None:
    """What the big screen shows while nothing is running."""
    result = st.session_state.get("result")
    last = result["picture"] if result else None
    if last is not None:
        screen.image(last, channels="BGR", width="stretch", caption="Last picture of this run")
    else:
        screen.image(idle, channels="BGR", width="stretch")


def show_notice() -> None:
    """A message that was left by the previous run of the page."""
    notice = st.session_state.pop("notice", None)
    if notice:
        st.warning(notice, icon=":material/info:")


def show_results(kinds: tuple[str, ...]) -> None:
    """Results of this visitor's last analysis, if it was made on this page."""
    folder = private_folder()  # first, because it drops results that were cleaned up
    result = st.session_state.get("result")
    if not result or result["kind"] not in kinds:
        return
    st.html('<div class="lane"></div>')
    st.header("Results")
    vehicles = Counter(name for name in result["seen"].values() if name in VEHICLE_CLASSES)
    people = sum(name == "person" for name in result["seen"].values())
    columns = st.columns(4)
    columns[0].metric("Vehicles tracked", sum(vehicles.values()), border=True)
    for column, (name, number) in zip(columns[1:], vehicles.most_common(3)):
        column.metric(name.capitalize(), number, border=True)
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
    st.html("""
<div class="hero">
  <div class="sign"><h1>RoadGuard</h1>
  <p>Finds wrong-way drivers, counts traffic and shows where it jams.
  Try it on a real road camera below.</p></div>
  <small>Real output of RoadGuard. <a href="/how-it-works">Photo credit</a></small>
</div>""")
    st.header("Watch a live road")
    show_notice()
    # Open on the camera where it is closest to noon. Keep the choice after that.
    if "camera" not in st.session_state:
        st.session_state.camera = min(
            range(len(CAMERAS)), key=lambda i: abs(local_time(CAMERAS[i]).hour - 12)
        )
    # A widget's value is lost when its page is hidden, so store it again.
    st.session_state.camera = st.session_state.camera
    controls, monitor = st.columns([1, 2], gap="large")
    screen = monitor.empty()
    with controls:
        index = st.selectbox(
            "Camera", range(len(CAMERAS)), format_func=lambda i: CAMERAS[i].name,
            key="camera", on_change=forget_results,
        )
        camera = CAMERAS[index]
        live = camera.kind == LIVE
        with st.container(horizontal=True):
            st.badge(
                "Live video" if live else "Newest 10-second clip",
                icon=":material/videocam:" if live else ":material/update:",
                color="red" if live else "blue",
            )
            st.badge(
                f"{local_time(camera):%H:%M} there", color="gray",
                icon=":material/light_mode:" if is_daytime(camera) else ":material/dark_mode:",
            )
        if not is_daytime(camera):
            st.caption("It may be dark there now. RoadGuard finds far fewer vehicles at night.")
        config, idle = None, camera.picture
        if st.toggle("Check lanes", help="Finds wrong-way driving, counts vehicles and measures congestion"):
            picture = camera_picture(index)
            config = choose_layout(picture, camera.drives_on_left)
            idle = draw_layout(picture, config)
        action = st.empty()
        start = action.button(
            "Start watching", type="primary", icon=":material/play_arrow:", width="stretch"
        )
        st.caption(f"{camera.credit}.")
    if start:
        def open_source() -> VideoSource | LiveStream:
            if live:
                return LiveStream(camera)
            path, _ = download_clip(camera, private_folder())
            return VideoSource(str(path))

        run_analysis(camera.kind, open_source, config, screen, action)
    show_screen(screen, idle)
    show_results((LIVE, "clip"))


def upload_page() -> None:
    """Check the visitor's own video."""
    st.title("Check a video")
    problem = sign_in_problem()
    if problem:  # the owner wants a sign-in, so do not let everybody in
        st.error(
            "Google sign-in is not set up correctly, so videos cannot be checked right now. "
            "The live cameras still work.", icon=":material/error:",
        )
        st.caption(f"For the owner of this site: {problem}")
        return
    if problem is None and not signed_in():
        st.write("Sign in to check your own road video. It is free.")
        st.button(
            "Sign in with Google", type="primary", icon=":material/login:", on_click=st.login
        )
        st.caption("RoadGuard does not save your name or email address. [Privacy](/privacy)")
        return
    if problem == "":
        st.info("Google sign-in is not set up here, so anyone can use this page.", icon=":material/info:")
    st.write(f"Upload a road video from a camera that stands still. The first {MAX_SECONDS} seconds are checked.")
    show_notice()
    upload = st.file_uploader("Road video", ["mp4", "mov", "avi", "mkv", "webm"])
    st.caption(
        f"Only you can see it, and it is deleted {KEEP_SECONDS // 60} minutes after you last "
        "used the page. Upload only videos you are allowed to use."
    )
    if upload is None:
        return
    path = private_folder() / "upload.video"  # never use the visitor's file name
    if st.session_state.get("upload_id") != upload.file_id:
        forget_results()
        path.write_bytes(upload.getbuffer())
        st.session_state.upload_id = upload.file_id
    try:
        with VideoSource(str(path), MAX_SIDE) as source:
            picture = source.first_frame.copy()
    except RoadGuardError:  # its text contains a folder name of the server
        st.error("This file cannot be read as a video. Try an MP4 file.", icon=":material/error:")
        return
    controls, monitor = st.columns([1, 2], gap="large")
    screen = monitor.empty()
    with controls:
        config, idle = None, picture
        if st.toggle(
            "Check lanes", value=True,
            help="Finds wrong-way driving, counts vehicles and measures congestion",
        ):
            config = choose_layout(picture)
            idle = draw_layout(picture, config)
        action = st.empty()
        start = action.button(
            "Start checking", type="primary", icon=":material/play_arrow:", width="stretch"
        )
    if start:
        run_analysis(UPLOAD, lambda: VideoSource(str(path), MAX_SIDE), config, screen, action)
    show_screen(screen, idle)
    show_results((UPLOAD,))


def about_page() -> None:
    """What it does and what it cannot do."""
    st.title("How it works")
    words, demo = st.columns([1, 1], gap="large")
    words.markdown("""
**1. Find.** The YOLO26 model finds cars, buses, trucks, motorcycles, bicycles and people in
every picture.

**2. Follow.** A SORT tracker gives each one a number and follows it from picture to picture.

**3. Judge.** An alert appears only when a vehicle moves against its lane for a full second and
over at least its own width. Vehicles are counted when they cross the yellow line, and a lane is
congested when many vehicles move slowly.
""")
    demo.image(str(ROOT / "docs" / "demo.gif"), width="stretch")
    demo.caption(
        "Simulated alerts: everyone in this clip drives correctly. The legal direction of the "
        "middle lane was reversed to show what an alert looks like."
    )
    st.header("What it cannot do")
    st.markdown("""
- It does not know rickshaws or CNG auto-rickshaws. It can miss them or call them something else.
- It misses many vehicles at night, in rain and far from the camera.
- It cannot tell the speed in km/h, because the cameras are not calibrated.
- **It makes mistakes.** Always check the picture yourself. Never use an alert alone to accuse or
  fine anybody, and do not use this site for emergencies.
""")
    st.header("Credits")
    st.markdown(f"""
- Live cameras: [Caltrans](https://cwwp2.dot.ca.gov/vm/streamlist.htm) (California Department of
  Transportation) and Transport for London. Powered by TfL Open Data. Neither runs or endorses
  this site.
- Highway pictures: [I495 towards i270 spur from bradley blvd](https://commons.wikimedia.org/wiki/File:I495_towards_i270_spur_from_bradley_blvd_20201123_171152609.webm)
  by G. Edward Johnson, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0), cropped, with
  boxes and labels added.
- Detection: [Ultralytics YOLO](https://github.com/ultralytics/ultralytics).
- Built by Ariful Islam Arif for the CodeAlpha AI internship. The code is open source under
  AGPL-3.0 on [GitHub]({REPO}).
""")


def privacy_page() -> None:
    """What happens with a visitor's data."""
    st.title("Privacy")
    st.markdown(f"""
**Your videos.** An uploaded video is used only to make your results. Other visitors cannot see
it. The video, the results and the alert pictures are deleted from the server
{KEEP_SECONDS // 60} minutes after you last used the page.

**Your account.** If you sign in with Google, RoadGuard receives your name, email address and
profile picture. It shows your name on the page and saves none of it. A cookie keeps you signed
in until you sign out.

**People on the road.** RoadGuard does no face recognition and reads no number plates. Pictures
from public cameras are deleted in the same way as your videos.

**Other companies.** The site runs on Streamlit Community Cloud in the United States, loads its
typeface from Google Fonts and shows still pictures directly from Caltrans and Transport for
London. These services see your IP address, as with any website.

**Questions.** Ask on [GitHub]({REPO}/issues). Issues are public, so leave out private details.
""")


def main() -> None:
    """Page frame: menu, page and footer."""
    st.set_page_config("RoadGuard", str(STATIC / "logo.svg"), layout="wide")
    st.html(STATIC / "style.css")
    st.logo(str(STATIC / "wordmark.svg"), size="large")
    page = st.navigation([
        st.Page(live_page, title="Live cameras", icon=":material/videocam:", default=True),
        st.Page(upload_page, title="Check a video", icon=":material/upload:", url_path="check-a-video"),
        st.Page(about_page, title="How it works", icon=":material/help:", url_path="how-it-works"),
        st.Page(privacy_page, title="Privacy", icon=":material/lock:", url_path="privacy"),
    ], position="top")
    show_account()
    try:
        page.run()
    except RoadGuardError as error:
        st.error(str(error), icon=":material/error:")
    st.html(
        '<div class="foot">RoadGuard by Ariful Islam Arif. A student project that can make '
        f'mistakes. <a href="{REPO}">Source code</a></div>'
    )


if __name__ == "__main__":
    main()
