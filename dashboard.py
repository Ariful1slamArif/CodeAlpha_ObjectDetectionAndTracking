"""RoadGuard dashboard.  Run:  streamlit run dashboard.py"""

from __future__ import annotations

import json
import time
from pathlib import Path
from uuid import uuid4

import altair as alt
import cv2
import pandas as pd
import streamlit as st

from roadguard.detector import DEFAULT_WEIGHTS, YoloDetector
from roadguard.errors import ConfigError, RoadGuardError
from roadguard.lane_config import CameraConfig
from roadguard.pipeline import RoadGuardPipeline
from roadguard.storage import DEFAULT_DB, EvidenceStore
from roadguard.video import VideoSource, VideoWriter

CONFIG_DIR = Path("configs")
UPLOAD_DIR = Path("data/uploads")
OUTPUT_DIR = Path("output")
NO_LANES = "None (detection and tracking only)"
UPLOAD_CONFIG = "Upload a JSON file"
VIEW_WIDTH = 960  # smaller preview images keep the browser fast
PREVIEW_INTERVAL_S = 0.1
SERIES_COLOURS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
LEVEL_ICONS = {"Low": "🟢", "Medium": "🟡", "High": "🔴"}


@st.cache_resource(show_spinner="Loading the YOLO model...")
def load_detector(weights: str, confidence: float, image_size: int) -> YoloDetector:
    """Load the model once and reuse it."""
    return YoloDetector(weights, confidence, image_size)


def choose_source() -> str | None:
    """Sidebar: uploaded video or webcam."""
    if st.sidebar.radio("Video source", ["Upload a video", "Webcam"]) == "Webcam":
        st.sidebar.caption("Uses a camera on the computer that runs this dashboard.")
        return str(st.sidebar.number_input("Webcam number", 0, 9, 0))
    upload = st.sidebar.file_uploader("Video file", ["mp4", "avi", "mov", "mkv", "webm"])
    if upload is None:
        return None
    # Save once per upload. The name is ours, so an odd file name cannot
    # point outside the upload folder.
    if st.session_state.get("upload_id") != upload.file_id:
        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        path = UPLOAD_DIR / f"{uuid4().hex}{Path(upload.name).suffix.lower()}"
        path.write_bytes(upload.getbuffer())
        st.session_state.upload_id, st.session_state.upload_path = upload.file_id, str(path)
    return st.session_state.upload_path


def choose_config() -> CameraConfig | None:
    """Sidebar: lane config from the configs folder or an uploaded file."""
    files = {path.stem: path for path in sorted(CONFIG_DIR.glob("*.json"))}
    choice = st.sidebar.selectbox("Lane config", [*files, UPLOAD_CONFIG, NO_LANES])
    if choice == NO_LANES:
        return None
    if choice != UPLOAD_CONFIG:
        return CameraConfig.load(files[choice])
    upload = st.sidebar.file_uploader("Lane config", ["json"])
    if upload is None:
        raise ConfigError(
            "Upload a lane config, or create one with: python -m roadguard.lane_setup "
            "--source <video or webcam number> --output configs/my_camera.json"
        )
    try:
        return CameraConfig.from_dict(json.loads(upload.getvalue()))
    except (json.JSONDecodeError, UnicodeDecodeError, AttributeError) as error:
        raise ConfigError(f"This file is not a valid lane config: {error}") from error


def process(source_name: str, config: CameraConfig | None, detector: YoloDetector, stride: int) -> None:
    """Process the source and show it live. Results stay in the session."""
    st.button("Stop", help="Stops here and keeps the results so far")
    picture, status = st.empty(), st.empty()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with VideoSource(source_name) as source, EvidenceStore(DEFAULT_DB) as store:
        stride = 1 if source.is_webcam else stride
        pipeline = RoadGuardPipeline(source, detector, config, store, stride)
        output = OUTPUT_DIR / f"run_{pipeline.run_id}.mp4"
        writer = VideoWriter(output, source.width, source.height, source.fps / stride)
        # Stored now, so the results are still there if the user presses Stop.
        st.session_state.run_id = pipeline.run_id
        st.session_state.output = str(output)
        last_preview = 0.0
        try:
            for t, frame in source.frames(stride):
                result = pipeline.process(frame, t)
                writer.write(result.image)
                for alert in result.analysis.alerts:
                    st.toast(f"Wrong way: {alert.class_name} #{alert.track_id} in {alert.lane}", icon="🚨")
                if time.monotonic() - last_preview >= PREVIEW_INTERVAL_S:
                    last_preview = time.monotonic()
                    height = round(source.height * VIEW_WIDTH / source.width)
                    small = cv2.resize(result.image, (VIEW_WIDTH, height), interpolation=cv2.INTER_AREA)
                    picture.image(small, channels="BGR")
                    levels = "  |  ".join(
                        f"{s.lane}: {LEVEL_ICONS[s.level]} {s.level}" for s in result.analysis.congestion
                    )
                    status.caption(f"{t:.1f} s  |  {result.fps:.1f} FPS  |  {levels}")
        finally:
            # Also runs when Stop interrupts the script, so the MP4 is playable.
            writer.close()


def time_chart(data: pd.DataFrame, column: str, title: str) -> alt.LayerChart:
    """Line chart over video time, one line per lane, with a hover tooltip."""
    lanes = list(data["lane"].unique())
    x = alt.X("video_time_s:Q", title="Video time (s)", axis=alt.Axis(grid=False))
    base = alt.Chart(data).encode(
        x=x,
        y=alt.Y(f"{column}:Q", title=title, scale=alt.Scale(zero=True)),
        color=alt.Color(
            "lane:N", title="Lane",
            scale=alt.Scale(domain=lanes, range=SERIES_COLOURS[: max(len(lanes), 1)]),
        ),
        tooltip=[
            alt.Tooltip("lane", title="Lane"),
            alt.Tooltip("video_time_s", title="Time (s)", format=".1f"),
            alt.Tooltip("vehicles", title="Vehicles"),
            alt.Tooltip("speed_px_per_s", title="Speed (px/s)", format=".0f"),
            alt.Tooltip("level", title="Congestion"),
        ],
    )
    nearest = alt.selection_point(nearest=True, on="pointerover", fields=["video_time_s"], empty=False)
    points = base.mark_circle(size=70).encode(
        opacity=alt.condition(nearest, alt.value(1), alt.value(0))
    ).add_params(nearest)
    return (base.mark_line(strokeWidth=2) + points).properties(height=260)


def show_counts(store: EvidenceStore, run_id: int) -> None:
    """Counts by class and direction, and congestion over time."""
    crossings = pd.DataFrame(store.rows("crossings", run_id))
    congestion = pd.DataFrame(store.rows("congestion", run_id))
    if crossings.empty:
        st.info("No vehicle has crossed the counting line in this run.")
    else:
        st.subheader("Vehicles counted")
        totals = crossings["direction"].value_counts()
        for column, (direction, total) in zip(st.columns(len(totals) + 1), totals.items()):
            column.metric(direction.capitalize(), total)
        table = crossings.groupby(["class_name", "direction"]).size().reset_index(name="vehicles")
        bars = alt.Chart(table).encode(
            y=alt.Y("class_name:N", title=None, sort="-x"),
            x=alt.X("vehicles:Q", title="Vehicles", axis=alt.Axis(tickMinStep=1)),
            tooltip=["class_name", "direction", "vehicles"],
        )
        labels = bars.mark_text(align="left", dx=4, color="gray").encode(text="vehicles:Q")
        shapes = bars.mark_bar(size=16, cornerRadiusEnd=4, color=SERIES_COLOURS[0])
        st.altair_chart(
            (shapes + labels).properties(height=130).facet(row=alt.Row("direction:N", title=None))
        )

    if not congestion.empty:
        st.subheader("Congestion over time")
        latest = congestion.groupby("lane", sort=False).tail(1)
        for column, row in zip(st.columns(len(latest)), latest.itertuples()):
            column.metric(row.lane, f"{LEVEL_ICONS[row.level]} {row.level}")
        st.altair_chart(time_chart(congestion, "vehicles", "Vehicles in lane"))
        st.altair_chart(time_chart(congestion, "speed_px_per_s", "Typical speed (px/s)"))
        st.caption("Speed is in image pixels per second. The camera is not calibrated, so it is not km/h.")
        with st.expander("Show the numbers"):
            st.dataframe(congestion.drop(columns=["id", "run_id"]), hide_index=True)


def show_alerts(store: EvidenceStore, run_id: int) -> None:
    """Alert snapshots."""
    alerts = store.rows("alerts", run_id)
    if not alerts:
        st.info("No wrong-way vehicle was found in this run.")
        return
    columns = st.columns(3)
    for index, alert in enumerate(alerts):
        with columns[index % 3].container(border=True):
            if Path(alert["snapshot"]).is_file():
                st.image(alert["snapshot"])
            else:
                st.caption("Snapshot file is missing")
            st.markdown(f"**#{alert['track_id']} {alert['class_name']}** in {alert['lane']}")
            st.caption(f"Video time {alert['video_time_s']:.1f} s, logged {alert['logged_at']}")


def show_downloads(store: EvidenceStore, run_id: int, output: Path | None) -> None:
    """CSV and annotated video."""
    st.download_button(
        "Download alerts (CSV)", store.alerts_csv(run_id).encode("utf-8-sig"),
        f"roadguard_alerts_run{run_id}.csv", "text/csv",
    )
    if output and output.is_file():
        video = output.read_bytes()
        st.download_button("Download annotated video (MP4)", video, output.name, "video/mp4")
        st.video(video)
    else:
        st.info("The annotated video of this run is not on this computer any more.")


def show_results() -> None:
    """Results of the current run, or of an earlier one picked from the list."""
    if not DEFAULT_DB.is_file():
        st.info("Pick a video or webcam in the sidebar, then press Start.")
        return
    with EvidenceStore(DEFAULT_DB) as store:
        runs = {run["id"]: run for run in reversed(store.rows("runs"))}
        if not runs:
            st.info("Pick a video or webcam in the sidebar, then press Start.")
            return
        ids = list(runs)
        current = st.session_state.get("run_id")
        run_id = st.selectbox(
            "Run", ids, index=ids.index(current) if current in runs else 0,
            format_func=lambda i: f"Run {i}: {runs[i]['camera']}, {runs[i]['started_at']}",
        )
        counts, alerts, downloads = st.tabs(["Counts and congestion", "Alerts", "Downloads"])
        with counts:
            show_counts(store, run_id)
        with alerts:
            show_alerts(store, run_id)
        with downloads:
            show_downloads(store, run_id, OUTPUT_DIR / f"run_{run_id}.mp4")


def main() -> None:
    """Page layout."""
    st.set_page_config("RoadGuard", "🚦", layout="wide")
    st.title("RoadGuard")
    st.caption("Wrong-way, counting and congestion monitoring for road cameras")
    try:
        source = choose_source()
        config = choose_config()
        with st.sidebar.expander("Detection settings"):
            weights = st.text_input("Model weights", DEFAULT_WEIGHTS)
            confidence = st.slider("Minimum confidence", 0.05, 0.9, 0.2, 0.05)
            image_size = st.select_slider("Detector input size", [480, 640, 960, 1280], 640)
            stride = st.slider("Process every Nth frame", 1, 5, 1)
        if st.sidebar.button("Start", type="primary", disabled=source is None):
            process(source, config, load_detector(weights, confidence, image_size), stride)
            st.rerun()  # replaces the live view with the finished results
    except RoadGuardError as error:
        st.error(str(error))
    show_results()


main()
