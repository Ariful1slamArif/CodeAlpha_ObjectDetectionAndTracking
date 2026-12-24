"""Parts that only the website uses."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from roadguard import onnx_detector
from roadguard.analytics import TrafficAnalyzer
from roadguard.errors import SourceError, WeightsError
from roadguard.live_cameras import CAMERAS, Camera, LiveStream, download_clip
from roadguard.private_files import PrivateFolders
from roadguard.simple_layout import build_layout
from roadguard.video import VideoSource, VideoWriter
from tests.conftest import vehicle


@pytest.fixture
def clip(tmp_path):
    path = tmp_path / "clip.mp4"
    writer = VideoWriter(path, 640, 360, 25)
    for value in range(25):
        writer.write(np.full((360, 640, 3), value * 10, np.uint8))
    writer.close()
    return path


def alerts(config, x, start, speed):
    analyzer = TrafficAnalyzer(config)
    found = []
    for frame in range(90):
        t = frame / 30
        found += analyzer.update([vehicle((x, start + speed * t))], t).alerts
    return [a.lane for a in found], dict(analyzer.counter.counts)


def test_two_way_layout_judges_each_side():
    config = build_layout((400, 600), ["Towards the camera", "Away from the camera"])
    assert alerts(config, 100, 200, 120) == ([], {("car", "towards camera"): 1})
    assert alerts(config, 300, 500, -120) == ([], {("car", "away from camera"): 1})
    assert alerts(config, 300, 200, 120)[0] == ["Right side"]


def test_sideways_layout_uses_a_vertical_counting_line():
    config = build_layout((400, 600), ["Left to right"], line_position=0.5)
    assert config.counting_line == ((200, 0), (200, 600))
    assert config.lanes[0].direction_vector == (1, 0)
    analyzer = TrafficAnalyzer(config)
    for frame in range(90):
        analyzer.update([vehicle((50 + 4 * frame, 300))], frame / 30)
    assert dict(analyzer.counter.counts) == {("car", "to the right"): 1}


@pytest.mark.parametrize("divider", [0.0, 1.0])
def test_layout_accepts_extreme_dividers(divider):
    build_layout((400, 600), ["Towards the camera"] * 2, divider, divider)


def test_large_video_is_made_smaller(clip):
    with VideoSource(str(clip), max_side=320) as source:
        assert (source.width, source.height) == (320, 180)
        assert all(frame.shape == (180, 320, 3) for _, frame in source.frames())


def test_live_stream_skips_old_frames_and_ends_with_a_message(clip):
    # Local files stand in for the stream, so the test needs no internet.
    folder = clip.parent
    (folder / "part2.mp4").write_bytes(clip.read_bytes())
    (folder / "parts.m3u8").write_text(
        "#EXTM3U\n#EXTINF:1,\nclip.mp4\n#EXTINF:1,\npart2.mp4\n#EXT-X-ENDLIST\n"
    )
    (folder / "main.m3u8").write_text("#EXTM3U\n#EXT-X-STREAM-INF:BANDWIDTH=1\nparts.m3u8\n")
    camera = Camera("Test", "stream", (folder / "main.m3u8").as_uri(), "UTC", "", "")
    times = []
    with LiveStream(camera) as source, pytest.raises(SourceError, match="stopped"):
        for t, _ in source.frames():
            times.append(t)
    assert times == sorted(set(times))
    assert times[-1] == pytest.approx(49 / 25, abs=0.05)  # both parts were played


def test_offline_camera_gives_a_clear_error(tmp_path):
    with pytest.raises(SourceError, match="offline"):
        LiveStream(Camera("Test", "stream", (tmp_path / "none.m3u8").as_uri(), "UTC", "", ""))
    with pytest.raises(SourceError, match="not available"):
        download_clip(Camera("Test", "clip", "http://127.0.0.1:9/x.mp4", "UTC", "", ""), tmp_path)


def test_camera_list_is_https_and_unique():
    assert len({c.name for c in CAMERAS}) == len(CAMERAS)
    assert all(c.url.startswith("https://") and c.credit for c in CAMERAS)
    assert all(c.picture.startswith("https://") for c in CAMERAS)


def test_damaged_model_download_is_refused(tmp_path, monkeypatch):
    wrong = tmp_path / "wrong.bin"
    wrong.write_bytes(b"not a model")
    monkeypatch.setattr(onnx_detector, "MODEL_URL", wrong.as_uri())
    target = tmp_path / "model.onnx"
    with pytest.raises(WeightsError, match="damaged"):
        onnx_detector.download_model(target)
    assert not target.exists()


def test_unused_private_folders_are_deleted(tmp_path):
    folders = PrivateFolders(tmp_path / "visits", keep_seconds=60)
    old, active = folders.open(None), folders.open(None)
    assert old != active
    for folder in (old, active):
        (folder / "upload.video").write_bytes(b"x")
        os.utime(folder, (0, 0))
    assert folders.open(active) == active  # used again just now
    folders.sweep()
    assert not old.exists() and (active / "upload.video").exists()
    assert folders.open(old) != old  # a visitor who returns starts clean


def test_private_folders_of_an_earlier_server_are_deleted(tmp_path):
    left_over = PrivateFolders(tmp_path / "visits").open(None)
    PrivateFolders(tmp_path / "visits")
    assert not left_over.exists()


def test_website_opens_without_errors():
    testing = pytest.importorskip("streamlit.testing.v1")
    app = Path(__file__).parent.parent / "webapp" / "app.py"
    page = testing.AppTest.from_file(str(app), default_timeout=60).run()
    assert not page.exception and not page.error
    assert "Start watching" in [button.label for button in page.button]


def open_upload_page(auth=None):
    """The page "Check a video" of the website, with the given sign-in settings."""
    from streamlit.testing.v1 import AppTest

    def page():
        from webapp import app

        app.upload_page()

    test = AppTest.from_function(page, default_timeout=60)
    if auth is not None:
        test.secrets["auth"] = auth
    test.run()
    assert not test.exception
    return test, bool(test.get("file_uploader"))


# Made-up values
AUTH = {
    "redirect_uri": "http://localhost:8501/oauth2callback",
    "cookie_secret": "fake",
    "client_id": "fake",
    "client_secret": "fake",
    "server_metadata_url": "https://accounts.google.com/.well-known/openid-configuration",
}


def test_upload_is_open_with_a_notice_when_sign_in_is_not_set_up():
    page, upload = open_upload_page()
    assert upload and "not set up" in page.info[0].value


@pytest.mark.parametrize("auth", [{**AUTH, "client_secret": " "}, {}, "text"])
def test_incomplete_sign_in_shows_a_message_and_closes_the_upload(auth):
    page, upload = open_upload_page(auth)
    assert not upload and "not set up correctly" in page.error[0].value


def test_incomplete_sign_in_names_the_missing_setting():
    page, _ = open_upload_page({**AUTH, "client_secret": ""})
    assert page.caption[0].value.endswith("Missing in `[auth]`: `client_secret`.")


def test_complete_sign_in_asks_the_visitor_to_sign_in():
    page, upload = open_upload_page(AUTH)
    assert not upload and [button.label for button in page.button] == ["Sign in with Google"]
