"""Lane config, setup steps, storage and error messages."""

from __future__ import annotations

import csv
import io
import json

import numpy as np
import pytest

from roadguard.analytics import Alert
from roadguard.detector import YoloDetector
from roadguard.errors import ConfigError, SourceError, WeightsError
from roadguard.lane_config import CameraConfig
from roadguard.lane_setup import LaneSetup
from roadguard.live import build_parser, run
from roadguard.storage import EvidenceStore
from roadguard.video import VideoSource, VideoWriter


def test_config_survives_save_and_load(config, tmp_path):
    path = tmp_path / "camera.json"
    config.save(path)
    assert CameraConfig.load(path) == config


def test_config_scales_to_another_resolution(config):
    scaled = config.scaled_to(800, 1200)
    assert scaled.counting_line == ((0, 600), (800, 600))
    assert scaled.lanes[0].contains((790, 1190))
    with pytest.raises(ConfigError, match="do not match"):
        config.scaled_to(1920, 1080)


def test_missing_config_tells_how_to_create_one(tmp_path):
    with pytest.raises(ConfigError, match="roadguard.lane_setup"):
        CameraConfig.load(tmp_path / "nothing.json")


@pytest.mark.parametrize("change", [
    {"lanes": None},
    {"frame_size": [0, 0]},
    {"counting_line": [[1, 1], [1, 1]]},
    {"lanes": [{"name": "A", "polygon": [[0, 0], [1, 1]], "direction": [[0, 0], [1, 1]]}]},
    {"lanes": [{"name": "A", "polygon": [[0, 0], [1, 1], [0, 1]], "direction": [[0, 0], [0, 0]]}]},
])
def test_invalid_config_is_refused(config, change):
    with pytest.raises(ConfigError):
        CameraConfig.from_dict(json.loads(json.dumps(config.to_dict() | change)))


def test_lane_setup_steps():
    setup = LaneSetup(["Inbound"])
    with pytest.raises(ConfigError, match="at least one lane"):
        setup.build("cam", (100, 100))
    for point in [(0, 0), (50, 0), (50, 90), (99, 99)]:
        setup.click(point)
    setup.undo()  # the last corner was a mistake
    setup.click((0, 90))
    setup.finish_corners()
    setup.click((25, 10))
    setup.click((25, 80))
    with pytest.raises(ConfigError, match="counting line"):
        setup.build("cam", (100, 100))
    setup.start_line()
    setup.click((0, 50))
    setup.click((50, 50))
    config = setup.build("cam", (100, 100))
    assert config.lanes[0].name == "Inbound"
    assert len(config.lanes[0].polygon) == 4
    assert config.lanes[0].direction_vector == (0, 1)


def test_alert_is_stored_with_snapshot_and_csv(tmp_path):
    frame = np.zeros((100, 200, 3), np.uint8)
    with EvidenceStore(tmp_path / "test.db") as store:
        run_id = store.start_run("video.mp4", "cam")
        # The box touches the image border on purpose.
        snapshot = store.add_alert(run_id, 3.21, Alert(7, "car", "Lane 1", (180, 0, 200, 20)), frame)
        assert snapshot.stat().st_size > 0
        rows = list(csv.DictReader(io.StringIO(store.alerts_csv(run_id))))
    assert len(rows) == 1
    assert (rows[0]["track_id"], rows[0]["class_name"], rows[0]["lane"]) == ("7", "car", "Lane 1")
    assert rows[0]["video_time_s"] == "3.21"


def test_bad_sources_give_clear_errors(tmp_path):
    with pytest.raises(SourceError, match="not found"):
        VideoSource(str(tmp_path / "missing.mp4"))
    fake = tmp_path / "fake.mp4"
    fake.write_text("this is not a video")
    with pytest.raises(SourceError, match="cannot read"):
        VideoSource(str(fake))
    with pytest.raises(SourceError, match="Webcam 99"):
        VideoSource(99)


def test_missing_weights_and_missing_config_option(tmp_path):
    with pytest.raises(WeightsError, match="not found"):
        YoloDetector(str(tmp_path / "missing.pt"))
    with pytest.raises(ConfigError, match="--no-lanes"):
        run(build_parser().parse_args(["--source", "video.mp4"]))


def test_written_video_can_be_read_again(tmp_path):
    path = tmp_path / "out.mp4"
    writer = VideoWriter(path, 64, 48, 10)
    for value in range(12):
        writer.write(np.full((48, 64, 3), value * 20, np.uint8))
    writer.close()
    with VideoSource(str(path)) as source:
        assert (source.width, source.height) == (64, 48)
        times = [t for t, _ in source.frames(stride=2)]
    assert times == pytest.approx([0, 0.2, 0.4, 0.6, 0.8, 1.0])
