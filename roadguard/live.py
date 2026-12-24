"""Live view for the command line.  Run:  python -m roadguard.live --help"""

from __future__ import annotations

import argparse
import sys
import time

import cv2

from roadguard.detector import DEFAULT_WEIGHTS, YoloDetector
from roadguard.errors import ConfigError, RoadGuardError
from roadguard.lane_config import CameraConfig
from roadguard.pipeline import RoadGuardPipeline
from roadguard.storage import DEFAULT_DB, EvidenceStore
from roadguard.video import VideoSource, VideoWriter

WINDOW = "RoadGuard (press Q to quit)"


def positive_int(text: str) -> int:
    """argparse type for whole numbers from 1."""
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be 1 or more")
    return value


def build_parser() -> argparse.ArgumentParser:
    """Command line options."""
    parser = argparse.ArgumentParser(description="RoadGuard live traffic monitor")
    parser.add_argument("--source", default="0", help="webcam number or video file (default 0)")
    parser.add_argument("--config", help="lane config JSON made with roadguard.lane_setup")
    parser.add_argument("--no-lanes", action="store_true",
                        help="only detect and track, without a lane config")
    parser.add_argument("--weights", default=DEFAULT_WEIGHTS, help="YOLO weights")
    parser.add_argument("--conf", type=float, default=0.2, help="minimum confidence")
    parser.add_argument("--imgsz", type=positive_int, default=640,
                        help="detector input size; larger finds smaller vehicles but is slower")
    parser.add_argument("--device", help="cpu, cuda:0 ... (default: automatic)")
    parser.add_argument("--stride", type=positive_int, default=1,
                        help="process every Nth frame of a file")
    parser.add_argument("--save", help="write the annotated video to this MP4 file")
    parser.add_argument("--csv", help="write this run's alerts to a CSV file")
    parser.add_argument("--db", default=str(DEFAULT_DB), help="evidence database")
    parser.add_argument("--no-display", action="store_true", help="run without a window")
    parser.add_argument("--max-frames", type=positive_int, help="stop after this many frames")
    return parser


def run(args: argparse.Namespace) -> None:
    """Process the source until it ends or the user quits."""
    if args.no_lanes:
        config = None
    elif args.config:
        config = CameraConfig.load(args.config)
    else:
        raise ConfigError(
            "No lane config given. Use --config <file.json>, or --no-lanes to only "
            "detect and track.\nCreate a config with:  python -m roadguard.lane_setup "
            f"--source {args.source} --output configs/my_camera.json"
        )

    with VideoSource(args.source) as source, EvidenceStore(args.db) as store:
        detector = YoloDetector(args.weights, args.conf, args.imgsz, args.device)
        # A webcam delivers new frames all the time, so skipping makes no sense.
        stride = 1 if source.is_webcam else args.stride
        pipeline = RoadGuardPipeline(source, detector, config, store, stride)
        print(f"Source {source.name}: {source.width}x{source.height} at {source.fps:.1f} FPS, "
              f"model on {detector.device}")
        writer = None
        frames = 0
        started = time.perf_counter()
        try:
            for t, frame in source.frames(stride):
                result = pipeline.process(frame, t)
                frames += 1
                for alert in result.analysis.alerts:
                    print(f"[{t:7.2f}s] WRONG WAY: {alert.class_name} "
                          f"#{alert.track_id} in {alert.lane}")
                if args.save:
                    if writer is None:
                        writer = VideoWriter(args.save, source.width, source.height,
                                             source.fps / stride)
                    writer.write(result.image)
                if not args.no_display and not _show(result.image):
                    break
                if args.max_frames and frames >= args.max_frames:
                    break
        except KeyboardInterrupt:
            print("Stopped.")
        finally:
            if writer:
                writer.close()
            if not args.no_display:
                cv2.destroyAllWindows()

        elapsed = time.perf_counter() - started
        print(f"Processed {frames} frames in {elapsed:.1f}s ({frames / elapsed:.1f} FPS overall)")
        counter = pipeline.analyzer.counter
        if counter:
            for (class_name, direction), number in sorted(counter.counts.items()):
                print(f"Counted {number:3d}  {class_name:<10} {direction}")
            print(f"Counted {sum(counter.counts.values()):3d}  in total")
        print(f"Wrong-way alerts: {len(pipeline.analyzer.wrong_way.alerted)}")
        if args.csv:
            store.export_alerts_csv(args.csv, pipeline.run_id)
            print(f"Alerts saved to {args.csv}")


def _show(image) -> bool:
    """Show a frame. Returns False when the user wants to quit."""
    height, width = image.shape[:2]
    if width > 1280:
        image = cv2.resize(image, (1280, round(height * 1280 / width)),
                           interpolation=cv2.INTER_AREA)
    cv2.imshow(WINDOW, image)
    key = cv2.waitKey(1) & 0xFF
    if key in (ord("q"), 27):
        return False
    return cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) >= 1


def main() -> int:
    """Entry point."""
    try:
        run(build_parser().parse_args())
    except RoadGuardError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
