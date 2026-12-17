"""Run the video, tracking, rules, and alerts pipeline."""

import argparse
from collections import Counter
from datetime import datetime
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.alerts.manager import AlertConfig, AlertManager, LEVEL_COLORS
from src.rules.config import RulesConfig, load_zones
from src.rules.engine import RulesEngine, is_night
from src.video_input.video_reader import VideoReader

MAX_WIDTH = 1280
MAX_HEIGHT = 720
LEVELS = ("MEDIUM", "HIGH")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run video tracking, rules, and alerts.")
    parser.add_argument("--source", required=True, help="Video file path or stream name")
    parser.add_argument("--zones", required=True, help="Zones JSON file path")
    parser.add_argument("--camera-name", default="Border_Camera_01")
    parser.add_argument("--night", choices=("auto", "on", "off"), default="auto")
    parser.add_argument("--clock-start", default="22:00")
    parser.add_argument("--loiter-seconds", type=float, default=20.0)
    parser.add_argument("--loiter-radius", type=float, default=RulesConfig().loiter_radius_frac)
    parser.add_argument("--conf", type=float, default=0.4)
    parser.add_argument("--skip", type=int, default=1)
    parser.add_argument("--min-level", choices=LEVELS, default="MEDIUM")
    parser.add_argument("--no-snapshots", action="store_true")
    parser.add_argument("--save-jsonl", metavar="PATH", help="Write the run's alerts as JSON Lines")
    parser.add_argument("--no-display", action="store_true")
    parser.add_argument("--max-frames", type=int, default=None)
    return parser.parse_args()


def fit_display(image):
    height, width = image.shape[:2]
    scale = min(MAX_WIDTH / width, MAX_HEIGHT / height, 1.0)
    if scale < 1.0:
        return cv2.resize(image, (int(width * scale), int(height * scale)), interpolation=cv2.INTER_AREA)
    return image.copy()


def draw_zones(image, zones):
    overlay = image.copy()
    for zone in zones:
        points = [(int(x * image.shape[1]), int(y * image.shape[0])) for x, y in zone.points]
        polygon = np.array(points, dtype="int32")
        cv2.fillPoly(overlay, [polygon], (255, 180, 0))
        cv2.polylines(image, [polygon], True, (255, 180, 0), 2)
        x, y = points[0]
        cv2.putText(image, zone.name, (x + 5, max(22, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 180, 0), 2)
    return cv2.addWeighted(overlay, 0.12, image, 0.88, 0)


def draw_label(image, text: str, x: int, y: int, color: tuple[int, int, int]) -> None:
    height, width = image.shape[:2]
    (text_width, text_height), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
    x = max(0, min(x, max(0, width - text_width - 8)))
    baseline_y = y - 6
    if baseline_y - text_height - baseline < 0:
        baseline_y = y + text_height + baseline + 6
    baseline_y = max(text_height + baseline, min(height - 2, baseline_y))
    cv2.rectangle(
        image,
        (x, max(0, baseline_y - text_height - baseline)),
        (min(width - 1, x + text_width + 8), min(height - 1, baseline_y + 2)),
        color,
        -1,
    )
    cv2.putText(image, text, (x + 4, baseline_y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)


def save_jsonl(path_text: str, alerts) -> Path:
    output_path = Path(path_text)
    if not output_path.is_absolute():
        output_path = Path.cwd() / output_path
    try:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8", newline="\n") as file:
            for alert in alerts:
                file.write(json.dumps(alert.to_dict(), ensure_ascii=False) + "\n")
    except OSError as exc:
        raise RuntimeError(f"Could not write JSON Lines file '{output_path}': {exc}") from exc
    return output_path


def main() -> int:
    args = parse_args()
    if args.skip < 1:
        print("Error: --skip must be at least 1.")
        return 1
    if args.loiter_seconds < 0:
        print("Error: --loiter-seconds cannot be negative.")
        return 1
    if not 0.005 <= args.loiter_radius <= 0.5:
        print("Error: --loiter-radius must be between 0.005 and 0.5.")
        return 1
    if args.max_frames is not None and args.max_frames < 1:
        print("Error: --max-frames must be at least 1.")
        return 1
    try:
        zones = load_zones(args.zones)
    except (OSError, ValueError) as exc:
        print(f"Error: {exc}")
        return 1

    reader = VideoReader(args.source)
    try:
        reader.open()
    except RuntimeError as exc:
        print(f"Error: {exc}")
        return 1
    try:
        from src.detection.detector import Detector

        detector = Detector(conf=args.conf)
    except Exception as exc:
        reader.release()
        print(f"Error: {exc}")
        return 1

    rules_config = RulesConfig(
        zones=zones,
        night_mode=args.night,
        clock_start=args.clock_start,
        loiter_seconds=args.loiter_seconds,
        loiter_radius_frac=args.loiter_radius,
    )
    engine = RulesEngine(rules_config)
    engine.reset()
    manager = AlertManager(
        AlertConfig(
            camera_name=args.camera_name,
            source=args.source,
            min_level=args.min_level,
            snapshots_enabled=not args.no_snapshots,
        )
    )
    manager.reset()
    processed = 0
    last_banner = None
    started = time.perf_counter()
    try:
        for frame_data in reader.frames():
            if frame_data.frame_number % args.skip != 0:
                continue
            frame = frame_data.image
            frame_size = (frame.shape[1], frame.shape[0])
            detections = detector.track(frame)
            events = engine.process(detections, frame_data.timestamp_seconds, frame_size)
            new_alerts = manager.process(events, frame, frame_data.timestamp_seconds)
            if new_alerts:
                latest = new_alerts[-1]
                last_banner = (len(manager.all_alerts), latest, latest.video_time_s)
            processed += 1

            if not args.no_display:
                shown = draw_zones(frame.copy(), zones)
                events_by_track = {(event.track_id, event.group): event for event in events}
                for detection in detections:
                    x1, y1, x2, y2 = detection.box
                    event = events_by_track.get((detection.track_id, detection.group))
                    color = LEVEL_COLORS.get(event.level, (0, 200, 0)) if event else (0, 200, 0)
                    cv2.rectangle(shown, (x1, y1), (x2, y2), color, 2)
                    draw_label(shown, f"ID {detection.track_id} {detection.group}", x1, y1, color)
                night_text = "on" if is_night(frame_data.timestamp_seconds, rules_config) else "off"
                header = (
                    f"Frame: {frame_data.frame_number}  Time: {frame_data.timestamp_seconds:.2f}s  "
                    f"Night: {night_text}  Alerts so far: {len(manager.all_alerts)}"
                )
                cv2.rectangle(shown, (0, 0), (shown.shape[1], 32), (0, 0, 0), -1)
                cv2.putText(shown, header, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1)
                if last_banner is not None:
                    number, alert, alert_time = last_banner
                    if frame_data.timestamp_seconds - alert_time <= 2.0:
                        banner = f"ALERT #{number} {alert.level} {alert.group} ID {alert.track_id} ({alert.score})"
                        cv2.rectangle(shown, (0, 38), (min(shown.shape[1] - 1, 780), 72), LEVEL_COLORS[alert.level], -1)
                        cv2.putText(shown, banner, (10, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
                cv2.imshow("Alerts Demo", fit_display(shown))
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            if args.max_frames is not None and processed >= args.max_frames:
                break
    except Exception as exc:
        print(f"Error while processing video: {exc}")
        return 1
    finally:
        reader.release()
        if not args.no_display:
            cv2.destroyAllWindows()

    elapsed = time.perf_counter() - started
    all_alerts = manager.all_alerts
    level_counts = Counter(alert.level for alert in all_alerts)
    jsonl_path = None
    if args.save_jsonl:
        try:
            jsonl_path = save_jsonl(args.save_jsonl, all_alerts)
        except RuntimeError as exc:
            print(f"Error: {exc}")
            return 1

    print("Settings used:")
    print(f"source: {args.source}")
    print(f"zones: {args.zones}")
    print(f"camera name: {args.camera_name}")
    print(f"night: {args.night}")
    print(f"clock start: {args.clock_start}")
    print(f"loiter seconds: {args.loiter_seconds}")
    print(f"loiter radius: {args.loiter_radius}")
    print(f"conf: {args.conf}")
    print(f"skip: {args.skip}")
    print(f"minimum alert level: {args.min_level}")
    print(f"snapshots enabled: {not args.no_snapshots}")
    print(f"Frames processed: {processed}")
    print(f"Elapsed seconds: {elapsed:.2f}")
    print(f"Average processing FPS: {processed / elapsed if elapsed > 0 else 0.0:.2f}")
    print(f"Alerts created: {len(all_alerts)}")
    print(f"MEDIUM alerts: {level_counts['MEDIUM']}")
    print(f"HIGH alerts: {level_counts['HIGH']}")
    print("Alert records:")
    print("number | video_time_s | track_id | group | level | score | rules | snapshot_path")
    for number, alert in enumerate(all_alerts, start=1):
        print(
            f"{number} | {alert.video_time_s} | {alert.track_id} | {alert.group} | "
            f"{alert.level} | {alert.score} | {alert.rules} | {alert.snapshot_path}"
        )
    print(f"Snapshots folder: {manager.snapshot_run_dir if not args.no_snapshots else 'disabled'}")
    if jsonl_path is not None:
        print(f"JSON Lines file: {jsonl_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
