"""Run video input, YOLO tracking, and rules together."""

import argparse
from collections import defaultdict
import sys
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.rules.config import RulesConfig, load_zones
from src.rules.engine import RuleEvent, RulesEngine, is_night
from src.video_input.video_reader import VideoReader


LEVEL_COLORS = {
    "LOW": (0, 255, 255),
    "MEDIUM": (0, 165, 255),
    "HIGH": (0, 0, 255),
}
RULE_NAMES = ("zone_intrusion", "night", "loitering", "vehicle_in_zone")
MAX_WIDTH = 1280
MAX_HEIGHT = 720


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run detection, tracking, and rules on a video.")
    parser.add_argument("--source", required=True, help="Path to a video file")
    parser.add_argument("--zones", required=True, help="Zones JSON path")
    parser.add_argument("--night", choices=("auto", "on", "off"), default="auto")
    parser.add_argument("--clock-start", default="22:00")
    parser.add_argument("--loiter-seconds", type=float, default=20.0)
    parser.add_argument("--loiter-radius", type=float, default=RulesConfig().loiter_radius_frac)
    parser.add_argument("--conf", type=float, default=0.4)
    parser.add_argument("--skip", type=int, default=1)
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
        polygon = __import__("numpy").array(points, dtype="int32")
        cv2.fillPoly(overlay, [polygon], (255, 180, 0))
        cv2.polylines(image, [polygon], True, (255, 180, 0), 2)
        x, y = points[0]
        cv2.putText(image, zone.name, (x + 5, max(22, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 180, 0), 2)
    return cv2.addWeighted(overlay, 0.12, image, 0.88, 0)


def draw_text_lines(image, lines, start_y):
    for index, line in enumerate(lines):
        y = start_y + index * 22
        cv2.putText(image, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)


def update_event_stats(stats, events: list[RuleEvent]):
    frame_levels = set()
    for event in events:
        frame_levels.add(event.level)
        key = (event.track_id, event.group)
        track = stats["tracks"].setdefault(
            key,
            {"first": {rule: None for rule in RULE_NAMES}, "max_score": 0, "level": event.level},
        )
        for rule in event.rules:
            if track["first"][rule] is None:
                track["first"][rule] = event.time_s
        if event.score > track["max_score"]:
            track["max_score"] = event.score
            track["level"] = event.level
    for level in frame_levels:
        stats["levels"][level] += 1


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

    config = RulesConfig(
        zones=zones,
        night_mode=args.night,
        clock_start=args.clock_start,
        loiter_seconds=args.loiter_seconds,
        loiter_radius_frac=args.loiter_radius,
    )
    engine = RulesEngine(config)
    engine.reset()
    stats = {"levels": defaultdict(int), "tracks": {}}
    highest_event: RuleEvent | None = None
    processed = 0
    started = time.perf_counter()
    try:
        for frame_data in reader.frames():
            if frame_data.frame_number % args.skip != 0:
                continue
            frame = frame_data.image
            frame_size = (frame.shape[1], frame.shape[0])
            detections = detector.track(frame)
            events = engine.process(detections, frame_data.timestamp_seconds, frame_size)
            update_event_stats(stats, events)
            for event in events:
                if highest_event is None or event.score > highest_event.score:
                    highest_event = event
            processed += 1

            if not args.no_display:
                shown = draw_zones(frame.copy(), zones)
                event_by_track = {(event.track_id, event.group): event for event in events}
                for detection in detections:
                    x1, y1, x2, y2 = detection.box
                    event = event_by_track.get((detection.track_id, detection.group))
                    color = LEVEL_COLORS.get(event.level, (0, 200, 0)) if event else (0, 200, 0)
                    label = f"ID {detection.track_id} {detection.group}"
                    if event:
                        label += f" {event.score} {event.level}"
                    cv2.rectangle(shown, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(shown, label, (x1, max(22, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

                highest = max(events, key=lambda event: event.score, default=None)
                night_text = "on" if is_night(frame_data.timestamp_seconds, config) else "off"
                highest_level = highest.level if highest else "NONE"
                header = f"Frame: {frame_data.frame_number}  Time: {frame_data.timestamp_seconds:.2f}s  Night: {night_text}  Events: {len(events)}  Highest: {highest_level}"
                cv2.rectangle(shown, (0, 0), (shown.shape[1], 32), (0, 0, 0), -1)
                cv2.putText(shown, header, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1)
                if highest:
                    draw_text_lines(shown, highest.reasons, shown.shape[0] - 22 * len(highest.reasons) - 10)
                cv2.imshow("Rules Demo", fit_display(shown))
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
    average_fps = processed / elapsed if elapsed > 0 else 0.0
    print("Summary:")
    print(f"Frames processed: {processed}")
    print(f"Elapsed seconds: {elapsed:.2f}")
    print(f"Average processing FPS: {average_fps:.2f}")
    print("Settings used:")
    print(f"night mode: {args.night}")
    print(f"clock start: {args.clock_start}")
    print(f"loiter seconds: {args.loiter_seconds}")
    print(f"loiter radius: {args.loiter_radius}")
    print(f"conf: {args.conf}")
    print(f"skip: {args.skip}")
    print(f"Frames with LOW events: {stats['levels']['LOW']}")
    print(f"Frames with MEDIUM events: {stats['levels']['MEDIUM']}")
    print(f"Frames with HIGH events: {stats['levels']['HIGH']}")
    print("Event tracks:")
    print("track id | group | zone_intrusion | night | loitering | vehicle_in_zone | maximum score | level")
    rows = sorted(stats["tracks"].items(), key=lambda item: (-item[1]["max_score"], str(item[0])))
    for (track_id, group), track in rows:
        times = ["-" if track["first"][rule] is None else f"{track['first'][rule]:.2f}" for rule in RULE_NAMES]
        print(f"{track_id} | {group} | " + " | ".join(times) + f" | {track['max_score']} | {track['level']}")
    print("Top 5 tracks by maximum score:")
    for (track_id, group), track in rows[:5]:
        print(f"{track_id} | {group} | {track['max_score']} | {track['level']}")
    print("Highest-score event of the run:")
    if highest_event is None:
        print("No rule event")
    else:
        print(f"time: {highest_event.time_s:.2f}")
        print(f"track id: {highest_event.track_id}")
        print(f"group: {highest_event.group}")
        print(f"score: {highest_event.score}")
        print(f"level: {highest_event.level}")
        for reason in highest_event.reasons:
            print(f"reason: {reason}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
