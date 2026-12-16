"""Run the detection module on a video file."""

import argparse
import sys
import time
from collections import Counter
from collections import deque
from pathlib import Path

import cv2

# Allow `python src/detection/demo.py` to import the existing src package.
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.detection.detector import DEFAULT_CONF, Detector
from src.detection.track_stats import TrackStats
from src.video_input.video_reader import VideoReader

COLORS = {"person": (0, 200, 0), "vehicle": (0, 165, 255), "animal": (255, 100, 0)}
GROUPS = ("person", "vehicle", "animal")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Detect people, vehicles, and animals in a video.")
    parser.add_argument("--source", required=True, help="Path to a video file")
    parser.add_argument("--conf", type=float, default=DEFAULT_CONF, help="YOLO confidence threshold (0 to 1)")
    parser.add_argument("--skip", type=int, default=1, help="Run detection on every Nth frame")
    parser.add_argument("--no-display", action="store_true", help="Do not open a display window")
    parser.add_argument("--max-frames", type=int, default=None, help="Stop after this many processed frames")
    parser.add_argument(
        "--track",
        action="store_true",
        help="Track objects with ByteTrack (tracking works best with --skip 1 or 2)",
    )
    return parser.parse_args()


def fit_display(image):
    height, width = image.shape[:2]
    scale = min(1280 / width, 720 / height, 1.0)
    if scale < 1.0:
        return cv2.resize(image, (int(width * scale), int(height * scale)))
    return image.copy()


def main() -> int:
    args = parse_args()
    if args.skip < 1:
        print("Error: --skip must be at least 1.")
        return 1
    if args.max_frames is not None and args.max_frames < 1:
        print("Error: --max-frames must be at least 1.")
        return 1
    reader = VideoReader(args.source)
    try:
        reader.open()
    except RuntimeError as exc:
        print(f"Error: {exc}")
        return 1
    try:
        detector = Detector(conf=args.conf)
    except Exception as exc:
        reader.release()
        print(f"Error: {exc}")
        return 1
    processed = 0
    totals = Counter()
    track_stats = TrackStats()
    trails: dict[tuple[str, int], deque[tuple[int, int]]] = {}
    started = time.perf_counter()
    try:
        for frame_data in reader.frames():
            if frame_data.frame_number % args.skip != 0:
                continue
            detections = detector.track(frame_data.image) if args.track else detector.detect(frame_data.image)
            processed += 1
            totals.update(d.group for d in detections)
            if args.track:
                track_stats.update(detections, frame_data.timestamp_seconds)

            if not args.no_display:
                shown = frame_data.image.copy()
                if args.track:
                    for detection in detections:
                        if detection.track_id is None:
                            continue
                        x1, y1, x2, y2 = detection.box
                        key = (detection.group, detection.track_id)
                        points = trails.setdefault(key, deque(maxlen=30))
                        points.append(((x1 + x2) // 2, (y1 + y2) // 2))
                    for (group, _track_id), points in trails.items():
                        color = COLORS[group]
                        for point_a, point_b in zip(points, list(points)[1:]):
                            cv2.line(shown, point_a, point_b, color, 2)
                for detection in detections:
                    x1, y1, x2, y2 = detection.box
                    color = COLORS[detection.group]
                    if args.track and detection.track_id is not None:
                        label = f"ID {detection.track_id} {detection.group} {detection.confidence:.2f}"
                    else:
                        label = f"{detection.group} {detection.class_name} {detection.confidence:.2f}"
                    cv2.rectangle(shown, (x1, y1), (x2, y2), color, 2)
                    (text_w, text_h), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
                    label_y = y1 - 6
                    if label_y - text_h - baseline < 0:
                        label_y = min(shown.shape[0] - baseline - 2, y1 + text_h + baseline + 6)
                    bg_top = max(0, label_y - text_h - baseline)
                    cv2.rectangle(shown, (x1, bg_top), (min(shown.shape[1] - 1, x1 + text_w + 6), label_y + 2), color, -1)
                    cv2.putText(shown, label, (x1 + 3, label_y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

                counts = Counter(d.group for d in detections)
                header = (
                    f"Frame: {frame_data.frame_number}  Time: {frame_data.timestamp_seconds:.2f}s  "
                    f"Detections: {len(detections)}  "
                    + "  ".join(f"{g}: {counts[g]}" for g in GROUPS)
                )
                cv2.rectangle(shown, (0, 0), (shown.shape[1], 30), (0, 0, 0), -1)
                cv2.putText(shown, header, (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
                cv2.imshow("Video Detection", fit_display(shown))
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            if args.max_frames is not None and processed >= args.max_frames:
                break
    except RuntimeError as exc:
        print(f"Error: {exc}")
        return 1
    except Exception as exc:
        print(f"Error while processing video: {exc}")
        return 1
    finally:
        reader.release()
        if not args.no_display:
            cv2.destroyAllWindows()

    elapsed = time.perf_counter() - started
    fps = processed / elapsed if elapsed > 0 else 0.0
    print("Summary:")
    print(f"Frames processed: {processed}")
    print(f"Total detections - person: {totals['person']}, vehicle: {totals['vehicle']}, animal: {totals['animal']}")
    print(f"Elapsed seconds: {elapsed:.2f}")
    print(f"Average processing FPS: {fps:.2f}")
    if args.track:
        unique = track_stats.unique_counts()
        print(
            "Unique track IDs - "
            + ", ".join(f"{group}: {unique.get(group, 0)}" for group in GROUPS)
        )
        print("Top 5 tracks:")
        print("group | id | first seen s | last seen s | duration s | frames seen")
        top_tracks = track_stats.top_tracks(5)
        if not top_tracks:
            print("No tracked IDs")
        else:
            for track in top_tracks:
                print(
                    f"{track['group']} | {track['id']} | {track['first_seen']:.2f} | "
                    f"{track['last_seen']:.2f} | {track['duration']:.2f} | {track['frames_seen']}"
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
