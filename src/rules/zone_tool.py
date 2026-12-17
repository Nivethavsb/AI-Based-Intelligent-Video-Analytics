"""Interactively draw and save a normalized polygon zone on a video frame."""

import argparse
import json
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.rules.config import load_zones, validate_polygon


MAX_WIDTH = 1280
MAX_HEIGHT = 720
WINDOW_NAME = "Zone Tool"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Draw a polygon zone on a video frame.")
    parser.add_argument("--source", required=True, help="Path to a video file")
    parser.add_argument("--time", type=float, default=5.0, help="Video time in seconds")
    parser.add_argument("--name", default="Restricted Zone", help="Zone name")
    parser.add_argument("--out", default=None, help="Output JSON path")
    parser.add_argument("--append", action="store_true", help="Append to an existing zones file")
    return parser.parse_args()


def fit_frame(frame):
    height, width = frame.shape[:2]
    scale = min(MAX_WIDTH / width, MAX_HEIGHT / height, 1.0)
    if scale == 1.0:
        return frame.copy(), 1.0
    size = (int(width * scale), int(height * scale))
    return cv2.resize(frame, size, interpolation=cv2.INTER_AREA), scale


def default_output(source: str) -> Path:
    video_name = Path(source).stem
    return Path(__file__).resolve().parent / "zones" / f"{video_name}.json"


def read_frame_at(source: str, time_s: float):
    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(f"Could not open video source: {source}")

    fps = capture.get(cv2.CAP_PROP_FPS)
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total_frames / fps if fps > 0 and total_frames > 0 else None
    if time_s < 0 or duration is not None and time_s > duration:
        capture.release()
        duration_text = f" (video duration is approximately {duration:.2f} seconds)" if duration else ""
        raise ValueError(f"Requested time {time_s:.2f}s is beyond the video length{duration_text}.")

    capture.set(cv2.CAP_PROP_POS_MSEC, time_s * 1000)
    success, frame = capture.read()
    capture.release()
    if not success:
        raise ValueError(f"Could not read a frame at {time_s:.2f} seconds.")
    return frame


def draw_overlay(frame, points, title, problems=None):
    shown = frame.copy()
    if len(points) >= 3:
        overlay = shown.copy()
        polygon = __import__("numpy").array(points, dtype="int32")
        cv2.fillPoly(overlay, [polygon], (0, 200, 0))
        shown = cv2.addWeighted(overlay, 0.25, shown, 0.75, 0)
        cv2.polylines(shown, [polygon], True, (0, 255, 0), 2)
    elif len(points) >= 2:
        cv2.polylines(shown, [__import__("numpy").array(points, dtype="int32")], False, (0, 255, 0), 2)

    for index, point in enumerate(points, start=1):
        cv2.circle(shown, point, 5, (0, 0, 255), -1)
        cv2.putText(shown, str(index), (point[0] + 8, point[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    cv2.rectangle(shown, (0, 0), (shown.shape[1], 58), (0, 0, 0), -1)
    cv2.putText(shown, title, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1)
    cv2.putText(shown, "Left click: point | u: undo | c: clear | s: save | q: quit", (10, 47), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1)
    if problems:
        cv2.rectangle(shown, (0, 60), (shown.shape[1], 60 + min(4, len(problems)) * 22 + 8), (0, 0, 0), -1)
        for index, problem in enumerate(problems[:4]):
            cv2.putText(shown, f"Invalid: {problem}", (10, 82 + index * 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
    return shown


def main() -> int:
    args = parse_args()
    output = Path(args.out) if args.out else default_output(args.source)
    if output.exists() and not args.append:
        print(f"Output already exists: {output}. Use --append or choose another --out.")
        return 1
    try:
        frame = read_frame_at(args.source, args.time)
    except (RuntimeError, ValueError) as exc:
        print(f"Error: {exc}")
        return 1

    display_frame, scale = fit_frame(frame)
    points = []
    problems = []

    def on_mouse(event, x, y, _flags, _userdata):
        if event == cv2.EVENT_LBUTTONDOWN:
            if points:
                previous_x, previous_y = points[-1]
                normalized_distance = (
                    ((x - previous_x) / display_frame.shape[1]) ** 2
                    + ((y - previous_y) / display_frame.shape[0]) ** 2
                ) ** 0.5
                if normalized_distance <= 0.001:
                    return
            points.append((x, y))

    cv2.namedWindow(WINDOW_NAME)
    cv2.setMouseCallback(WINDOW_NAME, on_mouse)
    while True:
        cv2.imshow(WINDOW_NAME, draw_overlay(display_frame, points, f"{args.name} | frame time {args.time:.2f}s", problems))
        key = cv2.waitKey(30) & 0xFF
        if key == ord("u") and points:
            points.pop()
            problems = []
        elif key == ord("c"):
            points.clear()
            problems = []
        elif key == ord("s"):
            normalized = [
                (round(x / display_frame.shape[1], 4), round(y / display_frame.shape[0], 4))
                for x, y in points
            ]
            problems = validate_polygon(normalized)
            if problems:
                print("Zone is invalid:")
                for problem in problems:
                    print(f"- {problem}")
                continue
            zones = []
            if args.append and output.exists():
                try:
                    zones = [{"name": zone.name, "points": [list(point) for point in zone.points]} for zone in load_zones(output)]
                except (OSError, ValueError) as exc:
                    print(f"Error: Could not append to zones file: {exc}")
                    continue
            zones.append({"name": args.name, "points": [list(point) for point in normalized]})
            output.parent.mkdir(parents=True, exist_ok=True)
            payload = {"zones": zones}
            output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            print(f"Saved zones to: {output}")
            print(json.dumps(payload, indent=2))
            cv2.destroyAllWindows()
            return 0
        elif key == ord("q"):
            break

    cv2.destroyAllWindows()
    print("Quit without saving.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
