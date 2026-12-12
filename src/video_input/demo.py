"""Simple demo for reading and displaying video frames."""

import argparse
from pathlib import Path

import cv2

from video_reader import VideoReader


def resize_to_window(frame, max_width: int = 1280, max_height: int = 720):
    """Resize a frame to fit inside the window without changing its aspect ratio."""

    height, width = frame.shape[:2]
    scale = min(max_width / width, max_height / height, 1.0)

    if scale == 1.0:
        return frame

    new_size = (int(width * scale), int(height * scale))
    return cv2.resize(frame, new_size, interpolation=cv2.INTER_AREA)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Display frames from a video file or RTSP stream."
    )
    parser.add_argument(
        "--source",
        required=True,
        help="Path to a video file or an RTSP URL.",
    )
    return parser.parse_args()


def print_video_metadata(source: str) -> None:
    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(f"Could not open video source: {source}")

    fps = capture.get(cv2.CAP_PROP_FPS)
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    capture.release()

    print(f"FPS: {fps:.2f}")
    print(f"Width: {width}")
    print(f"Height: {height}")
    print(f"Total frames: {total_frames}")


def main() -> None:
    args = parse_args()
    source = str(Path(args.source)) if not args.source.startswith("rtsp://") else args.source

    print_video_metadata(source)

    reader = VideoReader(source)
    try:
        for frame_data in reader.frames():
            display_frame = resize_to_window(frame_data.image)
            display_frame = display_frame.copy()
            text = (
                f"Frame: {frame_data.frame_number} | "
                f"Time: {frame_data.timestamp_seconds:.2f}s"
            )
            cv2.putText(
                display_frame,
                text,
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )

            cv2.imshow("Video Input Demo", display_frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        reader.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
