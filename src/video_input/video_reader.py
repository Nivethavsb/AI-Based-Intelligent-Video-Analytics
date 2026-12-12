"""Read frames from a video file or an RTSP stream."""

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Union

import cv2
import numpy as np


VideoSource = Union[str, Path]


@dataclass
class FrameData:
    """A video frame and the basic information needed by later modules."""

    frame_number: int
    timestamp_seconds: float
    image: np.ndarray


class VideoReader:
    """Read frames from a local video file or an RTSP URL."""

    def __init__(self, source: VideoSource, camera_name: str = "Camera_01") -> None:
        self.source = str(source)
        self.camera_name = camera_name
        self._capture: cv2.VideoCapture | None = None
        self._fps = 0.0

    @property
    def fps(self) -> float:
        """Return the source FPS, or 0 when the source does not provide it."""

        return self._fps

    def open(self) -> None:
        """Open the video source and raise a clear error when it cannot be opened."""

        if self._capture is not None:
            return

        capture = cv2.VideoCapture(self.source)
        if not capture.isOpened():
            capture.release()
            raise RuntimeError(f"Could not open video source: {self.source}")

        self._capture = capture
        self._fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)

    def frames(self) -> Iterator[FrameData]:
        """Yield frames until the file ends or the stream stops."""

        self.open()
        assert self._capture is not None

        frame_number = 0
        while True:
            success, image = self._capture.read()
            if not success:
                break

            if self._fps > 0:
                timestamp_seconds = frame_number / self._fps
            else:
                timestamp_seconds = 0.0

            yield FrameData(
                frame_number=frame_number,
                timestamp_seconds=timestamp_seconds,
                image=image,
            )
            frame_number += 1

    def release(self) -> None:
        """Close the video source and free OpenCV resources."""

        if self._capture is not None:
            self._capture.release()
            self._capture = None
            self._fps = 0.0

    def __enter__(self) -> "VideoReader":
        self.open()
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.release()
