"""Create alert records and optional annotated snapshots for one video run."""

from dataclasses import dataclass
from datetime import datetime
import os
from pathlib import Path
from typing import Callable, Iterable

import cv2

from .alert import Alert

REPO_ROOT = Path(__file__).resolve().parents[2]
LEVEL_ORDER = {"LOW": 0, "MEDIUM": 1, "HIGH": 2}
LEVEL_COLORS = {"MEDIUM": (0, 165, 255), "HIGH": (0, 0, 255)}


@dataclass
class AlertConfig:
    camera_name: str = "Camera_01"  # Name written into each alert record.
    source: str = ""  # Video file or stream name written into each alert.
    min_level: str = "MEDIUM"  # Lowest alert level to save: MEDIUM or HIGH.
    snapshots_enabled: bool = True  # Save an annotated JPG for each new alert.
    snapshot_dir: str = "data/snapshots"  # Root folder for per-run snapshot folders.
    jpeg_quality: int = 90  # JPEG quality from 0 to 100.


class AlertManager:
    """Convert duck-typed rule events into deduplicated alert records."""

    def __init__(self, config: AlertConfig, clock: Callable[[], datetime] | None = None) -> None:
        self.config = config
        self.clock = clock or datetime.now
        if config.min_level not in ("MEDIUM", "HIGH"):
            raise ValueError("min_level must be 'MEDIUM' or 'HIGH'.")
        if not 0 <= config.jpeg_quality <= 100:
            raise ValueError("jpeg_quality must be between 0 and 100.")
        self._previous_run_stamp: str | None = None
        self._run_number = 0
        self.reset()

    def reset(self) -> None:
        """Start a fresh run, clearing alerts and per-track alert levels."""
        now = self.clock()
        run_id = now.strftime("%Y%m%d_%H%M%S")
        if run_id == self._previous_run_stamp:
            self._run_number += 1
            run_id = f"{run_id}_{self._run_number:02d}"
        else:
            self._run_number = 1
        self._previous_run_stamp = now.strftime("%Y%m%d_%H%M%S")
        self.run_id = run_id
        self._highest_alerted: dict[tuple[int | None, str], int] = {}
        self._all_alerts: list[Alert] = []
        self._alert_counter = 0

    @property
    def all_alerts(self) -> list[Alert]:
        return self._all_alerts

    @property
    def snapshot_run_dir(self) -> Path:
        """Return this run's snapshot directory without creating it."""
        base = Path(self.config.snapshot_dir)
        if not base.is_absolute():
            base = REPO_ROOT / base
        return base / self.run_id

    def _relative_snapshot_path(self, path: Path) -> str:
        try:
            return Path(os.path.relpath(path, REPO_ROOT)).as_posix()
        except ValueError as exc:
            raise ValueError(
                "Snapshot directory must be on the same drive as the repository "
                "to store snapshot_path as a repository-relative path."
            ) from exc

    def _save_snapshot(self, frame, event, number: int) -> str:
        track_part = "none" if event.track_id is None else str(int(event.track_id))
        filename = f"alert_{number:04d}_track{track_part}_{event.level}.jpg"
        output_path = self.snapshot_run_dir / filename
        try:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            image = frame.copy()
            height, width = image.shape[:2]
            x1, y1, x2, y2 = (int(value) for value in event.box)
            x1 = max(0, min(width - 1, x1))
            x2 = max(0, min(width - 1, x2))
            y1 = max(0, min(height - 1, y1))
            y2 = max(0, min(height - 1, y2))
            color = LEVEL_COLORS[event.level]
            cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
            track_text = "none" if event.track_id is None else str(int(event.track_id))
            label = f"{event.level} {int(event.score)} | {event.group} ID {track_text} | {float(event.time_s):.2f}s"
            (text_width, text_height), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2
            )
            label_x = min(max(0, x1), max(0, width - text_width - 8))
            label_y = y1 - 6
            if label_y - text_height - baseline < 0:
                label_y = min(height - baseline - 2, y1 + text_height + baseline + 6)
            label_y = max(text_height + baseline, min(height - 2, label_y))
            bg_top = max(0, label_y - text_height - baseline)
            bg_bottom = min(height - 1, label_y + 2)
            bg_right = min(width - 1, label_x + text_width + 8)
            cv2.rectangle(image, (label_x, bg_top), (bg_right, bg_bottom), color, -1)
            cv2.putText(
                image, label, (label_x + 4, label_y), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (255, 255, 255), 2,
            )
            saved = cv2.imwrite(
                str(output_path), image, [cv2.IMWRITE_JPEG_QUALITY, self.config.jpeg_quality]
            )
            if not saved:
                raise OSError("OpenCV could not write the JPEG image.")
        except Exception as exc:
            raise RuntimeError(f"Could not save alert snapshot '{output_path}': {exc}") from exc
        return self._relative_snapshot_path(output_path)

    def process(self, events: Iterable[object], frame, time_s: float) -> list[Alert]:
        """Create new alerts from qualifying events, highest scores first."""
        ordered_events = sorted(events, key=lambda event: event.score, reverse=True)
        created: list[Alert] = []
        for event in ordered_events:
            level = str(event.level).upper()
            if level not in LEVEL_ORDER:
                raise ValueError(f"Unknown event level '{event.level}'. Expected LOW, MEDIUM, or HIGH.")
            level_value = LEVEL_ORDER[level]
            if level_value < LEVEL_ORDER[self.config.min_level]:
                continue
            track_key = (event.track_id, str(event.group))
            if level_value <= self._highest_alerted.get(track_key, LEVEL_ORDER["LOW"]):
                continue

            self._alert_counter += 1
            snapshot_path = ""
            if self.config.snapshots_enabled:
                snapshot_path = self._save_snapshot(frame, event, self._alert_counter)
            created_at = self.clock().strftime("%Y-%m-%dT%H:%M:%S")
            alert = Alert(
                camera_name=self.config.camera_name,
                source=self.config.source,
                video_time_s=float(time_s),
                created_at=created_at,
                track_id=None if event.track_id is None else int(event.track_id),
                group=str(event.group),
                score=int(event.score),
                level=level,
                rules=list(event.rules),
                reasons=list(event.reasons),
                box=[int(value) for value in event.box],
                snapshot_path=snapshot_path,
            )
            self._highest_alerted[track_key] = level_value
            self._all_alerts.append(alert)
            created.append(alert)
        return created
