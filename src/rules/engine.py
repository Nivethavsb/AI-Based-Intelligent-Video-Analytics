"""Pure, deterministic rule evaluation and risk scoring."""

from dataclasses import dataclass
import math
from typing import Any

from .config import RulesConfig


@dataclass
class RuleEvent:
    time_s: float
    track_id: int | None
    group: str
    box: tuple[int, int, int, int]
    score: int
    level: str
    rules: list[str]
    reasons: list[str]
    zone_name: str | None
    stay_seconds: float | None


def foot_point(box: tuple[int, int, int, int], frame_size: tuple[int, int]) -> tuple[float, float]:
    """Return the normalized bottom-center point of a box."""

    width, height = frame_size
    if width <= 0 or height <= 0:
        raise ValueError("Frame width and height must be positive.")
    x1, _, x2, y2 = box
    return ((x1 + x2) / 2 / width, y2 / height)


def point_in_polygon(point: tuple[float, float], polygon: list[tuple[float, float]]) -> bool:
    """Check polygon containment using the ray-casting algorithm."""

    if len(polygon) < 3:
        return False

    x, y = point
    inside = False
    previous_x, previous_y = polygon[-1]
    for current_x, current_y in polygon:
        crosses_y = (current_y > y) != (previous_y > y)
        if crosses_y:
            intersection_x = (
                (previous_x - current_x) * (y - current_y) / (previous_y - current_y)
                + current_x
            )
            if x < intersection_x:
                inside = not inside
        previous_x, previous_y = current_x, current_y
    return inside


def _clock_to_seconds(clock: str) -> int:
    try:
        hours_text, minutes_text = clock.split(":")
        hours, minutes = int(hours_text), int(minutes_text)
    except (AttributeError, ValueError) as exc:
        raise ValueError(f"Invalid clock time '{clock}'. Expected HH:MM.") from exc
    if not 0 <= hours <= 23 or not 0 <= minutes <= 59:
        raise ValueError(f"Invalid clock time '{clock}'. Expected HH:MM.")
    return hours * 3600 + minutes * 60


def is_night(time_s: float, config: RulesConfig) -> bool:
    """Return whether the video clock is inside the configured night window."""

    if config.night_mode == "on":
        return True
    if config.night_mode == "off":
        return False
    if config.night_mode != "auto":
        raise ValueError("night_mode must be 'auto', 'on', or 'off'.")

    current = (_clock_to_seconds(config.clock_start) + time_s) % (24 * 3600)
    start = _clock_to_seconds(config.night_start)
    end = _clock_to_seconds(config.night_end)
    if start == end:
        return True
    if start < end:
        return start <= current < end
    return current >= start or current < end


def level_for(score: int, config: RulesConfig) -> str:
    """Convert a score to LOW, MEDIUM, or HIGH using configured boundaries."""

    if score >= config.high_from:
        return "HIGH"
    if score >= config.medium_from:
        return "MEDIUM"
    return "LOW"


class RulesEngine:
    """Evaluate zone, night, and loitering rules without using system time."""

    def __init__(self, config: RulesConfig) -> None:
        self.config = config
        self.reset()

    def reset(self) -> None:
        self._tracks: dict[int, dict[str, Any]] = {}

    def _forget_old_tracks(self, time_s: float) -> None:
        old_ids = [
            track_id
            for track_id, state in self._tracks.items()
            if time_s - state["last_seen"] > self.config.track_timeout_s
        ]
        for track_id in old_ids:
            del self._tracks[track_id]

    def _update_loitering(
        self,
        track_id: int | None,
        point: tuple[float, float],
        time_s: float,
        frame_size: tuple[int, int],
    ) -> tuple[bool, float | None]:
        if track_id is None:
            return False, None

        width, height = frame_size
        state = self._tracks.get(track_id)
        if state is None:
            self._tracks[track_id] = {"anchor": point, "anchor_time": time_s, "last_seen": time_s}
            return False, 0.0

        anchor_x, anchor_y = state["anchor"]
        distance = math.sqrt(
            (point[0] - anchor_x) ** 2
            + ((point[1] - anchor_y) * height / width) ** 2
        )
        if distance > self.config.loiter_radius_frac:
            state["anchor"] = point
            state["anchor_time"] = time_s

        state["last_seen"] = time_s
        stay_seconds = max(0.0, time_s - state["anchor_time"])
        return stay_seconds >= self.config.loiter_seconds, stay_seconds

    def process(
        self,
        detections: list[Any],
        time_s: float,
        frame_size: tuple[int, int],
    ) -> list[RuleEvent]:
        """Evaluate detections for one frame and return triggered events."""

        width, height = frame_size
        if width <= 0 or height <= 0:
            raise ValueError("Frame width and height must be positive.")
        self._forget_old_tracks(time_s)
        night = is_night(time_s, self.config)
        events: list[RuleEvent] = []

        for detection in detections:
            if detection.group not in self.config.scored_groups:
                continue

            point = foot_point(detection.box, frame_size)
            zone_name: str | None = None
            for zone in self.config.zones:
                if point_in_polygon(point, zone.points):
                    zone_name = zone.name
                    break

            loitering = False
            stay_seconds: float | None = None
            if detection.group in self.config.loiter_groups:
                loitering, stay_seconds = self._update_loitering(
                    detection.track_id, point, time_s, frame_size
                )
            elif detection.track_id is not None:
                self._tracks.setdefault(
                    detection.track_id,
                    {"anchor": point, "anchor_time": time_s, "last_seen": time_s},
                )["last_seen"] = time_s

            triggered_rules: list[str] = []
            reasons: list[str] = []
            if zone_name is not None:
                triggered_rules.append("zone_intrusion")
                zone_points = self.config.weights.get("zone_intrusion", 0)
                reasons.append(
                    f"{detection.group.title()} inside restricted zone '{zone_name}' (+{zone_points})"
                )
                if detection.group == "vehicle":
                    triggered_rules.append("vehicle_in_zone")
                    vehicle_points = self.config.weights.get("vehicle_in_zone", 0)
                    reasons.append(
                        f"Vehicle type adds extra risk in a restricted zone (+{vehicle_points})"
                    )
            if night:
                triggered_rules.append("night")
                night_points = self.config.weights.get("night", 0)
                if self.config.night_mode == "on":
                    reasons.append(f"Night mode forced ON (+{night_points})")
                else:
                    clock = _format_clock(
                        (_clock_to_seconds(self.config.clock_start) + time_s) % (24 * 3600)
                    )
                    reasons.append(f"Night time ({clock}) (+{night_points})")
            if loitering:
                triggered_rules.append("loitering")
                loiter_points = self.config.weights.get("loitering", 0)
                reasons.append(f"Stayed in the same place for {stay_seconds:.1f} s (+{loiter_points})")

            score = min(
                self.config.max_score,
                sum(self.config.weights.get(rule, 0) for rule in triggered_rules),
            )
            if score <= 0:
                continue
            events.append(
                RuleEvent(
                    time_s=time_s,
                    track_id=detection.track_id,
                    group=detection.group,
                    box=detection.box,
                    score=score,
                    level=level_for(score, self.config),
                    rules=triggered_rules,
                    reasons=reasons,
                    zone_name=zone_name,
                    stay_seconds=stay_seconds,
                )
            )
        return events


def _format_clock(seconds: float) -> str:
    total_seconds = int(seconds) % (24 * 3600)
    hours, remainder = divmod(total_seconds, 3600)
    minutes = remainder // 60
    return f"{hours:02d}:{minutes:02d}"
