"""Configuration objects and JSON loading for the rules engine."""

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any


@dataclass
class Zone:
    """A named polygon whose points are normalized to the frame size."""

    name: str
    points: list[tuple[float, float]]


_POINT_TOLERANCE = 0.001
_AREA_TOLERANCE = 1e-6


def _orientation(a: tuple[float, float], b: tuple[float, float], c: tuple[float, float]) -> float:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _on_segment(a: tuple[float, float], b: tuple[float, float], point: tuple[float, float]) -> bool:
    return (
        min(a[0], b[0]) - _POINT_TOLERANCE <= point[0] <= max(a[0], b[0]) + _POINT_TOLERANCE
        and min(a[1], b[1]) - _POINT_TOLERANCE <= point[1] <= max(a[1], b[1]) + _POINT_TOLERANCE
    )


def _segments_intersect(
    first_a: tuple[float, float],
    first_b: tuple[float, float],
    second_a: tuple[float, float],
    second_b: tuple[float, float],
) -> bool:
    first_orientation = _orientation(first_a, first_b, second_a)
    second_orientation = _orientation(first_a, first_b, second_b)
    third_orientation = _orientation(second_a, second_b, first_a)
    fourth_orientation = _orientation(second_a, second_b, first_b)

    if (
        ((first_orientation > _POINT_TOLERANCE and second_orientation < -_POINT_TOLERANCE)
         or (first_orientation < -_POINT_TOLERANCE and second_orientation > _POINT_TOLERANCE))
        and ((third_orientation > _POINT_TOLERANCE and fourth_orientation < -_POINT_TOLERANCE)
             or (third_orientation < -_POINT_TOLERANCE and fourth_orientation > _POINT_TOLERANCE))
    ):
        return True
    return (
        abs(first_orientation) <= _POINT_TOLERANCE and _on_segment(first_a, first_b, second_a)
    ) or (
        abs(second_orientation) <= _POINT_TOLERANCE and _on_segment(first_a, first_b, second_b)
    ) or (
        abs(third_orientation) <= _POINT_TOLERANCE and _on_segment(second_a, second_b, first_a)
    ) or (
        abs(fourth_orientation) <= _POINT_TOLERANCE and _on_segment(second_a, second_b, first_b)
    )


def validate_polygon(points: list[tuple[float, float]]) -> list[str]:
    """Return all detected problems in a normalized polygon."""

    problems: list[str] = []
    if len(points) < 3:
        problems.append("fewer than 3 points")
        return problems

    for index, point in enumerate(points):
        if not 0.0 <= point[0] <= 1.0 or not 0.0 <= point[1] <= 1.0:
            problems.append(f"point {index + 1} is outside the range 0 to 1")

    for first_index in range(len(points)):
        for second_index in range(first_index + 1, len(points)):
            distance = ((points[first_index][0] - points[second_index][0]) ** 2
                        + (points[first_index][1] - points[second_index][1]) ** 2) ** 0.5
            if distance <= _POINT_TOLERANCE:
                if second_index == first_index + 1:
                    problems.append(f"consecutive points {first_index + 1} and {second_index + 1} are identical")
                else:
                    problems.append(f"repeated points {first_index + 1} and {second_index + 1}")

    area_twice = sum(
        points[index][0] * points[(index + 1) % len(points)][1]
        - points[(index + 1) % len(points)][0] * points[index][1]
        for index in range(len(points))
    )
    if abs(area_twice) / 2 <= _AREA_TOLERANCE:
        problems.append("polygon area is almost zero (points may be collinear)")

    edge_count = len(points)
    for first_edge in range(edge_count):
        first_a = points[first_edge]
        first_b = points[(first_edge + 1) % edge_count]
        for second_edge in range(first_edge + 1, edge_count):
            if second_edge in (first_edge, (first_edge + 1) % edge_count):
                continue
            if first_edge == 0 and second_edge == edge_count - 1:
                continue
            second_a = points[second_edge]
            second_b = points[(second_edge + 1) % edge_count]
            if _segments_intersect(first_a, first_b, second_a, second_b):
                problems.append(
                    f"self-intersection between edges {first_edge + 1} and {second_edge + 1}"
                )

    return problems


def _parse_zone(raw_zone: Any, index: int) -> Zone:
    if not isinstance(raw_zone, dict):
        raise ValueError(f"Zone {index} must be a JSON object.")

    name = raw_zone.get("name")
    points = raw_zone.get("points")
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"Zone {index} must have a non-empty string 'name'.")
    if not isinstance(points, list):
        raise ValueError(f"Zone '{name}' points must be a list.")

    parsed_points: list[tuple[float, float]] = []
    for point_index, point in enumerate(points):
        if not isinstance(point, (list, tuple)) or len(point) != 2:
            raise ValueError(
                f"Zone '{name}' point {point_index} must contain exactly two values."
            )
        try:
            x, y = float(point[0]), float(point[1])
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Zone '{name}' point {point_index} must contain numbers."
            ) from exc
        if not 0.0 <= x <= 1.0 or not 0.0 <= y <= 1.0:
            raise ValueError(
                f"Zone '{name}' point {point_index} must be normalized between 0 and 1."
            )
        parsed_points.append((x, y))

    problems = validate_polygon(parsed_points)
    if problems:
        raise ValueError(f"Zone '{name}' is invalid: {'; '.join(problems)}.")
    return Zone(name=name, points=parsed_points)


def load_zones(path: str | Path) -> list[Zone]:
    """Load normalized polygon zones from a JSON file."""

    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Zones file not found: {file_path}")

    try:
        raw_data = json.loads(file_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in zones file '{file_path}': {exc.msg}") from exc
    except OSError as exc:
        raise OSError(f"Could not read zones file '{file_path}': {exc}") from exc

    if not isinstance(raw_data, dict) or not isinstance(raw_data.get("zones"), list):
        raise ValueError("Zones file must contain a 'zones' list.")

    return [_parse_zone(raw_zone, index) for index, raw_zone in enumerate(raw_data["zones"])]


@dataclass
class RulesConfig:
    """Settings used by the deterministic rules and risk score engine."""

    zones: list[Zone] = field(default_factory=list)  # Restricted polygons.
    loiter_seconds: float = 20.0  # Time required before loitering is triggered.
    loiter_radius_frac: float = 0.05  # Allowed movement as a fraction of frame width.
    track_timeout_s: float = 2.0  # Forget tracks absent for longer than this.
    night_mode: str = "auto"  # Night mode: auto, on, or off.
    clock_start: str = "22:00"  # Clock time at video second zero in auto mode.
    night_start: str = "18:00"  # Start of the night-time window.
    night_end: str = "06:00"  # End of the night-time window.
    weights: dict[str, int] = field(
        default_factory=lambda: {
            "zone_intrusion": 40,
            "night": 25,
            "loitering": 20,
            "vehicle_in_zone": 10,
        }
    )
    medium_from: int = 40  # Minimum score for MEDIUM.
    high_from: int = 70  # Minimum score for HIGH.
    max_score: int = 100  # Maximum allowed score.
    loiter_groups: tuple[str, ...] = ("person",)  # Groups that can trigger loitering.
    scored_groups: tuple[str, ...] = ("person", "vehicle")  # Groups allowed to score.
