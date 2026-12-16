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


def _parse_zone(raw_zone: Any, index: int) -> Zone:
    if not isinstance(raw_zone, dict):
        raise ValueError(f"Zone {index} must be a JSON object.")

    name = raw_zone.get("name")
    points = raw_zone.get("points")
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"Zone {index} must have a non-empty string 'name'.")
    if not isinstance(points, list) or len(points) < 3:
        raise ValueError(f"Zone '{name}' must have at least 3 points.")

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
