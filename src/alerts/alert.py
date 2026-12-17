"""Serializable alert record matching docs/alert_format.md."""

from dataclasses import dataclass
from typing import Any


@dataclass
class Alert:
    camera_name: str
    source: str
    video_time_s: float
    created_at: str
    track_id: int | None
    group: str
    score: int
    level: str
    rules: list[str]
    reasons: list[str]
    box: list[int]
    snapshot_path: str

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible dictionary with exactly the contract fields."""
        return {
            "camera_name": self.camera_name,
            "source": self.source,
            "video_time_s": self.video_time_s,
            "created_at": self.created_at,
            "track_id": self.track_id,
            "group": self.group,
            "score": self.score,
            "level": self.level,
            "rules": list(self.rules),
            "reasons": list(self.reasons),
            "box": [int(value) for value in self.box],
            "snapshot_path": self.snapshot_path.replace("\\", "/"),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Alert":
        """Build an Alert and identify missing contract fields clearly."""
        fields = (
            "camera_name", "source", "video_time_s", "created_at", "track_id",
            "group", "score", "level", "rules", "reasons", "box", "snapshot_path",
        )
        missing = [field for field in fields if field not in data]
        if missing:
            raise ValueError(f"Alert data is missing required field(s): {', '.join(missing)}")
        try:
            box = [int(value) for value in data["box"]]
            if len(box) != 4:
                raise ValueError("box must contain exactly 4 integers")
            return cls(
                camera_name=str(data["camera_name"]),
                source=str(data["source"]),
                video_time_s=float(data["video_time_s"]),
                created_at=str(data["created_at"]),
                track_id=None if data["track_id"] is None else int(data["track_id"]),
                group=str(data["group"]),
                score=int(data["score"]),
                level=str(data["level"]),
                rules=[str(value) for value in data["rules"]],
                reasons=[str(value) for value in data["reasons"]],
                box=box,
                snapshot_path=str(data["snapshot_path"]).replace("\\", "/"),
            )
        except (TypeError, ValueError, KeyError) as exc:
            raise ValueError(f"Invalid alert data: {exc}") from exc
