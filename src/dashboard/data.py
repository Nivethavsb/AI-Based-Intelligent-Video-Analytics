"""Pure helpers for dashboard paths, summary counts, and CSV downloads."""

import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import tempfile

from src.storage.database import AlertStore


def repo_root() -> Path:
    """Find the repository root from this file's location."""
    return Path(__file__).resolve().parents[2]


def default_db_path() -> Path:
    """Use ALERTS_DB_PATH when set, otherwise the repository SQLite database."""
    if "ALERTS_DB_PATH" in os.environ:
        return Path(os.environ["ALERTS_DB_PATH"])
    return repo_root() / "data" / "alerts.db"


def resolve_snapshot(snapshot_path: str | Path | None, root: Path | None = None) -> Path | None:
    """Return an existing snapshot only when it resolves inside data/snapshots."""
    if snapshot_path is None:
        return None
    path_text = str(snapshot_path).strip()
    if not path_text:
        return None
    normalized = path_text.replace("\\", "/")
    if ".." in PurePosixPath(normalized).parts or ".." in PureWindowsPath(normalized).parts:
        return None

    base = (root or repo_root()).resolve()
    snapshot_root = (base / "data" / "snapshots").resolve()
    is_absolute = Path(normalized).is_absolute() or PureWindowsPath(normalized).is_absolute()
    candidate = Path(normalized).resolve() if is_absolute else (base / normalized).resolve()
    try:
        candidate.relative_to(snapshot_root)
    except ValueError:
        return None
    return candidate if candidate.is_file() else None


def _counts(summary: dict, key: str) -> dict[str, int]:
    values = summary.get(key, {}) or {}
    return {str(name): int(count) for name, count in values.items()}


def level_counts(summary: dict) -> dict[str, int]:
    """Counts per alert level, retaining both contract levels when empty."""
    counts = _counts(summary, "by_level")
    return {"MEDIUM": counts.get("MEDIUM", 0), "HIGH": counts.get("HIGH", 0)}


def group_counts(summary: dict) -> dict[str, int]:
    return _counts(summary, "by_group")


def rule_counts(summary: dict) -> dict[str, int]:
    return _counts(summary, "by_rule")


def camera_counts(summary: dict) -> dict[str, int]:
    return _counts(summary, "by_camera")


def camera_rows(store: AlertStore) -> list[dict]:
    """Build saved-alert counts and latest timestamps for each recorded camera."""
    rows = []
    cameras = camera_counts(store.summary())
    for camera_name, total in sorted(cameras.items()):
        newest = store.list_alerts(camera_name=camera_name, limit=1, newest_first=True)
        rows.append(
            {
                "camera_name": camera_name,
                "total_alerts": total,
                "high_alerts": store.count(camera_name=camera_name, level="HIGH"),
                "medium_alerts": store.count(camera_name=camera_name, level="MEDIUM"),
                "last_alert_at": newest[0]["created_at"] if newest else "",
            }
        )
    return rows


def source_choices(store: AlertStore) -> list[str]:
    """Return all distinct source names using AlertStore's paginated reads."""
    total = store.count()
    sources: set[str] = set()
    for offset in range(0, total, 1000):
        alerts = store.list_alerts(limit=min(1000, total - offset), offset=offset)
        sources.update(str(alert["source"]) for alert in alerts)
    return sorted(sources)


def filters_from_choices(level, group, camera, source) -> dict:
    """Convert UI All/empty options to AlertStore's None filter values."""
    return {
        "level": None if level in (None, "", "All") else level,
        "group": None if group in (None, "", "All") else group,
        "camera_name": None if camera in (None, "", "All") else camera,
        "source": None if source in (None, "", "All") else source,
    }


def alerts_csv_bytes(store: AlertStore, **filters) -> bytes:
    """Export filtered alerts through AlertStore and return UTF-8 CSV bytes."""
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as temporary_file:
            temporary_path = Path(temporary_file.name)
        store.export_csv(temporary_path, **filters)
        return temporary_path.read_bytes()
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
