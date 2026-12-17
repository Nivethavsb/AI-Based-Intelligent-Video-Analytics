"""SQLite storage for the 12-field alert contract."""

import csv
from contextlib import contextmanager
import json
from pathlib import Path
import sqlite3
from typing import Any, Iterable


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB_PATH = "data/alerts.db"
FIELDS = (
    "camera_name", "source", "video_time_s", "created_at", "track_id", "group",
    "score", "level", "rules", "reasons", "box", "snapshot_path",
)
JSON_FIELDS = {"rules", "reasons", "box"}


def validate_alert(alert: dict[str, Any]) -> dict[str, Any]:
    """Validate and return a normalized copy of one alert contract dictionary."""

    if not isinstance(alert, dict):
        raise ValueError("Alert must be a dictionary.")
    missing = [field for field in FIELDS if field not in alert]
    if missing:
        raise ValueError(f"Alert is missing required field(s): {', '.join(missing)}")
    extra = sorted(set(alert) - set(FIELDS))
    if extra:
        raise ValueError(f"Alert has unknown field(s): {', '.join(extra)}")

    normalized = dict(alert)
    if alert["level"] not in ("MEDIUM", "HIGH"):
        raise ValueError("Alert level must be 'MEDIUM' or 'HIGH'; LOW is not an alert.")
    if isinstance(alert["score"], bool) or not isinstance(alert["score"], int) or not 0 <= alert["score"] <= 100:
        raise ValueError("Alert score must be an integer from 0 to 100.")
    if not isinstance(alert["box"], list) or len(alert["box"]) != 4 or any(
        isinstance(value, bool) or not isinstance(value, int) for value in alert["box"]
    ):
        raise ValueError("Alert box must be a list of exactly 4 integers.")
    for field in ("rules", "reasons"):
        if not isinstance(alert[field], list) or any(not isinstance(value, str) for value in alert[field]):
            raise ValueError(f"Alert {field} must be a list of strings.")
    if not isinstance(alert["snapshot_path"], str):
        raise ValueError("Alert snapshot_path must be a string.")
    if alert["track_id"] is not None and (
        isinstance(alert["track_id"], bool) or not isinstance(alert["track_id"], int)
    ):
        raise ValueError("Alert track_id must be an integer or null.")
    if not isinstance(alert["camera_name"], str) or not isinstance(alert["source"], str):
        raise ValueError("Alert camera_name and source must be strings.")
    if not isinstance(alert["created_at"], str) or not isinstance(alert["group"], str):
        raise ValueError("Alert created_at and group must be strings.")
    try:
        normalized["video_time_s"] = float(alert["video_time_s"])
    except (TypeError, ValueError) as exc:
        raise ValueError("Alert video_time_s must be a number.") from exc
    return normalized


class AlertStore:
    """Short-connection SQLite store for alert dictionaries."""

    def __init__(self, db_path: str | Path = DEFAULT_DB_PATH) -> None:
        path = Path(db_path)
        self.db_path = path if path.is_absolute() else REPO_ROOT / path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.db_path)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA busy_timeout = 5000")
        connection.execute("PRAGMA journal_mode = WAL")
        return connection

    @contextmanager
    def _session(self):
        connection = self._connect()
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def _initialize(self) -> None:
        with self._session() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS alerts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    camera_name TEXT NOT NULL,
                    source TEXT NOT NULL,
                    video_time_s REAL NOT NULL,
                    created_at TEXT NOT NULL,
                    track_id INTEGER NULL,
                    group_name TEXT NOT NULL,
                    score INTEGER NOT NULL,
                    level TEXT NOT NULL CHECK (level IN ('MEDIUM', 'HIGH')),
                    rules TEXT NOT NULL,
                    reasons TEXT NOT NULL,
                    box TEXT NOT NULL,
                    snapshot_path TEXT NOT NULL
                );
                CREATE UNIQUE INDEX IF NOT EXISTS ux_alert_identity
                    ON alerts(created_at, camera_name, source, COALESCE(track_id, -1), level, video_time_s);
                CREATE INDEX IF NOT EXISTS ix_alert_level ON alerts(level);
                CREATE INDEX IF NOT EXISTS ix_alert_created_at ON alerts(created_at);
                CREATE INDEX IF NOT EXISTS ix_alert_camera_name ON alerts(camera_name);
                """
            )

    def __enter__(self) -> "AlertStore":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        return None

    @staticmethod
    def _parameters(alert: dict[str, Any]) -> tuple[Any, ...]:
        return (
            alert["camera_name"], alert["source"], alert["video_time_s"], alert["created_at"],
            alert["track_id"], alert["group"], alert["score"], alert["level"],
            json.dumps(alert["rules"], ensure_ascii=False),
            json.dumps(alert["reasons"], ensure_ascii=False),
            json.dumps(alert["box"]), alert["snapshot_path"],
        )

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
        result = dict(row)
        result["group"] = result.pop("group_name")
        for field in JSON_FIELDS:
            result[field] = json.loads(result[field])
        return result

    def add(self, alert: Any) -> int | None:
        data = validate_alert(alert.to_dict() if hasattr(alert, "to_dict") else alert)
        with self._session() as connection:
            cursor = connection.execute(
                """
                INSERT OR IGNORE INTO alerts
                (camera_name, source, video_time_s, created_at, track_id, group_name,
                 score, level, rules, reasons, box, snapshot_path)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                self._parameters(data),
            )
            return int(cursor.lastrowid) if cursor.rowcount == 1 else None

    def add_many(self, alerts: Iterable[Any]) -> tuple[int, int]:
        prepared = [validate_alert(alert.to_dict() if hasattr(alert, "to_dict") else alert) for alert in alerts]
        inserted = 0
        with self._session() as connection:
            for data in prepared:
                cursor = connection.execute(
                    """
                    INSERT OR IGNORE INTO alerts
                    (camera_name, source, video_time_s, created_at, track_id, group_name,
                     score, level, rules, reasons, box, snapshot_path)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    self._parameters(data),
                )
                inserted += int(cursor.rowcount == 1)
        return inserted, len(prepared) - inserted

    def get(self, alert_id: int) -> dict[str, Any] | None:
        with self._session() as connection:
            row = connection.execute("SELECT * FROM alerts WHERE id = ?", (alert_id,)).fetchone()
        return None if row is None else self._row_to_dict(row)

    @staticmethod
    def _where_filters(level=None, group=None, camera_name=None, source=None, since=None, until=None):
        clauses = []
        parameters: list[Any] = []
        for column, value in (("level", level), ("group_name", group), ("camera_name", camera_name), ("source", source)):
            if value is not None:
                clauses.append(f"{column} = ?")
                parameters.append(value)
        if since is not None:
            clauses.append("created_at >= ?")
            parameters.append(since)
        if until is not None:
            clauses.append("created_at <= ?")
            parameters.append(until)
        return (" WHERE " + " AND ".join(clauses)) if clauses else "", parameters

    def list_alerts(self, level=None, group=None, camera_name=None, source=None, since=None, until=None, limit=100, offset=0, newest_first=True):
        if limit < 0 or offset < 0:
            raise ValueError("limit and offset must not be negative.")
        where, parameters = self._where_filters(level, group, camera_name, source, since, until)
        order = "DESC" if newest_first else "ASC"
        with self._session() as connection:
            rows = connection.execute(
                f"SELECT * FROM alerts{where} ORDER BY created_at {order}, id {order} LIMIT ? OFFSET ?",
                (*parameters, limit, offset),
            ).fetchall()
        return [self._row_to_dict(row) for row in rows]

    def count(self, level=None, group=None, camera_name=None, source=None, since=None, until=None) -> int:
        where, parameters = self._where_filters(level, group, camera_name, source, since, until)
        with self._session() as connection:
            return int(connection.execute(f"SELECT COUNT(*) FROM alerts{where}", parameters).fetchone()[0])

    def summary(self) -> dict[str, Any]:
        with self._session() as connection:
            total = int(connection.execute("SELECT COUNT(*) FROM alerts").fetchone()[0])
            times = connection.execute("SELECT MIN(created_at), MAX(created_at), MAX(score) FROM alerts").fetchone()
            by_level = {row[0]: row[1] for row in connection.execute("SELECT level, COUNT(*) FROM alerts GROUP BY level")}
            by_group = {row[0]: row[1] for row in connection.execute("SELECT group_name, COUNT(*) FROM alerts GROUP BY group_name")}
            by_camera = {row[0]: row[1] for row in connection.execute("SELECT camera_name, COUNT(*) FROM alerts GROUP BY camera_name")}
            rule_counts: dict[str, int] = {}
            for row in connection.execute("SELECT rules FROM alerts"):
                for rule in json.loads(row[0]):
                    rule_counts[rule] = rule_counts.get(rule, 0) + 1
        return {
            "total": total,
            "by_level": by_level,
            "by_group": by_group,
            "by_camera": by_camera,
            "by_rule": rule_counts,
            "first_created_at": times[0],
            "last_created_at": times[1],
            "max_score": times[2] if times[2] is not None else 0,
        }

    def clear(self) -> int:
        with self._session() as connection:
            cursor = connection.execute("DELETE FROM alerts")
            return cursor.rowcount

    def import_jsonl(self, path: str | Path) -> tuple[int, int]:
        file_path = Path(path)
        if not file_path.is_file():
            raise FileNotFoundError(f"JSONL file not found: {file_path}")
        alerts = []
        try:
            with file_path.open("r", encoding="utf-8-sig") as file:
                for line_number, line in enumerate(file, start=1):
                    if not line.strip():
                        continue
                    try:
                        alerts.append(json.loads(line))
                    except json.JSONDecodeError as exc:
                        raise ValueError(f"Invalid JSON on line {line_number}: {exc.msg}") from exc
                    try:
                        validate_alert(alerts[-1])
                    except ValueError as exc:
                        raise ValueError(f"Invalid alert on line {line_number}: {exc}") from exc
        except OSError as exc:
            raise OSError(f"Could not read JSONL file '{file_path}': {exc}") from exc
        return self.add_many(alerts)

    def export_csv(self, path: str | Path, **filters) -> int:
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        rows = self.list_alerts(**filters)
        with output_path.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=("id", *FIELDS))
            writer.writeheader()
            for row in rows:
                writer.writerow({field: json.dumps(row[field], ensure_ascii=False) if field in JSON_FIELDS else row[field] for field in writer.fieldnames})
        return len(rows)
