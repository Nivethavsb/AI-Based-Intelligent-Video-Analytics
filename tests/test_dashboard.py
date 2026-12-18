"""Tests for dashboard helpers and Streamlit smoke behavior."""

import csv
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from streamlit.testing.v1 import AppTest

from src.dashboard.data import (
    alerts_csv_bytes,
    camera_counts,
    camera_rows,
    default_db_path,
    filters_from_choices,
    group_counts,
    level_counts,
    repo_root,
    resolve_snapshot,
    rule_counts,
    source_choices,
)
from src.storage.database import AlertStore


def sample_alert(camera="Camera_A", level="MEDIUM", created_at="2026-12-17T10:00:00", track=2):
    return {
        "camera_name": camera,
        "source": "night_bus_stop.mp4",
        "video_time_s": 4.5,
        "created_at": created_at,
        "track_id": track,
        "group": "person",
        "score": 65 if level == "MEDIUM" else 85,
        "level": level,
        "rules": ["zone_intrusion"],
        "reasons": ["Person inside restricted zone 'Test' (+40)"],
        "box": [1, 2, 30, 40],
        "snapshot_path": "",
    }


class DashboardDataTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.temp_path = Path(self.temporary_directory.name)
        self.db_path = self.temp_path / "alerts.db"
        self.store = AlertStore(self.db_path)

    def tearDown(self):
        self.temporary_directory.cleanup()

    def test_repo_root_and_default_database_path(self):
        self.assertEqual(repo_root(), Path(__file__).resolve().parents[1])
        previous = os.environ.get("ALERTS_DB_PATH")
        try:
            os.environ["ALERTS_DB_PATH"] = str(self.db_path)
            self.assertEqual(default_db_path(), self.db_path)
        finally:
            if previous is None:
                os.environ.pop("ALERTS_DB_PATH", None)
            else:
                os.environ["ALERTS_DB_PATH"] = previous

    def test_resolve_snapshot_allows_only_existing_files_under_snapshot_folder(self):
        fake_root = self.temp_path / "fake_repo"
        allowed = fake_root / "data" / "snapshots"
        allowed.mkdir(parents=True)
        image = allowed / "inside.jpg"
        image.write_bytes(b"image")
        (fake_root / "data").mkdir(exist_ok=True)
        outside = fake_root / "data" / "outside.jpg"
        outside.write_bytes(b"outside")

        self.assertEqual(resolve_snapshot("data/snapshots/inside.jpg", root=fake_root), image.resolve())
        self.assertEqual(resolve_snapshot(r"data\snapshots\inside.jpg", root=fake_root), image.resolve())
        self.assertIsNone(resolve_snapshot("data/outside.jpg", root=fake_root))
        self.assertIsNone(resolve_snapshot("data/snapshots/../outside.jpg", root=fake_root))
        self.assertIsNone(resolve_snapshot(str(outside), root=fake_root))
        self.assertIsNone(resolve_snapshot("", root=fake_root))
        self.assertIsNone(resolve_snapshot("data/snapshots/missing.jpg", root=fake_root))

    def test_summary_count_helpers_on_known_and_empty_summaries(self):
        summary = {
            "by_level": {"HIGH": 3},
            "by_group": {"person": 2, "vehicle": 1},
            "by_rule": {"night": 3},
            "by_camera": {"Camera_A": 3},
        }
        self.assertEqual(level_counts(summary), {"MEDIUM": 0, "HIGH": 3})
        self.assertEqual(group_counts(summary), {"person": 2, "vehicle": 1})
        self.assertEqual(rule_counts(summary), {"night": 3})
        self.assertEqual(camera_counts(summary), {"Camera_A": 3})
        empty = {}
        self.assertEqual(level_counts(empty), {"MEDIUM": 0, "HIGH": 0})
        self.assertEqual(group_counts(empty), {})
        self.assertEqual(rule_counts(empty), {})
        self.assertEqual(camera_counts(empty), {})

    def test_camera_rows_with_alerts_and_empty_database(self):
        self.store.add(sample_alert("Camera_A", "MEDIUM", "2026-12-17T10:00:00", track=2))
        self.store.add(sample_alert("Camera_A", "HIGH", "2026-12-17T10:05:00", track=2))
        self.store.add(sample_alert("Camera_B", "MEDIUM", "2026-12-17T10:02:00", track=3))
        rows = camera_rows(self.store)
        self.assertEqual(
            rows,
            [
                {
                    "camera_name": "Camera_A", "total_alerts": 2, "high_alerts": 1,
                    "medium_alerts": 1, "last_alert_at": "2026-12-17T10:05:00",
                },
                {
                    "camera_name": "Camera_B", "total_alerts": 1, "high_alerts": 0,
                    "medium_alerts": 1, "last_alert_at": "2026-12-17T10:02:00",
                },
            ],
        )
        empty_store = AlertStore(self.temp_path / "empty.db")
        self.assertEqual(camera_rows(empty_store), [])

    def test_source_choices(self):
        self.store.add(sample_alert("Camera_A", created_at="2026-12-17T10:00:00"))
        other_source = sample_alert("Camera_A", created_at="2026-12-17T10:01:00")
        other_source["source"] = "aerial.mp4"
        self.store.add(other_source)
        self.assertEqual(source_choices(self.store), ["aerial.mp4", "night_bus_stop.mp4"])

    def test_filters_from_choices(self):
        self.assertEqual(
            filters_from_choices("All", "person", "", None),
            {"level": None, "group": "person", "camera_name": None, "source": None},
        )

    def test_alerts_csv_bytes_has_header_filtered_rows_and_removes_temp_file(self):
        self.store.add(sample_alert("Camera_A", "MEDIUM", "2026-12-17T10:00:00", track=2))
        self.store.add(sample_alert("Camera_A", "HIGH", "2026-12-17T10:05:00", track=2))
        self.store.add(sample_alert("Camera_B", "MEDIUM", "2026-12-17T10:02:00", track=3))
        created_paths = []
        real_named_temporary_file = tempfile.NamedTemporaryFile

        def record_temp_file(*args, **kwargs):
            file_object = real_named_temporary_file(*args, **kwargs)
            created_paths.append(Path(file_object.name))
            return file_object

        with mock.patch("src.dashboard.data.tempfile.NamedTemporaryFile", side_effect=record_temp_file):
            content = alerts_csv_bytes(self.store, camera_name="Camera_A")
        rows = list(csv.reader(content.decode("utf-8").splitlines()))
        self.assertEqual(rows[0][0], "id")
        self.assertEqual(len(rows), 3)
        self.assertEqual(len(created_paths), 1)
        self.assertFalse(created_paths[0].exists())


class DashboardAppTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temporary_directory.name) / "alerts.db"
        self.previous_db_env = os.environ.get("ALERTS_DB_PATH")
        os.environ["ALERTS_DB_PATH"] = str(self.db_path)
        self.app_path = repo_root() / "src" / "dashboard" / "app.py"

    def tearDown(self):
        if self.previous_db_env is None:
            os.environ.pop("ALERTS_DB_PATH", None)
        else:
            os.environ["ALERTS_DB_PATH"] = self.previous_db_env
        self.temporary_directory.cleanup()

    def test_app_with_two_alerts_shows_metrics_and_alert_rows(self):
        store = AlertStore(self.db_path)
        store.add(sample_alert("Camera_A", "MEDIUM", "2026-12-17T10:00:00", track=2))
        store.add(sample_alert("Camera_A", "HIGH", "2026-12-17T10:05:00", track=2))

        app = AppTest.from_file(str(self.app_path)).run(timeout=60)
        self.assertEqual(len(app.exception), 0)
        metric_values = {metric.label: str(metric.value) for metric in app.metric}
        self.assertEqual(metric_values["Total alerts"], "2")
        self.assertEqual(metric_values["HIGH"], "1")
        self.assertEqual(metric_values["MEDIUM"], "1")

        app.sidebar.selectbox(key="page_selector").set_value("Alerts")
        app.run(timeout=60)
        self.assertEqual(len(app.exception), 0)
        self.assertTrue(any("Showing 2 of 2 alerts" == element.value for element in app.text))
        self.assertEqual(len(app.dataframe[0].value), 2)

    def test_empty_database_shows_friendly_message_without_exception(self):
        AlertStore(self.db_path)
        app = AppTest.from_file(str(self.app_path)).run(timeout=60)
        self.assertEqual(len(app.exception), 0)
        self.assertTrue(
            any(
                "No alerts yet. Import a JSON Lines file on the Reports page" in element.value
                for element in app.info
            )
        )


if __name__ == "__main__":
    unittest.main()
