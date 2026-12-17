import csv
import json
from pathlib import Path
import tempfile
import unittest

from src.storage.database import AlertStore, FIELDS, validate_alert


def alert(number=1, *, track_id=2, level="MEDIUM", group="person", camera="Camera_01", created="2026-12-17T10:15:30", score=65, rules=None):
    return {
        "camera_name": camera,
        "source": "test.mp4",
        "video_time_s": float(number),
        "created_at": created,
        "track_id": track_id,
        "group": group,
        "score": score,
        "level": level,
        "rules": rules or ["zone_intrusion"],
        "reasons": ["Test reason (+40)"],
        "box": [1, 2, 3, 4],
        "snapshot_path": "data/snapshots/test.jpg",
    }


class StorageTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp.name) / "nested" / "alerts.db"
        self.store = AlertStore(self.db_path)

    def tearDown(self):
        self.temp.cleanup()

    def test_database_and_missing_parent_are_created(self):
        self.assertTrue(self.db_path.is_file())
        self.assertEqual(self.store.count(), 0)

    def test_add_and_get_round_trip(self):
        original = alert()
        alert_id = self.store.add(original)
        self.assertIsInstance(alert_id, int)
        saved = self.store.get(alert_id)
        self.assertEqual(saved, {**original, "id": alert_id})

    def test_duplicate_and_null_track_id_are_skipped(self):
        original = alert()
        self.assertIsNotNone(self.store.add(original))
        self.assertIsNone(self.store.add(original))
        null_alert = alert(2, track_id=None)
        self.assertIsNotNone(self.store.add(null_alert))
        self.assertIsNone(self.store.add(null_alert))

    def test_validate_alert_errors(self):
        cases = [
            ("missing", lambda d: d.pop("group"), "missing"),
            ("extra", lambda d: d.update(extra=True), "unknown"),
            ("low", lambda d: d.update(level="LOW"), "LOW"),
            ("score", lambda d: d.update(score=101), "score"),
            ("box", lambda d: d.update(box=[1, 2, 3]), "box"),
            ("rules", lambda d: d.update(rules="zone_intrusion"), "rules"),
        ]
        for name, change, message in cases:
            with self.subTest(name=name):
                data = alert()
                change(data)
                with self.assertRaisesRegex(ValueError, message):
                    validate_alert(data)

    def test_add_many_counts(self):
        items = [alert(1), alert(2, track_id=3), alert(1)]
        self.assertEqual(self.store.add_many(items), (2, 1))

    def test_filters_order_limit_offset_and_count(self):
        self.store.add_many([
            alert(1, level="MEDIUM", group="person", camera="A", created="2026-12-17T10:00:00"),
            alert(2, level="HIGH", group="vehicle", camera="B", created="2026-12-17T11:00:00"),
            alert(3, level="HIGH", group="person", camera="A", created="2026-12-17T12:00:00"),
        ])
        self.assertEqual([row["video_time_s"] for row in self.store.list_alerts()], [3.0, 2.0, 1.0])
        self.assertEqual(self.store.count(level="HIGH"), 2)
        self.assertEqual(self.store.count(group="person", camera_name="A"), 2)
        self.assertEqual(self.store.count(since="2026-12-17T11:00:00", until="2026-12-17T11:00:00"), 1)
        self.assertEqual([row["video_time_s"] for row in self.store.list_alerts(limit=1, offset=1)], [2.0])
        self.assertEqual([row["video_time_s"] for row in self.store.list_alerts(newest_first=False)], [1.0, 2.0, 3.0])

    def test_summary_empty_and_known_data(self):
        self.assertEqual(self.store.summary(), {"total": 0, "by_level": {}, "by_group": {}, "by_camera": {}, "by_rule": {}, "first_created_at": None, "last_created_at": None, "max_score": 0})
        self.store.add_many([
            alert(1, level="MEDIUM", group="person", camera="A", score=50, rules=["night", "zone_intrusion"]),
            alert(2, level="HIGH", group="vehicle", camera="B", score=90, rules=["night", "vehicle_in_zone"]),
        ])
        summary = self.store.summary()
        self.assertEqual(summary["total"], 2)
        self.assertEqual(summary["by_level"], {"HIGH": 1, "MEDIUM": 1})
        self.assertEqual(summary["by_group"], {"person": 1, "vehicle": 1})
        self.assertEqual(summary["by_camera"], {"A": 1, "B": 1})
        self.assertEqual(summary["by_rule"], {"night": 2, "vehicle_in_zone": 1, "zone_intrusion": 1})
        self.assertEqual(summary["max_score"], 90)

    def test_quote_is_parameterized(self):
        camera = "O'Brien\" OR 1=1"
        self.store.add(alert(camera=camera))
        self.assertEqual(self.store.list_alerts(camera_name=camera)[0]["camera_name"], camera)

    def test_import_jsonl_valid_duplicate_bom_empty_and_bad_atomic(self):
        valid = Path(self.temp.name) / "valid.jsonl"
        valid.write_text("\ufeff" + json.dumps(alert(1)) + "\n\n" + json.dumps(alert(2, track_id=3)), encoding="utf-8")
        self.assertEqual(self.store.import_jsonl(valid), (2, 0))
        self.assertEqual(self.store.import_jsonl(valid), (0, 2))
        bad = Path(self.temp.name) / "bad.jsonl"
        bad.write_text(json.dumps(alert(3, track_id=4)) + "\n{bad json}\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "line 2"):
            self.store.import_jsonl(bad)
        self.assertEqual(self.store.count(), 2)

    def test_export_csv(self):
        self.store.add(alert())
        output = Path(self.temp.name) / "exports" / "alerts.csv"
        self.assertEqual(self.store.export_csv(output), 1)
        with output.open(encoding="utf-8", newline="") as file:
            rows = list(csv.reader(file))
        self.assertEqual(rows[0], ["id", *FIELDS])
        self.assertEqual(len(rows), 2)
        self.assertEqual(json.loads(rows[1][9]), ["zone_intrusion"])

    def test_clear_and_context_manager(self):
        self.store.add(alert())
        with AlertStore(self.db_path) as store:
            self.assertEqual(store.clear(), 1)
        self.assertEqual(self.store.count(), 0)


if __name__ == "__main__":
    unittest.main()
