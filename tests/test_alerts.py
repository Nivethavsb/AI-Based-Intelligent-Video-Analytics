"""Unit tests for alert records and alert manager behavior."""

from datetime import datetime
import json
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from src.alerts.alert import Alert
from src.alerts.manager import AlertConfig, AlertManager, REPO_ROOT


class FakeEvent:
    def __init__(self, level="MEDIUM", track_id=2, group="person", score=65):
        self.time_s = 4.5
        self.track_id = track_id
        self.group = group
        self.box = (5, 6, 24, 28)
        self.score = score
        self.level = level
        self.rules = ["zone_intrusion"]
        self.reasons = ["Person inside restricted zone 'Test' (+40)"]


class FakeClock:
    def __init__(self, current=None):
        self.current = current or datetime(2026, 12, 17, 10, 15, 30)

    def __call__(self):
        return self.current


class AlertManagerTests(unittest.TestCase):
    def setUp(self):
        # Keep test snapshots on the repo drive so Windows can make them
        # relative to REPO_ROOT even when the system temp drive is different.
        self.temp_dir = tempfile.TemporaryDirectory(dir=REPO_ROOT)
        self.clock = FakeClock()
        self.config = AlertConfig(
            camera_name="Test_Camera",
            source="test.mp4",
            snapshot_dir=self.temp_dir.name,
        )
        self.manager = AlertManager(self.config, clock=self.clock)
        self.frame = np.zeros((40, 50, 3), dtype=np.uint8)

    def tearDown(self):
        self.temp_dir.cleanup()

    def process(self, *events):
        return self.manager.process(events, self.frame, 4.5)

    def test_low_events_never_create_alert(self):
        self.assertEqual(self.process(FakeEvent(level="LOW", score=25)), [])

    def test_medium_once_then_duplicate_suppressed(self):
        self.assertEqual(len(self.process(FakeEvent())), 1)
        self.assertEqual(self.process(FakeEvent()), [])

    def test_medium_then_high_creates_level_upgrade(self):
        self.assertEqual(len(self.process(FakeEvent(level="MEDIUM", score=65))), 1)
        alerts = self.process(FakeEvent(level="HIGH", score=85))
        self.assertEqual([alert.level for alert in alerts], ["HIGH"])

    def test_high_then_medium_only_creates_high(self):
        self.assertEqual(len(self.process(FakeEvent(level="HIGH", score=85))), 1)
        self.assertEqual(self.process(FakeEvent(level="MEDIUM", score=65)), [])

    def test_different_tracks_are_separate_and_none_tracks_deduplicate_by_group(self):
        alerts = self.process(FakeEvent(track_id=1), FakeEvent(track_id=2))
        self.assertEqual(len(alerts), 2)
        self.assertEqual(len(self.process(FakeEvent(track_id=None), FakeEvent(track_id=None))), 1)
        self.assertEqual(self.process(FakeEvent(track_id=None)), [])
        self.assertEqual(len(self.process(FakeEvent(level="HIGH", track_id=None, score=85))), 1)

    def test_min_level_high_ignores_medium(self):
        manager = AlertManager(
            AlertConfig(min_level="HIGH", snapshots_enabled=False), clock=self.clock
        )
        self.assertEqual(manager.process([FakeEvent()], self.frame, 4.5), [])

    def test_dict_has_exact_contract_keys_and_is_json_serializable(self):
        alert = self.process(FakeEvent())[0]
        data = alert.to_dict()
        self.assertEqual(
            set(data),
            {
                "camera_name", "source", "video_time_s", "created_at", "track_id", "group",
                "score", "level", "rules", "reasons", "box", "snapshot_path",
            },
        )
        self.assertIsInstance(data["box"], list)
        self.assertEqual(len(data["box"]), 4)
        self.assertTrue(all(type(value) is int for value in data["box"]))
        self.assertIsInstance(data["rules"], list)
        self.assertIsInstance(data["reasons"], list)
        json.dumps(data)

    def test_from_dict_round_trip_and_missing_field(self):
        alert = self.process(FakeEvent())[0]
        self.assertEqual(Alert.from_dict(alert.to_dict()), alert)
        incomplete = alert.to_dict()
        del incomplete["camera_name"]
        with self.assertRaisesRegex(ValueError, "camera_name"):
            Alert.from_dict(incomplete)

    def test_snapshot_path_file_name_and_original_frame(self):
        before = self.frame.copy()
        alert = self.process(FakeEvent())[0]
        saved_path = REPO_ROOT / Path(alert.snapshot_path)
        self.assertTrue(saved_path.is_file())
        self.assertNotIn("\\", alert.snapshot_path)
        self.assertRegex(Path(alert.snapshot_path).name, r"alert_0001_track2_MEDIUM\.jpg$")
        np.testing.assert_array_equal(self.frame, before)

    def test_snapshots_disabled_has_empty_path_and_writes_no_files(self):
        manager = AlertManager(
            AlertConfig(snapshot_dir=self.temp_dir.name, snapshots_enabled=False), clock=self.clock
        )
        alert = manager.process([FakeEvent()], self.frame, 4.5)[0]
        self.assertEqual(alert.snapshot_path, "")
        self.assertFalse(list(Path(self.temp_dir.name).rglob("*.jpg")))

    def test_created_at_uses_fake_clock_format(self):
        alert = self.process(FakeEvent())[0]
        self.assertEqual(alert.created_at, "2026-12-17T10:15:30")

    def test_reset_clears_alert_memory_and_changes_run_id(self):
        first_run_id = self.manager.run_id
        self.assertEqual(len(self.process(FakeEvent())), 1)
        self.clock.current = datetime(2026, 12, 17, 10, 15, 31)
        self.manager.reset()
        self.assertNotEqual(self.manager.run_id, first_run_id)
        self.assertEqual(len(self.process(FakeEvent())), 1)

    def test_same_second_reset_still_changes_run_id(self):
        first_run_id = self.manager.run_id
        self.manager.reset()
        self.assertNotEqual(self.manager.run_id, first_run_id)


if __name__ == "__main__":
    unittest.main()
