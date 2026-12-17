import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from src.rules.config import RulesConfig, Zone, load_zones, validate_polygon
from src.rules.engine import RulesEngine, foot_point, is_night, level_for, point_in_polygon


class FakeDetection:
    def __init__(self, group, box, track_id=None):
        self.group = group
        self.box = box
        self.track_id = track_id


FRAME_SIZE = (1000, 1000)
ZONE = Zone("Restricted Strip", [(0.4, 0.4), (0.7, 0.4), (0.7, 0.8), (0.4, 0.8)])


class RulesTests(unittest.TestCase):
    def test_point_in_polygon_inside_outside_and_concave(self):
        polygon = [(0, 0), (4, 0), (4, 4), (0, 4)]
        self.assertTrue(point_in_polygon((2, 2), polygon))
        self.assertFalse(point_in_polygon((5, 2), polygon))
        concave = [(0, 0), (4, 0), (4, 1), (1, 1), (1, 4), (0, 4)]
        self.assertTrue(point_in_polygon((0.5, 3), concave))
        self.assertFalse(point_in_polygon((2, 2), concave))

    def test_foot_point(self):
        self.assertEqual(foot_point((100, 200, 300, 600), (1000, 800)), (0.2, 0.75))

    def test_is_night_on_off_and_auto_midnight_wrap(self):
        config = RulesConfig(night_mode="on")
        self.assertTrue(is_night(0, config))
        config.night_mode = "off"
        self.assertFalse(is_night(0, config))
        config.night_mode = "auto"
        config.clock_start = "22:00"
        self.assertTrue(is_night(3600, config))
        self.assertFalse(is_night(14 * 3600, config))
        self.assertTrue(is_night(7 * 3600, config))
        self.assertFalse(is_night(9 * 3600, config))

    def test_zone_intrusion_score(self):
        engine = RulesEngine(RulesConfig(zones=[ZONE], night_mode="off"))
        events = engine.process([FakeDetection("person", (450, 400, 550, 600), 1)], 0, FRAME_SIZE)
        self.assertEqual(events[0].score, 40)
        engine.reset()
        self.assertEqual(engine.process([FakeDetection("person", (0, 0, 50, 100), 1)], 0, FRAME_SIZE), [])

    def test_person_zone_night_loitering_score(self):
        config = RulesConfig(zones=[ZONE], night_mode="on", loiter_seconds=2)
        engine = RulesEngine(config)
        detection = FakeDetection("person", (450, 400, 550, 600), 1)
        engine.process([detection], 0, FRAME_SIZE)
        events = engine.process([detection], 2, FRAME_SIZE)
        self.assertEqual(events[0].score, 85)
        self.assertEqual(events[0].level, "HIGH")

    def test_vehicle_zone_night_score(self):
        config = RulesConfig(zones=[ZONE], night_mode="on")
        event = RulesEngine(config).process([FakeDetection("vehicle", (450, 400, 550, 600), 2)], 0, FRAME_SIZE)[0]
        self.assertEqual(event.score, 75)
        self.assertEqual(event.level, "HIGH")

    def test_animals_are_not_scored(self):
        config = RulesConfig(zones=[ZONE], night_mode="on")
        self.assertEqual(
            RulesEngine(config).process([FakeDetection("animal", (450, 400, 550, 600), 3)], 0, FRAME_SIZE),
            [],
        )

    def test_loitering_delay_move_and_missing_track_id(self):
        config = RulesConfig(loiter_seconds=2, night_mode="off", zones=[])
        engine = RulesEngine(config)
        same = FakeDetection("person", (450, 400, 550, 600), 1)
        self.assertEqual(engine.process([same], 0, FRAME_SIZE), [])
        self.assertEqual(engine.process([same], 1.9, FRAME_SIZE), [])
        self.assertIn("loitering", engine.process([same], 2, FRAME_SIZE)[0].rules)
        moved = FakeDetection("person", (700, 400, 800, 600), 1)
        self.assertEqual(engine.process([moved], 3, FRAME_SIZE), [])
        self.assertEqual(engine.process([FakeDetection("person", same.box)], 10, FRAME_SIZE), [])

    def test_old_tracks_are_forgotten(self):
        config = RulesConfig(loiter_seconds=2, track_timeout_s=2, night_mode="off")
        engine = RulesEngine(config)
        detection = FakeDetection("person", (100, 100, 200, 200), 9)
        engine.process([detection], 0, FRAME_SIZE)
        engine.process([], 3, FRAME_SIZE)
        engine.process([detection], 3, FRAME_SIZE)
        self.assertEqual(engine.process([detection], 4.9, FRAME_SIZE), [])

    def test_level_boundaries(self):
        config = RulesConfig()
        self.assertEqual(level_for(39, config), "LOW")
        self.assertEqual(level_for(40, config), "MEDIUM")
        self.assertEqual(level_for(69, config), "MEDIUM")
        self.assertEqual(level_for(70, config), "HIGH")

    def test_load_zones_valid_missing_invalid_and_too_few_points(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            valid = root / "valid.json"
            valid.write_text(json.dumps({"zones": [{"name": "A", "points": [[0, 0], [1, 0], [1, 1]]}]}), encoding="utf-8")
            zones = load_zones(valid)
            self.assertEqual(zones[0].name, "A")
            self.assertEqual(zones[0].points, [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0)])
            with self.assertRaises(FileNotFoundError):
                load_zones(root / "missing.json")
            invalid = root / "invalid.json"
            invalid.write_text("{bad", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_zones(invalid)
            too_few = root / "too_few.json"
            too_few.write_text(json.dumps({"zones": [{"name": "A", "points": [[0, 0], [1, 0]]}]}), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_zones(too_few)

    def test_validate_polygon_shapes(self):
        self.assertEqual(validate_polygon([(0, 0), (1, 0), (1, 1), (0, 1)]), [])
        self.assertTrue(any("self-intersection" in problem for problem in validate_polygon([(0, 0), (1, 1), (0, 1), (1, 0)])))
        self.assertTrue(any("repeated" in problem or "consecutive" in problem for problem in validate_polygon([(0, 0), (1, 0), (1, 0), (0, 1)])))
        self.assertTrue(any("area" in problem for problem in validate_polygon([(0, 0), (0.5, 0.5), (1, 1)])))
        self.assertTrue(any("fewer than 3" in problem for problem in validate_polygon([(0, 0), (1, 0)])))
        self.assertTrue(any("outside" in problem for problem in validate_polygon([(-0.1, 0), (1, 0), (1, 1)])))
        concave = [(0, 0), (1, 0), (1, 0.25), (0.25, 0.25), (0.25, 1), (0, 1)]
        self.assertEqual(validate_polygon(concave), [])

    def test_load_zones_rejects_self_intersection(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "bow_tie.json"
            path.write_text(json.dumps({"zones": [{"name": "Bow Tie", "points": [[0, 0], [1, 1], [0, 1], [1, 0]]}]}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Bow Tie.*self-intersection"):
                load_zones(path)

    def test_vehicle_reasons_are_distinct_and_have_points(self):
        config = RulesConfig(zones=[ZONE], night_mode="off")
        event = RulesEngine(config).process([FakeDetection("vehicle", (450, 400, 550, 600), 2)], 0, FRAME_SIZE)[0]
        self.assertEqual(len(event.reasons), 2)
        self.assertNotEqual(event.reasons[0], event.reasons[1])
        self.assertTrue(event.reasons[0].endswith("(+40)"))
        self.assertTrue(event.reasons[1].endswith("(+10)"))

    def test_night_reason_on_has_no_clock_and_auto_has_clock(self):
        detection = FakeDetection("person", (0, 0, 100, 100), 1)
        forced = RulesEngine(RulesConfig(night_mode="on")).process([detection], 0, FRAME_SIZE)[0]
        self.assertIn("Night mode forced ON (+25)", forced.reasons)
        self.assertNotIn("22:00", forced.reasons[0])
        auto_config = RulesConfig(night_mode="auto", clock_start="23:30")
        auto = RulesEngine(auto_config).process([detection], 0, FRAME_SIZE)[0]
        self.assertIn("Night time (23:30) (+25)", auto.reasons)

    def test_loiter_radius_controls_drifting_track(self):
        def detection_at(second):
            left = 150 + 30 * second
            return FakeDetection("person", (left, 100, left + 100, 200), 4)

        default_engine = RulesEngine(RulesConfig(night_mode="off", loiter_seconds=2, loiter_radius_frac=0.05))
        default_engine.process([detection_at(0)], 0, FRAME_SIZE)
        default_engine.process([detection_at(1)], 1, FRAME_SIZE)
        self.assertEqual(default_engine.process([detection_at(2)], 2, FRAME_SIZE), [])

        larger_engine = RulesEngine(RulesConfig(night_mode="off", loiter_seconds=2, loiter_radius_frac=0.10))
        larger_engine.process([detection_at(0)], 0, FRAME_SIZE)
        larger_engine.process([detection_at(1)], 1, FRAME_SIZE)
        event = larger_engine.process([detection_at(2)], 2, FRAME_SIZE)[0]
        self.assertIn("loitering", event.rules)


if __name__ == "__main__":
    unittest.main()
