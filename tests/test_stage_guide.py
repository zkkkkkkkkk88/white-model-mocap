import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender_addons/white_model_mocap"))
from stage_guide import load_stage_guide


class StageGuideTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.guide = Path(folder.name) / "stage.json"
        self.source = Path(folder.name) / "clip"
        self.source.write_bytes(b"test footage")
        self.data = {"schema_version": 1, "source_range": [8, 25],
                     "depth": {"front": "A"}, "source_sha256": hashlib.sha256(b"test footage").hexdigest()}

    def read(self):
        self.guide.write_text(json.dumps(self.data), encoding="utf-8-sig")
        return load_stage_guide(self.guide, self.source, 8, 25)

    def test_optional_and_source_match(self):
        self.assertIsNone(load_stage_guide(None, self.source, 8, 25))
        self.assertEqual(self.read(), self.data)
        self.source.write_bytes(b"different")
        with self.assertRaisesRegex(ValueError, "源视频"):
            self.read()

    def test_shot_and_calibration_required(self):
        for change in ({"source_range": [0, 25]}, {"source_range": [False, 25]}, {"depth": None},
                       {"depth": []}, {"schema_version": True}):
            with self.subTest(change=change):
                original = self.data.copy()
                self.data.update(change)
                with self.assertRaises(ValueError):
                    self.read()
                self.data = original

    def test_actor_calibration_can_be_used_without_ground_or_depth(self):
        del self.data["depth"]
        self.data["facing"] = {"B": [{"keys": [{"frame": 10, "yaw": 160}, {"frame": 15, "yaw": 185}]}]}
        self.assertEqual(self.read(), self.data)
        for tracks in ({}, {"": [{}]}, {"A": []}, {"A": "back"}):
            with self.subTest(tracks=tracks):
                self.data["facing"] = tracks
                with self.assertRaises(ValueError):
                    self.read()


if __name__ == "__main__":
    unittest.main()
