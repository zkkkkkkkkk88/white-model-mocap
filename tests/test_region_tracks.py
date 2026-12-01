import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender_addons/white_model_mocap"))
import runner


class RegionTracksTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.path = self.root / "actors.json"
        self.box = [.1, .2, .4, .8]
        self.subjects = [{"identity": name, "keys": [{"frame": 14, "box": box}]}
                         for name, box in (("B", [.5, .2, .8, .8]), ("A", self.box))]

    def read(self):
        self.path.write_text(json.dumps({"schema_version": 1, "subjects": self.subjects}), encoding="utf-8-sig")
        return runner.load_region_tracks(self.path, ("A", "B"), 10, 20)

    def test_single_key_and_id_order(self):
        self.assertEqual(self.read()[0], [{"frame": 14, "box": self.box}])

    def test_invalid_keys_and_order(self):
        for key in ({"frame": 21, "box": self.box}, {"frame": True, "box": self.box},
                    {"frame": 14, "box": self.box}, {"frame": 16, "box": [0, 0, 1, float("nan")]}):
            with self.subTest(key=key):
                self.subjects[0]["keys"].append(key)
                with self.assertRaises(ValueError):
                    self.read()
                self.subjects[0]["keys"].pop()

    def test_missing_or_duplicate_actor(self):
        for name in ("C", "A"):
            self.subjects[0]["identity"] = name
            with self.assertRaises(ValueError):
                self.read()

    def test_guide_only_and_legacy_modes(self):
        self.read()
        lib = self.root / "assets/rig_library/library.json"
        lib.parent.mkdir(parents=True)
        lib.touch()
        args = dict(toolkit=self.root, source=lib, python=lib, packages=None, model=lib, first=10, last=20)
        with patch.object(runner, "CaptureJob") as start:
            runner.start(**args, region_tracks=self.path, identities=("A", "B"))
            request = start.call_args.args[1]
            self.assertEqual(request["subject_regions"][0], self.box)
            self.assertEqual(request["pair_mode"], "independent")
            with self.assertRaises(ValueError):
                runner.start(**args, pair_mode="shared", region_tracks=self.path, identities=("A", "B"))
            runner.start(**args)
            self.assertNotIn("pair_mode", start.call_args.args[1])

    def test_box_picker_round_trip(self):
        import cv2
        import numpy as np
        from annotate_regions import collect

        video = self.root / "sample.avi"
        writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 25, (160, 100))
        self.assertTrue(writer.isOpened())
        try:
            for index in range(3):
                writer.write(np.full((100, 160, 3), 20 * index, dtype=np.uint8))
        finally:
            writer.release()
        picks = [(16, 10, 64, 80), (80, 4, 72, 90)] * 2
        with patch.object(cv2, "selectROI", side_effect=picks), patch.object(cv2, "destroyWindow"), \
                patch.object(cv2, "destroyAllWindows"):
            result = collect(video, [0, 2], ["A", "B"])
        self.path.write_text(json.dumps(result), encoding="utf-8")
        traces = runner.load_region_tracks(self.path, ("B", "A"), 0, 2, source=video)
        self.assertEqual(traces[1][1], {"frame": 2, "box": [.1, .1, .5, .9]})
        with self.assertRaisesRegex(ValueError, "源视频"):
            runner.load_region_tracks(self.path, ("B", "A"), 0, 2, source=self.path)


if __name__ == "__main__":
    unittest.main()
