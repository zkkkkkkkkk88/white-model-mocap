import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender_addons/white_model_mocap"))
from capture_geometry import detector_size


class DetectorGeometryTests(unittest.TestCase):
    def stream(self, sar, rotation=0, cfr=True):
        return {"cfr_detected": cfr, "rotation": rotation,
                "video": {"width": 1280, "height": 688, "sample_aspect_ratio": sar}}

    def test_display_aspect(self):
        for ratio, dimensions in (("172:173", (1273, 688)), ("1:1", (1280, 688)),
                                  ("4:3", (1280, 516)), ("N/A", (1280, 688))):
            with self.subTest(ratio=ratio):
                self.assertEqual(detector_size(self.stream(ratio)), dimensions)

    def test_timeline_and_unresolved_display_metadata(self):
        for info in (self.stream("1:1", cfr=False), self.stream("1:1", rotation=90),
                     self.stream("0:1"), self.stream("1:0"), self.stream("bad")):
            with self.subTest(info=info), self.assertRaises(ValueError):
                detector_size(info)


if __name__ == "__main__":
    unittest.main()
