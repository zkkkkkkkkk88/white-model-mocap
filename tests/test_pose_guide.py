"""Run under Blender with --factory-startup --python-exit-code 1 --python tests/test_pose_guide.py."""

import hashlib
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from mathutils import Quaternion, Vector

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender_addons"))
from white_model_mocap.pose_guide import PoseGuide, boundary_review


class GuideTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        source = Path(tmp.name) / "test-input"
        source.write_bytes(b"same video")
        self.path = Path(tmp.name) / "guide.json"
        names = ("torso", "thigh", "shin")
        self.controls = {key: key for key in names}
        self.rig = type("Rig", (dict,), {})({"production_library_sha256": "test-rig"})
        self.rig.data = SimpleNamespace(bones={n: SimpleNamespace(head_local=Vector((0,0,0))) for n in names})
        self.capture = {"source": source, "fps": "24/1", "source_range": [0, 12]}
        rows = []
        for frame, angle in ((3, 0), (7, 120)):
            body = Quaternion((1, 0, 0), math.radians(angle))
            knee = body @ Quaternion((0, 0, 1), math.radians(85))
            rows.append({"frame": frame, "root": [float(frame), 1., -1.], "rotation": list(body),
                         "bones": {"torso":list(body), "thigh":list(body), "shin":list(knee)},
                         "offsets": {"thigh":[0.,1.,0.]}})
        self.doc = {"schema_version": 1, "space":"blender_world", "identity":"test", "template_sha256":"test-rig",
                    "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(), "fps":"24", "frames":rows}

    def load(self):
        self.path.write_text(json.dumps(self.doc), encoding="utf8")
        return PoseGuide(self.path, self.capture, "test", self.rig, self.controls, {"shin":"thigh"})

    def test_rolling_body_preserves_knee_bend_and_world_pivot(self):
        guide = self.load()
        self.assertIsNone(guide.sample(2))
        self.assertIsNone(guide.sample(8))
        for n in range(3, 8):
            points, turns = guide.sample(n)
            self.assertAlmostEqual(points["torso"].x, n)
            expected = Vector((float(n),1.,-1.))+Quaternion((1,0,0),math.radians(30*(n-3)))@Vector((0,1,0))
            self.assertLess((points["thigh"]-expected).length, 1e-5)
            bend = turns["thigh"].rotation_difference(turns["shin"])
            self.assertAlmostEqual(math.degrees(bend.angle), 85., places=4)

    def test_identifiers_must_match(self):
        for key in ("fps","identity","source_sha256","template_sha256"):
            with self.subTest(key=key):
                value = self.doc[key]
                self.doc[key] = "wrong"
                with self.assertRaises(ValueError):
                    self.load()
                self.doc[key] = value

    def test_boundary_jump_and_quaternion_sign(self):
        reference = {"torso": (Vector((0, 0, 0)), Quaternion())}
        same = {"torso": (Vector((0, 0, .01)), Quaternion((-1, 0, 0, 0)))}
        self.assertIsNone(boundary_review(reference, same, 7, 2))
        jump = {"torso": (Vector((3, 0, 0)), Quaternion((1, 0, 0), math.radians(90)))}
        result = boundary_review(reference, jump, 7, 2)
        self.assertEqual(result["source_range"], [6, 7])
        self.assertEqual(result["joints"][0]["shift_in_body_heights"], 1.5)

    def test_rejects_missing_limb_nonunit_rotation_and_unordered_frames(self):
        row = self.doc["frames"][1]
        previous = row["bones"].pop("shin")
        with self.assertRaises(ValueError):
            self.load()
        row["bones"]["shin"] = [0.,0.,0.,0.]
        with self.assertRaises(ValueError):
            self.load()
        row["bones"]["shin"] = previous
        row["frame"] = 3
        with self.assertRaises(ValueError):
            self.load()


if __name__ == "__main__":
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(GuideTest))
    if not result.wasSuccessful():
        raise AssertionError("Pose guide tests failed")
