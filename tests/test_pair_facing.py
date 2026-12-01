"""Sparse facing data validation and Blender body-orientation regression."""

import math
import sys
import unittest
from pathlib import Path

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "blender_addons/white_model_mocap")
)
from pair_facing import (
    facing_schedule,
    orient_chest,
    relabel_mask,
    relabel_rows,
    validate_facing,
)

try:
    from mathutils import Quaternion, Vector
except ImportError:
    Quaternion = Vector = None


def segment(first, last, a=180, b=180, fade=0):
    return {
        "keys": [{"frame": first, "yaw": a}, {"frame": last, "yaw": b}],
        "blend_frames": fade,
    }


def pose(reversed_labels):
    row = [[0, 0, 0, 0.5, 0.5, 0.9] for _ in range(33)]
    for left, right in ((11, 12), (23, 24), (15, 16)):
        row[left][3], row[right][3] = (0.6, 0.4) if reversed_labels else (0.4, 0.6)
    return row


class FacingTests(unittest.TestCase):
    def test_short_arc_and_bounded_influence(self):
        schedule = facing_schedule([segment(3, 11, 170, -170, 2)], 0, 13)
        self.assertIsNone(schedule[2])
        self.assertIsNone(schedule[12])
        self.assertEqual(schedule[3][1], 0)
        self.assertEqual(schedule[4][1], 0.5)
        self.assertEqual(schedule[7][1], 1)
        self.assertAlmostEqual(abs(schedule[7][0]), math.pi)

    def test_bad_keys(self):
        for item in (
            [segment(2, 1)],
            [segment(0, 2), segment(2, 4)],
            [segment(0, 4, a=float("nan"))],
            [segment(False, 2)],
            [segment(0, 5, fade=-1)],
        ):
            with self.assertRaises(ValueError):
                validate_facing(item, 0, 8)

    def test_missing_frame_and_separate_intervals(self):
        schedule = facing_schedule([segment(0, 2), segment(3, 5)], 0, 5)
        samples = [pose(True), None, pose(True), pose(True), pose(False), pose(False)]
        mask = relabel_mask(samples, schedule, (720, 576))
        self.assertEqual(mask, [True, False, True, False, False, False])
        rows = relabel_rows(samples, mask, ((15, 16),))
        self.assertIsNone(rows[1])
        self.assertEqual(rows[0][15], samples[0][16])
        self.assertEqual(samples[0][15][3], 0.6)
        self.assertIs(rows[5], samples[5])

    @unittest.skipIf(Quaternion is None, "Blender mathutils required")
    def test_opposing_headings_fade_continuously(self):
        raw = [Quaternion((0, 0, 1), math.radians(yaw)) for yaw in (1, -1, 1)]
        schedule = [(math.pi, 0.5, 10)] * 3
        corrected = orient_chest(raw, schedule)
        front = Vector((0, -1, 0))
        for a, b in zip(corrected, corrected[1:]):
            self.assertLess((a @ front).angle(b @ front), math.radians(2))

    @unittest.skipIf(Quaternion is None, "Blender mathutils required")
    def test_turns_front_direction_without_rotating_spine_or_feet(self):
        chest = Quaternion((1, 0, 0), math.radians(26))
        schedule = facing_schedule([segment(2, 6, 180, 180, 1)], 0, 8)
        out = orient_chest([chest] * len(schedule), schedule)
        self.assertIs(out[0], chest)
        self.assertIs(out[2], chest)
        self.assertIs(out[8], chest)
        up = Vector((0, 0, 1))
        front = Vector((0, -1, 0))
        self.assertLess(((out[4] @ up) - (chest @ up)).length, 1e-6)
        self.assertGreater((out[4] @ front).y, 0.85)
        self.assertAlmostEqual((out[4] @ front).x, 0, places=5)
        recumbent = Quaternion((1, 0, 0), math.pi / 2)
        self.assertIs(orient_chest([recumbent], [schedule[4]])[0], recumbent)


if __name__ == "__main__":
    tests = unittest.defaultTestLoader.loadTestsFromTestCase(FacingTests)
    if not unittest.TextTestRunner(verbosity=2).run(tests).wasSuccessful():
        raise AssertionError("Facing guide regression failed")
