"""Blender --python tests/test_pair_ground.py -- TOOLKIT."""

from pathlib import Path
import sys
import unittest

import bpy

toolkit = Path(sys.argv[sys.argv.index("--") + 1]).resolve()
sys.path[:0] = [str(toolkit / "scripts"), str(Path(__file__).resolve().parents[1] / "blender_addons")]

from rig_library import append_character, PARTS
from white_model_mocap.pair_ground import apply_ground, _heights, _seat, _support_schedule, _vertices


class GroundTests(unittest.TestCase):
    def test_a_seat_contact_does_not_keep_the_hips_at_standing_height(self):
        rig, meshes = append_character(toolkit / "assets/rig_library", "Seat", "additional")
        rows = [
            {"frames": [0, 0], "parts": ["shin.L", "shin.R"]},
            {"frames": [3, 4], "parts": ["seat"], "approach": 2},
        ]
        scene = bpy.context.scene
        for frame in range(1, 6):
            scene.frame_set(frame)
            for side in ("L", "R"):
                for segment in ("thigh_fk.", "shin_fk.", "upper_arm_fk."):
                    bone = rig.pose.bones[segment + side]
                    bone.keyframe_insert("rotation_quaternion", frame=frame)
        apply_ground(bpy.context, (rig,), 0, 4, {"height": 0.12, "supports": {"Seat": rows}})
        for n in (3, 4):
            scene.frame_set(n + 1)
            coords = _vertices(meshes, bpy.context.evaluated_depsgraph_get())
            self.assertLessEqual(abs(_seat(coords, rig) - 0.12), 0.01)
            self.assertGreaterEqual(min(_heights(coords).values()), 0.12 - 1e-4)

    def test_reject_invalid_intervals(self):
        for rows in (
            None,
            [None],
            [{}],
            [{"frames": [1]}],
            [{"frames": [0, 2], "parts": [None]}],
            [{"frames": [0, 4], "parts": ["shin.L"]}],
        ):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                _support_schedule(rows, 0, 3, set(PARTS))

    def test_airborne_frames_and_static_root(self):
        standing, _ = append_character(toolkit / "assets/rig_library", "Still", "primary")
        jump, _ = append_character(toolkit / "assets/rig_library", "Jump", "secondary")
        standing.location.z = 2
        for frame, z in ((1, 2), (2, 2.25), (3, 2.80), (4, 2.25), (5, 2)):
            jump.location.z = z
            jump.keyframe_insert("location", frame=frame)
        contact = ["shin.L", "shin.R"]
        supports = {
            "Still": [{"frames": [0, 4], "parts": contact}],
            "Jump": [{"frames": [0, 0], "parts": contact}, {"frames": [4, 4], "parts": contact}],
        }
        report = apply_ground(bpy.context, (standing, jump), 0, 4, {"height": 0.35, "supports": supports})
        self.assertLess(report["Still"]["max_support_gap"], 1e-5)
        for actor, expected in ((standing, [0.0] * 5), (jump, [0.0, 0.25, 0.80, 0.25, 0.0])):
            meshes = {
                p: bpy.context.scene.objects[actor["production_identity"] + "_" + n] for p, n in PARTS.items()
            }
            for frame, offset in enumerate(expected, 1):
                bpy.context.scene.frame_set(frame)
                heights = _heights(_vertices(meshes, bpy.context.evaluated_depsgraph_get()))
                self.assertAlmostEqual(min(heights.values()), 0.35 + offset, places=5)


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(GroundTests)
    if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
        raise AssertionError("Ground tests failed")
