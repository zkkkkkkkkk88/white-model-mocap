"""Run in Blender with the compatible toolkit directory after --."""

import math
import sys
import unittest
from pathlib import Path

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender_addons"))
sys.path.insert(0, str(Path(sys.argv[sys.argv.index("--") + 1]) / "scripts"))
from white_model_mocap.pair import _surface_review
from white_model_mocap.pair_depth import _projected_gap, apply_depth, validate_depth


class DepthTests(unittest.TestCase):
    def test_sloping_surface_with_small_projected_overlap(self):
        # Across either whole part the depth ranges by 10 units; within
        # their common X/Z footprint the actual depth difference is only 1.
        front = np.array([(0, 1, 0), (1, 11, 0), (0, 1, 1)], dtype=float)
        back = np.array([(.8, 8, 0), (1.8, 18, 0), (.8, 8, 1)], dtype=float)
        self.assertAlmostEqual(_projected_gap(front, back), 1.0)
        self.assertAlmostEqual(_projected_gap(front, back[::-1]), 1.0)
        self.assertEqual(_projected_gap(front, back + (0, 0, .8)), -math.inf)

    def test_shot_order_validation(self):
        for value in ({"front": "other"}, {"front": "A", "clearance": float("nan")},
                      {"front": "A", "clearance": -1}, {"front": "A", "near": 2}):
            with self.assertRaises(ValueError):
                validate_depth(value, ("A", "B"))

    def test_contained_mesh_and_motion_kept(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        scene = bpy.context.scene
        rigs = []
        for name, size in (("A", 1), ("B", .35)):
            bpy.ops.object.armature_add()
            rig = bpy.context.object
            rig["production_identity"] = name
            bpy.ops.mesh.primitive_cube_add(size=size)
            mesh = bpy.context.object
            mesh.parent = rig
            rigs.append(rig)
        for rig in rigs:
            for frame in range(1, 5):
                rig.location.x, rig.location.z = .5 * frame, .15 * frame
                rig.location.y = .1 * frame
                rig.keyframe_insert(data_path="location", frame=frame)
        scene.frame_set(3)
        result = apply_depth(bpy.context, rigs, 0, 3, None)
        self.assertEqual(result["status"], "unchanged")
        # B is completely inside A, so surface-only tests would miss it.
        settings = {"front": "B", "clearance": .01}
        result = apply_depth(bpy.context, rigs, 0, 3, settings)
        self.assertAlmostEqual(result["added_separation"], .5 + .175 + .01, places=4)
        self.assertEqual(scene.frame_current, 3)
        for frame in range(1, 5):
            scene.frame_set(frame)
            for rig in rigs:
                self.assertAlmostEqual(rig.location.x, .5 * frame)
                self.assertAlmostEqual(rig.location.z, .15 * frame)
            depth = [rig.location.y for rig in rigs]
            self.assertGreater(depth[0] - depth[1], .685)
            self.assertAlmostEqual(sum(depth) / 2, .1 * frame)
        self.assertEqual(_surface_review(bpy.context, rigs, 0, 3)["intersecting_frames"], 0)
        repeated = apply_depth(bpy.context, rigs, 0, 3, settings)
        self.assertLess(repeated["added_separation"], 1e-6)


if __name__ == "__main__":
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(DepthTests))
    if not result.wasSuccessful():
        raise AssertionError("Pair depth checks failed")
