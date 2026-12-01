"""Run in Blender with the compatible toolkit directory after --."""

import math
import sys
import unittest
from pathlib import Path

import bpy
from mathutils import Matrix, Quaternion, Vector
from mathutils.bvhtree import BVHTree

toolkit = Path(sys.argv[sys.argv.index("--") + 1]).resolve()
sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "blender_addons"), str(toolkit / "scripts")]
from rig_library import append_character
from white_model_mocap.joint_limits import flex_axis
from white_model_mocap.pair_limb_guide import _clear_arm, _directions, _rotations, validate_limbs


def mesh_tree(obj):
    obj = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    return BVHTree.FromPolygons(
        [obj.matrix_world @ v.co for v in obj.data.vertices], [tuple(p.vertices) for p in obj.data.polygons]
    )


class LimbGuideTests(unittest.TestCase):
    def test_reachable_endpoint_and_positive_hinge(self):
        key = {
            "frame": 3,
            "points": [[4, 26], [-16, 5], [-8, -3]],
            "projected_root": [0, 30],
            "depth_signs": [1, -1],
        }
        track = {
            "chain": "arm.L",
            "camera_yaw": 0,
            "camera_down": 0,
            "pixels_per_unit": 40,
            "keys": [key, dict(key, frame=6)],
        }
        validate_limbs({"A": [track]}, ["A"], 0, 9)
        upper_dir, forearm_dir = _directions(track, key, (0.50, 0.50))
        projected_end = 0.50 * upper_dir + 0.50 * forearm_dir
        self.assertAlmostEqual(projected_end.x * 40, -8, places=4)
        self.assertAlmostEqual(30 - projected_end.z * 40, -3, places=4)
        rest = (Quaternion(), Quaternion((1, 0, 0), 0.12))
        upper, lower = _rotations(*rest, (upper_dir, forearm_dir), math.radians(150))
        distal = lower @ Vector((0, 1, 0))
        radial = distal - upper_dir * upper_dir.dot(distal)
        self.assertGreater(radial.dot(upper @ flex_axis(*rest)), 0)
        self.assertLessEqual(upper_dir.angle(distal), math.radians(150) + 1e-5)
        with self.assertRaises(ValueError):
            validate_limbs({"A": [track, track]}, ["A"], 0, 9)

    def test_mesh_clearance_leaves_adjacent_frames_intact(self):
        rig, parts = append_character(toolkit / "assets/rig_library", "A", "primary")
        scene = bpy.context.scene
        upper = rig.pose.bones["upper_arm_fk.L"]
        lower = rig.pose.bones["forearm_fk.L"]
        head = parts["head"]
        evaluated = head.evaluated_get(bpy.context.evaluated_depsgraph_get())
        center = sum((evaluated.matrix_world @ v.co for v in evaluated.data.vertices), Vector()) / len(
            evaluated.data.vertices
        )
        center = rig.matrix_world.inverted() @ center
        # Approach the head from the outer shoulder so the distal mesh
        # crosses it, then check the same actual surfaces after correction.
        for bone, target in ((upper, center + Vector((0.17, 0, 0))), (lower, center)):
            direction = (target - bone.head).normalized()
            rotation = (bone.tail - bone.head).rotation_difference(direction) @ bone.matrix.to_quaternion()
            bone.matrix = Matrix.LocRotScale(bone.head.copy(), rotation, bone.matrix.to_scale())
            bpy.context.view_layer.update()
        for frame in range(1, 8):
            for bone in (upper, lower):
                bone.keyframe_insert("rotation_quaternion", frame=frame)
        scene.frame_set(4)
        self.assertTrue(mesh_tree(parts["forearm.L"]).overlap(mesh_tree(head)))
        baseline = lower.matrix.copy()
        changed = _clear_arm(
            bpy.context, rig, {"chain": "arm.L", "camera_yaw": 0, "keys": [{"frame": 2}, {"frame": 4}]}
        )
        self.assertEqual(changed, [2, 3, 4])
        for n in (2, 3, 4):
            scene.frame_set(n + 1)
            self.assertFalse(mesh_tree(parts["forearm.L"]).overlap(mesh_tree(head)))
        for n in (1, 5):
            scene.frame_set(n + 1)
            for left, right in zip(lower.matrix, baseline):
                self.assertLess((left - right).length, 1e-5)


if __name__ == "__main__":
    tests = unittest.defaultTestLoader.loadTestsFromTestCase(LimbGuideTests)
    if not unittest.TextTestRunner(verbosity=2).run(tests).wasSuccessful():
        raise AssertionError("Limb guide regression failed")
