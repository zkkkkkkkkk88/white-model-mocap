"""Run in Blender with the compatible toolkit path after --."""

import sys
from pathlib import Path

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender_addons"))
sys.path.insert(0, str(Path(sys.argv[sys.argv.index("--") + 1]) / "scripts"))
from white_model_mocap.pair import _surface_review


def actor(name):
    bpy.ops.object.armature_add()
    armature = bpy.context.object
    bpy.ops.mesh.primitive_cube_add(size=1)
    cube = bpy.context.object
    cube.name = name
    cube.parent = armature
    return armature, cube


first_rig, first_mesh = actor("FirstBody")
second_rig, second_mesh = actor("SecondBody")
second_mesh.location = (0.20, 0.05, -0.15)
for frame, depth in ((11, 3), (12, 0.25), (13, 3)):
    second_rig.location.y = depth
    second_rig.keyframe_insert(data_path="location", frame=frame)
report = _surface_review(bpy.context, (first_rig, second_rig), 10, 12)
assert report["checked_frames"] == 3 and report["intersecting_frames"] == 1, report
assert report["source_ranges"] == [[11, 11]]
assert report["mesh_pairs"] == [{"objects": [first_mesh.name, second_mesh.name], "frames": 1}]
print("Frame-specific mesh surface review verified")

from rig_library import PARTS

first_rig["production_identity"] = "A"
second_rig["production_identity"] = "B"
first_mesh.name = "A_" + PARTS["torso"]
second_mesh.name = "B_" + PARTS["torso"]
bpy.ops.mesh.primitive_cube_add(size=1, location=(0.2, 0.1, 0.25))
attached = bpy.context.object
attached.name = "A_" + PARTS["forearm.L"]
attached.parent = first_rig
report = _surface_review(bpy.context, (first_rig, second_rig), 10, 12, check_self=True)
issues = report["non_adjacent_surfaces"]
assert not issues["B"] and len(issues["A"]) == 1, issues
assert issues["A"][0]["source_ranges"] == [[10, 12]]
assert set(issues["A"][0]["objects"]) == {attached.name, first_mesh.name}
# A shoulder seam touches the torso by construction.
attached.name = "A_" + PARTS["upper_arm.L"]
report = _surface_review(bpy.context, (first_rig, second_rig), 10, 12, check_self=True)
assert report["non_adjacent_surfaces"] == {"A": [], "B": []}
print("Non-adjacent limb review verified")
