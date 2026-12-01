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
