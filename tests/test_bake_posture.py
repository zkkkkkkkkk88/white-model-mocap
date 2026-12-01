"""Exercise the shipped rig with synthetic observations in Blender.

Run with Blender's --python option and pass the toolkit directory after --.
"""

import math
from pathlib import Path
import sys

import bpy
from mathutils import Quaternion

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_body_context import SIZE, sample
from white_model_mocap import motion


def bake_observations(toolkit, identity, role, orientation, count, obscured):
    observations = [sample(orientation) for _ in range(count)]
    for frame in obscured:
        for index in (25, 26, 27, 28):
            observations[frame][index][5] = 0
    capture = {
        "samples": observations,
        "source_range": [0, count - 1],
        "source_frame_count": count,
        "fps": "24",
        "source_size": list(SIZE),
        "image_torso_motion": {"up": [.014 * math.sin(i * math.tau / 12) for i in range(count)]},
    }
    return motion.bake(bpy.context, toolkit=toolkit, capture=capture, identity=identity,
                       role=role, sync_timeline=True, gait_mode="auto")[1]


if __name__ == "__main__":
    toolkit = Path(sys.argv[sys.argv.index("--") + 1]).resolve()
    count = 64
    standing = bake_observations(toolkit, "Upright", "primary", Quaternion(), count, range(count))
    sideways = bake_observations(toolkit, "Tilted", "secondary",
                                Quaternion((0, 1, 0), math.pi / 2), count, range(count))
    brief = bake_observations(toolkit, "BriefOcclusion", "third", Quaternion(), count, range(32, 34))
    assert standing["gait_completion"]["inferred_frames"]["L"] == count
    assert standing["gait_completion"]["inferred_frames"]["R"] == count
    assert not standing["pose_processing"].endswith("v19")
    assert sideways["gait_completion"]["cadence_source"] == "none"
    assert sideways["gait_completion"]["inferred_frames"] == {"L": 0, "R": 0}
    posture = sideways["posture_handling"]
    assert posture["upright_prior_suppressed_frames"] == count
    assert posture["guided_source_ranges"] == [[0, count - 1]]
    assert sideways["pose_processing"].endswith("v19")
    assert brief["gait_completion"]["inferred_frames"] == {"L": 0, "R": 0}
    assert not any(brief["posture_handling"].values())
    assert not brief["pose_processing"].endswith("v19")
    print("Standing and tilted bakes verified", standing["gait_completion"], sideways["posture_handling"])
    print("Brief upright leg occlusion still preserves normal observation handling", brief["gait_completion"])
