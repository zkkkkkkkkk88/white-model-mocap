"""Export evaluated FK poses from an edited template rig, using zero-based source frames."""

import argparse
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

import bpy


BONES = ("torso", "head", "upper_arm_fk.L", "forearm_fk.L", "upper_arm_fk.R", "forearm_fk.R",
         "thigh_fk.L", "shin_fk.L", "thigh_fk.R", "shin_fk.R")
PIVOTS = ("head", "upper_arm_fk.L", "upper_arm_fk.R", "thigh_fk.L", "thigh_fk.R")


def source_frames(spec):
    """Comma-separated single frames or inclusive ranges such as 12,18,22-28."""
    chosen = set()
    try:
        for token in spec.split(","):
            bounds = token.strip().split("-")
            if len(bounds) not in (1, 2) or not all(i.isdecimal() for i in bounds):
                raise ValueError
            start, end = int(bounds[0]), int(bounds[-1])
            if start > end:
                raise ValueError
            chosen.update(range(start, end + 1))
    except ValueError:
        raise argparse.ArgumentTypeError("Use zero-based source frames such as 12,18,22-28") from None
    return sorted(chosen)


def rotation(matrix):
    # The guide stores rotations and fixed template lengths, so silently dropping scale,
    # shear or a mirror transform would move joints on import.
    axes = matrix.to_3x3()
    metric = axes.transposed() @ axes
    if axes.determinant() <= 0 or any(
        not math.isclose(metric[i][j], float(i == j), abs_tol=0.001)
        for i in range(3) for j in range(3)
    ):
        raise ValueError("The reference rig must have rigid world transforms (no mirror, shear or scale).")
    return matrix.to_quaternion().normalized()


def sample_guide(context, rig, source, frames, *, ffprobe="ffprobe"):
    if rig is None or rig.type != "ARMATURE" or not all(rig.get(k) for k in (
            "production_identity", "production_library_sha256")):
        raise ValueError("Select an identified White Model production rig.")
    frames = list(frames)
    if not frames or any(type(i) is not int or i < 0 for i in frames) or frames != sorted(set(frames)):
        raise ValueError("Source frames must be unique nonnegative integers in ascending order.")
    source = Path(source)
    probe = subprocess.run(
        [str(ffprobe), "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=avg_frame_rate,nb_frames", "-of", "json", str(source)],
        check=True, capture_output=True,
    )
    video = json.loads(probe.stdout)["streams"][0]
    rate = Fraction(video["avg_frame_rate"])
    count = video.get("nb_frames")
    scene = context.scene
    if rate <= 0 or abs(scene.render.fps / scene.render.fps_base - float(rate)) > 0.001:
        raise ValueError("The source video and reference scene must use the same frame rate.")
    if count not in (None, "N/A") and frames[-1] >= int(count):
        raise ValueError("A guide frame falls outside the source video.")
    if frames[0] + 1 < scene.frame_start or frames[-1] + 1 > scene.frame_end:
        raise ValueError("The reference scene must cover all requested source frames (source 0 = Blender 1).")
    with source.open("rb") as stream:
        source_digest = hashlib.file_digest(stream, "sha256").hexdigest()
    timeline = scene.frame_current, scene.frame_subframe
    rows = []
    try:
        for index in frames:
            scene.frame_set(index + 1)
            evaluated = rig.evaluated_get(context.evaluated_depsgraph_get())
            matrices = {name: evaluated.matrix_world @ evaluated.pose.bones[name].matrix for name in BONES}
            turns = {name: rotation(matrix) for name, matrix in matrices.items()}
            root = matrices["torso"].translation
            basis = turns["torso"] @ evaluated.data.bones["torso"].matrix_local.to_quaternion().inverted()
            rows.append({
                "frame": index, "root": list(root), "rotation": list(basis.normalized()),
                "bones": {name: list(q) for name, q in turns.items()},
                "offsets": {name: list(basis.inverted() @ (matrices[name].translation - root)) for name in PIVOTS},
            })
    finally:
        scene.frame_set(timeline[0], subframe=timeline[1])
    return {"schema_version": 1, "identity": rig["production_identity"], "source_sha256": source_digest,
            "template_sha256": rig["production_library_sha256"], "fps": str(rate),
            "space": "blender_world", "frames": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rig", required=True, help="Armature object in the open reference scene")
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--frames", required=True, type=source_frames)
    parser.add_argument("--ffprobe", default="ffprobe")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    guide = sample_guide(bpy.context, bpy.context.scene.objects.get(args.rig),
                         args.source.resolve(), args.frames, ffprobe=args.ffprobe)
    content = json.dumps(guide, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(content)
    print(f"Exported {len(guide['frames'])} edited source-frame poses to {args.output}")


if __name__ == "__main__":
    main()
