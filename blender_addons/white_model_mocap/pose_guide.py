"""Transfer a bounded interval of artist-annotated world-space poses between matching rigs."""

from bisect import bisect_left
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path

from mathutils import Quaternion, Vector


def _values(row, size, label):
    if (not isinstance(row, list) or len(row) != size or
            not all(type(v) in (int, float) and math.isfinite(v) for v in row)):
        raise ValueError(f"姿态引导 {label} 需要 {size} 个有限数值")
    return row


def _rotation(row, label):
    values = _values(row, 4, label)
    if abs(sum(v * v for v in values) - 1.0) > 0.002:
        raise ValueError(f"姿态引导 {label} 需要单位四元数 (w,x,y,z)")
    return Quaternion(values).normalized()


def boundary_review(previous, current, source_frame, stature):
    """Flag a large single-frame discontinuity where manual world space meets automatic motion."""
    findings = []
    for name, (position, rotation) in current.items():
        old_position, old_rotation = previous[name]
        shift = (position - old_position).length / stature
        turn = math.degrees(2 * math.acos(min(1., abs(old_rotation.dot(rotation)))))
        if shift > .15 or turn > 45.:
            findings.append({"control": name, "shift_in_body_heights": round(shift, 4), "degrees": round(turn, 2)})
    if findings:
        return {"control": "full_body", "source_range": [source_frame - 1, source_frame],
                "treatment": "unresolved", "reason": "pose_guide_boundary_jump", "joints": findings}
    return None


class PoseGuide:
    """Anchors store local bend rotations so a rolling parent carries both knee segments."""

    def __init__(self, path, capture, identity, rig, controls, parents):
        self.parents = {controls[child]: controls[parent] for child, parent in parents.items()}
        expected = set(controls.values())
        rest_offsets = {name: rig.data.bones[name].head_local - rig.data.bones["torso"].head_local
                        for name in expected - self.parents.keys() - {"torso"}}
        raw = Path(path).read_bytes()
        doc = json.loads(raw.decode("utf-8-sig"))
        if not isinstance(doc, dict) or doc.get("schema_version") != 1 or doc.get("space") != "blender_world":
            raise ValueError("姿态引导需要 schema_version=1 和 space=blender_world")
        if doc.get("identity") != identity or not rig.get("production_library_sha256") or (
                doc.get("template_sha256") != rig["production_library_sha256"]):
            raise ValueError("姿态引导角色或骨架模板与当前作业不匹配")
        try:
            rate = Fraction(str(doc["fps"]))
        except (ValueError, ZeroDivisionError, KeyError) as error:
            raise ValueError("姿态引导 fps 需要有效帧率") from error
        with Path(capture["source"]).open("rb") as stream:
            source_digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if rate != Fraction(capture["fps"]) or doc.get("source_sha256") != source_digest:
            raise ValueError("姿态引导的源文件指纹或帧率与当前源片不匹配")
        rows = doc.get("frames")
        if not isinstance(rows, list) or not rows:
            raise ValueError("姿态引导需要至少一个源帧")
        self.frames = []
        self.anchors = []
        first, last = capture["source_range"]
        for row in rows:
            frame = row.get("frame") if isinstance(row, dict) else None
            if type(frame) is not int or not first <= frame <= last or (self.frames and frame <= self.frames[-1]):
                raise ValueError("姿态引导源帧须在当前镜头内严格递增")
            bones = row.get("bones")
            offsets = row.get("offsets", {})
            if not isinstance(bones, dict) or set(bones) != expected:
                raise ValueError("姿态引导每个锚帧需要完整的模板 FK 控制骨")
            if not isinstance(offsets, dict) or not offsets.keys() <= rest_offsets.keys():
                raise ValueError("姿态引导 offsets 仅支持头、肩、髋关节的局部偏移")
            root = Vector(_values(row.get("root"), 3, "root"))
            basis = _rotation(row.get("rotation"), "rotation")
            world = {name: _rotation(value, name) for name, value in bones.items()}
            relative = {name: world.get(self.parents.get(name), basis).inverted() @ world[name]
                        for name in expected}
            positions = {name: Vector(_values(offsets[name], 3, name)) if name in offsets else rest
                         for name, rest in rest_offsets.items()}
            self.frames.append(frame)
            self.anchors.append((root, basis, relative, positions))
        self.report = {"source": "manual_pose_guide", "guide_sha256": hashlib.sha256(raw).hexdigest(),
                       "source_range": [self.frames[0], self.frames[-1]], "anchor_frames": self.frames,
                       "interpolation": "linear_root_and_joint_local_slerp",
                       "physical_contacts": "requires_scene_review"}

    def sample(self, frame):
        if not self.frames[0] <= frame <= self.frames[-1]:
            return None
        right = bisect_left(self.frames, frame)
        left = right if self.frames[right] == frame else right - 1
        t = 0.0 if left == right else (frame - self.frames[left]) / (self.frames[right] - self.frames[left])
        p, basis, q, offsets = self.anchors[left]
        p2, basis2, q2, offsets2 = self.anchors[right]
        origin = p.lerp(p2, t)
        basis = basis.slerp(basis2, t)
        positions = {name: origin + basis @ point.lerp(offsets2[name], t) for name, point in offsets.items()}
        positions["torso"] = origin
        local = {name: rot.slerp(q2[name], t) for name, rot in q.items()}
        rotations = {name: basis @ rot for name, rot in local.items() if name not in self.parents}
        for name, parent in self.parents.items():
            rotations[name] = rotations[parent] @ local[name]
        return positions, rotations
