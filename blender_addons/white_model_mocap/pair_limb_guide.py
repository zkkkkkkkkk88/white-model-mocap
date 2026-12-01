"""Shot-local projected limb observations with an explicit depth branch."""

from bisect import bisect_right
import math

from mathutils import Matrix, Quaternion, Vector
from mathutils.bvhtree import BVHTree
import numpy as np

from .joint_limits import flex_axis


CHAINS = {
    f"{label}.{side}": (f"{upper}_fk.{side}", f"{lower}_fk.{side}")
    for label, upper, lower in (("arm", "upper_arm", "forearm"), ("leg", "thigh", "shin"))
    for side in ("L", "R")
}


def _number(v):
    return type(v) in (int, float) and math.isfinite(v)


def validate_limbs(limbs, identities, first, last):
    if not isinstance(limbs, dict) or not limbs or not set(limbs) <= set(identities):
        raise ValueError("局部肢体轨道需要镜头内的角色 ID")
    for tracks in limbs.values():
        if not isinstance(tracks, list) or not tracks:
            raise ValueError("角色的肢体轨道须为非空列表")
        intervals = {}
        for track in tracks:
            if (
                not isinstance(track, dict)
                or not isinstance(track.get("chain"), str)
                or track["chain"] not in CHAINS
            ):
                raise ValueError("请选择 arm.L、arm.R、leg.L 或 leg.R")
            if (
                not all(_number(track.get(k)) for k in ("camera_yaw", "camera_down", "pixels_per_unit"))
                or not -89 < track["camera_down"] < 89
                or track["pixels_per_unit"] <= 0
            ):
                raise ValueError("局部轨道须指定有效的相机角度和参考像素比例")
            keys = track.get("keys")
            if not isinstance(keys, list) or len(keys) < 2:
                raise ValueError("局部肢体轨道至少需要两个观测帧")
            previous = first - 1
            for key in keys:
                if (
                    not isinstance(key, dict)
                    or type(key.get("frame")) is not int
                    or not previous < key["frame"] <= last
                ):
                    raise ValueError("肢体观测帧须在镜头内严格递增")
                previous = key["frame"]
                points, signs = key.get("points"), key.get("depth_signs")
                if "projected_root" in key:
                    root = key["projected_root"]
                    if not isinstance(root, list) or len(root) != 2 or not all(map(_number, root)):
                        raise ValueError("模型同帧肩位或髋位须为两个投影像素坐标")
                if (
                    not isinstance(points, list)
                    or len(points) != 3
                    or any(not isinstance(p, list) or len(p) != 2 or not all(map(_number, p)) for p in points)
                    or any(math.dist(a, b) < 1 for a, b in zip(points, points[1:]))
                ):
                    raise ValueError("请给出三个不同关节在源片上的有效像素坐标")
                if (
                    not isinstance(signs, list)
                    or len(signs) != 2
                    or any(type(s) is not int or s not in (-1, 1) for s in signs)
                ):
                    raise ValueError("每段骨骼的深度方向须明确填写 -1 或 +1")
            a, b = keys[0]["frame"], keys[-1]["frame"]
            for name, room in (("fade_in", a - first), ("fade_out", last - b)):
                v = track.get(name, 0)
                if type(v) is not int or not 0 <= v <= room:
                    raise ValueError("局部动作渐变帧必须在镜头内")
            span = (a - track.get("fade_in", 0), b + track.get("fade_out", 0))
            occupied = intervals.setdefault(track["chain"], [])
            if any(span[0] <= hi and lo <= span[1] for lo, hi in occupied):
                raise ValueError("同一肢体的轨道及过渡不可重叠")
            occupied.append(span)
    return limbs


def _fit_projection(root, middle, end, l1, l2):
    """Closest measured elbow/knee in the intersection of the two projected reach disks."""

    def cap(point, center, radius):
        delta = point - center
        return point if delta.length <= radius else center + delta.normalized() * radius

    end = cap(end, root, l1 + l2)
    for joint in (cap(middle, root, l1), cap(middle, end, l2)):
        if (joint - root).length <= l1 + 1e-5 and (joint - end).length <= l2 + 1e-5:
            return root, joint, end
    delta = end - root
    distance = delta.length
    if distance < 1e-5:
        return root, cap(middle, root, min(l1, l2)), end
    axis = delta / distance
    along = (l1 * l1 - l2 * l2 + distance * distance) / (2 * distance)
    center = root + axis * along
    cross = Vector((-axis.y, axis.x)) * math.sqrt(max(0.0, l1 * l1 - along * along))
    best = min((center + cross, center - cross), key=lambda p: (p - middle).length_squared)
    return root, best, end


def _directions(track, key, lengths):
    yaw, down = map(math.radians, (track["camera_yaw"], track["camera_down"]))
    right = Vector((math.cos(yaw), math.sin(yaw), 0))
    into = Vector((-math.sin(yaw) * math.cos(down), math.cos(yaw) * math.cos(down), -math.sin(down)))
    up = right.cross(into).normalized()
    points = key["points"]
    if "projected_root" in key:
        points = _fit_projection(
            Vector(key["projected_root"]),
            Vector(points[1]),
            Vector(points[2]),
            *(n * track["pixels_per_unit"] for n in lengths),
        )
    dirs = []
    for a, b, length, sign in zip(points, points[1:], lengths, key["depth_signs"]):
        dx = (b[0] - a[0]) / (length * track["pixels_per_unit"])
        dy = (a[1] - b[1]) / (length * track["pixels_per_unit"])
        size = math.hypot(dx, dy)
        if size > 1:
            dx /= size
            dy /= size
        dirs.append(
            (right * dx + up * dy + into * (sign * math.sqrt(max(0.0, 1 - dx * dx - dy * dy)))).normalized()
        )
    return dirs


def _rotations(upper, lower, dirs, limit):
    a, b = dirs
    axis = Vector((0, 1, 0))
    hinge = flex_axis(upper, lower)
    # Calibrate the positive flexion plane to the two drawn segments. The
    # same anatomical bones stay connected even when the depth sign changes.
    normal = a.cross(b)
    rotation = (upper @ axis).rotation_difference(a) @ upper
    if normal.length > 0.025:
        bend = (b - a * a.dot(b)).normalized()
        before = rotation @ hinge
        twist = math.atan2(a.dot(before.cross(bend)), before.dot(bend))
        rotation = Quaternion(a, twist) @ rotation
    flex = min(limit, a.angle(b))
    distal = rotation @ (axis * math.cos(flex) + hinge * math.sin(flex))
    reference = rotation @ upper.inverted() @ lower
    return rotation, (reference @ axis).rotation_difference(distal) @ reference


def _apply(context, rig, track):
    bones = [rig.pose.bones[n] for n in CHAINS[track["chain"]]]
    rest = [(rig.matrix_world @ b.bone.matrix_local).to_quaternion() for b in bones]
    lengths = [(rig.matrix_world.to_3x3() @ (b.tail - b.head)).length for b in bones]
    limit = math.radians(145 if track["chain"].startswith("leg") else 150)
    keys = track["keys"]
    frames = [k["frame"] for k in keys]
    rotations = [_rotations(*rest, _directions(track, k, lengths), limit) for k in keys]
    first, last = frames[0], frames[-1]
    start = first - track.get("fade_in", 0)
    end = last + track.get("fade_out", 0)
    previous = {}
    for n in range(start, end + 1):
        context.scene.frame_set(n + 1)
        i = max(0, min(len(frames) - 2, bisect_right(frames, n) - 1))
        t = min(1, max(0, (n - frames[i]) / (frames[i + 1] - frames[i])))
        weight = (n - start) / (first - start) if n < first else (end - n) / (end - last) if n > last else 1.0
        weight = weight * weight * (3 - 2 * weight)
        if weight == 0:
            continue
        original = [(rig.matrix_world @ b.matrix).to_quaternion() for b in bones]
        for k, bone in enumerate(bones):
            target = rotations[i][k].slerp(rotations[i + 1][k], t)
            rot = rig.matrix_world.to_quaternion().inverted() @ original[k].slerp(target, weight)
            bone.matrix = Matrix.LocRotScale(bone.head.copy(), rot, bone.matrix.to_scale())
            if k in previous and previous[k].dot(bone.rotation_quaternion) < 0:
                bone.rotation_quaternion.negate()
            previous[k] = bone.rotation_quaternion.copy()
            bone.keyframe_insert("rotation_quaternion", frame=n + 1, group=bone.name)
            context.view_layer.update()
    return {
        "chain": track["chain"],
        "source_range": [start, end],
        "keyframes": frames,
        "input": "source_pixel_landmarks_with_inferred_depth_signs",
    }


def _clear_arm(context, rig, track):
    """Select continuous, collision-free shoulder turns on the actual guided arm."""
    from rig_library import PARTS

    side = track["chain"][-1]
    arm = [f"{p}.{side}" for p in ("upper_arm", "forearm")]
    bones = [rig.pose.bones[n] for n in CHAINS[track["chain"]]]
    objects = {
        part: context.scene.objects[rig["production_identity"] + "_" + name] for part, name in PARTS.items()
    }
    frames = range(
        track["keys"][0]["frame"] - track.get("fade_in", 0),
        track["keys"][-1]["frame"] + track.get("fade_out", 0) + 1,
    )
    # The swivel axis passes through the shoulder and wrist. Pitch/yaw offer
    # a small change in projection if the observed outline runs over the head.
    options = np.array(
        [
            (swivel, pitch, yaw)
            for swivel in (-70, -35, 0, 35, 70)
            for pitch in (-52, -32, -16, 0, 16, 32, 52)
            for yaw in (-40, -20, 0, 20, 40)
        ],
        dtype=float,
    )
    neutral = int(np.flatnonzero(np.all(options == 0, axis=1))[0])
    move_cost = sum(
        weight * (column[:, None] - column[None, :]) ** 2 for weight, column in zip((0.12, 0.45, 0.45), options.T)
    )
    previous = move_cost[neutral].copy()
    yaw = math.radians(track["camera_yaw"])
    right = Vector((math.cos(yaw), math.sin(yaw), 0))
    up = Vector((0, 0, 1))
    rows = []
    links = []
    for n in frames:
        context.scene.frame_set(n + 1)
        graph = context.evaluated_depsgraph_get()
        vertices = {}
        faces = {}
        static = {}
        for part, obj in objects.items():
            evaluated = obj.evaluated_get(graph)
            world_vertices = [evaluated.matrix_world @ vertex.co for vertex in evaluated.data.vertices]
            polygons = [tuple(face.vertices) for face in evaluated.data.polygons]
            if part in arm:
                vertices[part] = np.array(world_vertices)
                faces[part] = polygons
            else:
                static[part] = BVHTree.FromPolygons(world_vertices, polygons)
        matrices = [rig.matrix_world @ bone.matrix for bone in bones]
        shoulder = matrices[0].translation
        axis = (rig.matrix_world @ bones[1].tail - shoulder).normalized()
        if axis.length < 0.5:
            axis = right.copy()
        turns = [
            Quaternion(up, math.radians(y))
            @ Quaternion(right, math.radians(p))
            @ Quaternion(axis, math.radians(s))
            for s, p, y in options
        ]
        costs = []
        for (swivel, pitch, yaw_angle), rotation in zip(options, turns):
            hits = 0
            for part in arm:
                moved = (vertices[part] - np.array(shoulder)) @ np.array(rotation.to_matrix()).T + np.array(
                    shoulder
                )
                tree = BVHTree.FromPolygons(moved.tolist(), faces[part])
                hits += sum(
                    bool(tree.overlap(obstacle))
                    for name, obstacle in static.items()
                    if name != "torso" or part == arm[1]
                )
            costs.append(0.06 * swivel**2 + 0.45 * pitch**2 + 0.45 * yaw_angle**2 + 1e7 * hits)
        change = previous[:, None] + move_cost
        parent = change.argmin(axis=0)
        previous = np.asarray(costs) + change[parent, np.arange(len(options))]
        links.append(parent)
        rows.append((turns, [m.to_quaternion() for m in matrices]))
    best = int(np.argmin(previous + move_cost[neutral]))
    states = []
    for parent in reversed(links):
        states.append(best)
        best = parent[best]
    changed = []
    for n, (turns, original), state in zip(frames, rows, reversed(states)):
        if state == neutral:
            continue
        context.scene.frame_set(n + 1)
        for bone, rotation in zip(bones, original):
            old = bone.rotation_quaternion.copy()
            rot = rig.matrix_world.to_quaternion().inverted() @ turns[state] @ rotation
            bone.matrix = Matrix.LocRotScale(bone.head.copy(), rot, bone.matrix.to_scale())
            if old.dot(bone.rotation_quaternion) < 0:
                bone.rotation_quaternion.negate()
            bone.keyframe_insert("rotation_quaternion", frame=n + 1, group=bone.name)
            context.view_layer.update()
        changed.append(n)
    return changed


def apply_limb_guides(context, rigs, first, last, guidance):
    ids = [r["production_identity"] for r in rigs]
    validate_limbs(guidance, ids, first, last)
    reports = {}
    for rig in rigs:
        name = rig["production_identity"]
        if name in guidance:
            tracks = [_apply(context, rig, t) for t in guidance[name]]
            for item, track in zip(tracks, guidance[name]):
                if track["chain"].startswith("arm."):
                    item["clearance_adjusted_frames"] = _clear_arm(context, rig, track)
            reports[name] = {"tracks": tracks}
    return reports
