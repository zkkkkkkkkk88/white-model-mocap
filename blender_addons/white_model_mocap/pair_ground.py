"""Stage calibrated support on a horizontal plane using the evaluated template meshes."""

from bisect import bisect_left
from itertools import groupby
import math

import numpy as np
from mathutils import Matrix, Quaternion, Vector
from .joint_limits import flex_axis


def _heights(coords):
    return {part: float(points[:, 2].min()) for part, points in coords.items()}


def _vertices(meshes, graph):
    result = {}
    for part, mesh in meshes.items():
        obj = mesh.evaluated_get(graph)
        result[part] = np.array([tuple(obj.matrix_world @ v.co) for v in obj.data.vertices])
    return result


def _seat(coords, rig):
    lowest = float(coords["torso"][:, 2].min())
    for side in ("L", "R"):
        thigh = rig.pose.bones["thigh_fk." + side]
        hip = np.array(rig.matrix_world @ thigh.head)
        knee = np.array(rig.matrix_world @ thigh.tail)
        axis = knee - hip
        points = coords["thigh." + side]
        along = (points - hip) @ axis / (axis @ axis)
        # The proximal cap is attached at the hip. A hanging knee cannot
        # substitute for the seated contact, even when it is the lowest point.
        proximal = along <= along.min() + 0.10
        lowest = min(lowest, float(points[proximal, 2].min()))
    return lowest


def _ranges(frames):
    ranges = []
    for _, group in groupby(enumerate(frames), lambda item: item[1] - item[0]):
        values = [n for _, n in group]
        ranges.append([values[0], values[-1]])
    return ranges


def _support_schedule(rows, first, last, names):
    support = [None] * (last - first + 1)
    approaches = {}
    if not isinstance(rows, list):
        raise ValueError("地面支撑区间必须是列表")
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("frames"), list) or len(row["frames"]) != 2:
            raise ValueError("地面支撑区间必须包含起止源帧")
        a, b = row["frames"]
        parts = row.get("parts")
        approach = row.get("approach", 0)
        if (
            type(a) is not int
            or type(b) is not int
            or not first <= a <= b <= last
            or not isinstance(parts, list)
            or not parts
            or any(not isinstance(p, str) or p not in names | {"seat"} for p in parts)
            or type(approach) is not int
            or not 0 <= approach <= a - first
        ):
            raise ValueError("地面支撑需给出镜头内的帧区间、有效部件及过渡帧数")
        if any(support[n - first] is not None for n in range(a, b + 1)):
            raise ValueError("同一角色的地面支撑区间发生重叠")
        for n in range(a, b + 1):
            support[n - first] = parts
        for n in range(a - approach, a):
            if n - first in approaches:
                raise ValueError("同一角色的地面支撑过渡发生重叠")
            t = (n - a + approach + 1) / (approach + 1)
            approaches[n - first] = (parts, t * t * (3 - 2 * t))
    return support, approaches


def _fill(values):
    anchors = [i for i, v in enumerate(values) if v is not None]
    if not anchors:
        return [0.0] * len(values)
    output = list(values)
    for i, v in enumerate(output):
        if v is None:
            j = bisect_left(anchors, i)
            a, b = anchors[max(0, j - 1)], anchors[min(len(anchors) - 1, j)]
            t = (i - a) / (b - a) if a != b else 0.0
            output[i] = values[a] + (values[b] - values[a]) * t
    return output


def _rotation_heights(points, axis, angles):
    """Z component under all rotations about the calibrated hinge axis."""
    parallel = (points @ axis) * axis[2]
    return (
        parallel
        + np.cos(angles[:, None]) * (points[:, 2] - parallel)
        + np.sin(angles[:, None]) * np.cross(axis, points)[:, 2]
    )


def _leg_clearance(context, rig, side, coords, threshold, previous):
    upper, lower = (rig.pose.bones[f"{name}_fk.{side}"] for name in ("thigh", "shin"))
    thigh, shin = (coords[f"{name}.{side}"] for name in ("thigh", "shin"))
    if min(thigh[:, 2].min(), shin[:, 2].min()) >= threshold - 1e-6:
        return (0.0, 0.0)
    world = rig.matrix_world
    hip, knee, end = [np.array(world @ point) for point in (upper.head, upper.tail, lower.tail)]
    q = [(world @ bone.matrix).to_quaternion() for bone in (upper, lower)]
    rest = [bone.bone.matrix_local.to_quaternion() for bone in (upper, lower)]
    direction = (knee - hip) / np.linalg.norm(knee - hip)
    normal = np.cross(direction, np.array(q[0] @ flex_axis(*rest)))
    normal /= np.linalg.norm(normal)
    distal = (end - knee) / np.linalg.norm(end - knee)
    along_shin = (shin - knee) @ distal
    foot_cap = along_shin >= along_shin.max() - 0.10 * np.linalg.norm(end - knee)
    flex = math.degrees(math.atan2(np.cross(direction, distal) @ normal, direction @ distal))
    leg_length = np.linalg.norm(knee - hip) + np.linalg.norm(end - knee)
    # An ankle predicted deep below the plane cannot be kept vertically
    # beneath the hip in a seated pose without folding the knee into the
    # torso. Make room in the calibrated forward flexion plane, proportional
    # to the part of the chain that the floor actually intercepts.
    forward = -np.array(q[0] @ flex_axis(*rest))[:2]
    target_xy = end[:2].copy()
    if np.linalg.norm(forward) > 0.15:
        forward /= np.linalg.norm(forward)
        penetration = max(0.0, threshold - min(thigh[:, 2].min(), shin[:, 2].min()))
        extension = min(0.62 * leg_length, 0.90 * penetration)
        weight = min(1.0, max(0.0, (105 - flex) / 45))
        target_xy += forward * weight * max(0.0, extension - np.dot(target_xy - hip[:2], forward))

    def score(hips, knees):
        h, k = np.meshgrid(np.unique(hips), np.unique(knees), indexing="ij")
        h, k = h.ravel(), k.ravel()
        a, b = np.radians(h), np.radians(h + k)
        upper_z = hip[2] + _rotation_heights(thigh - hip, normal, a).min(axis=1)
        knee_z = hip[2] + _rotation_heights((knee - hip)[None], normal, a)[:, 0]
        shin_offsets = _rotation_heights(shin - knee, normal, b)
        lower_z = knee_z + shin_offsets.min(axis=1)
        gap = (np.minimum(upper_z, lower_z) - threshold) / leg_length
        sole_gap = (knee_z + shin_offsets[:, foot_cap].min(axis=1) - threshold) / leg_length

        # Penalize moving the ankle far from its observed horizontal position.
        # The same local hinge can place the thigh on the floor while the
        # whole lower leg points upward; that configuration loses foot contact.
        def rotate(delta, angle):
            parallel = normal * np.dot(delta, normal)
            return (
                parallel
                + np.cos(angle[:, None]) * (delta - parallel)
                + np.sin(angle[:, None]) * np.cross(normal, delta)
            )

        ankle = hip + rotate(knee - hip, a) + rotate(end - knee, b)
        horizontal_error = np.linalg.norm(ankle[:, :2] - target_xy, axis=1) / leg_length
        # Preserve the original rotations when they fit, then prefer floor
        # contact and continuity. No bone can stretch or reverse its hinge.
        cost = (np.maximum(-gap, 0) * 18000) ** 2 + (h * h + 0.40 * k * k)
        cost += 0.55 * ((h - previous[0]) ** 2 + (k - previous[1]) ** 2)
        cost += (np.maximum(sole_gap, 0) * 1300) ** 2 + (horizontal_error * 245) ** 2
        # A planted distal cap should stay below the knee as the hip lowers.
        # This discourages flipping between knee-down and ankle-down solutions
        # near full flexion when the source ankle is inside the support plane.
        knee_below_foot = (ankle[:, 2] - knee_z + 0.35 * np.linalg.norm(end - knee)) / leg_length
        cost += (np.maximum(knee_below_foot, 0) * 650) ** 2
        best = np.argmin(cost)
        return float(h[best]), float(k[best])

    kmin, kmax = -max(0.0, flex), max(0.0, 146.0 - flex)
    h, k = score(np.r_[np.arange(-138, 19, 6), 0], np.r_[np.arange(kmin, kmax, 6), kmax, 0])
    h, k = score(np.clip(np.arange(h - 6, h + 7), -138, 18), np.clip(np.arange(k - 6, k + 7), kmin, kmax))
    for bone, base, degrees in ((upper, q[0], h), (lower, q[1], h + k)):
        old = bone.rotation_quaternion.copy()
        rotation = world.to_quaternion().inverted() @ Quaternion(Vector(normal), math.radians(degrees)) @ base
        bone.matrix = Matrix.LocRotScale(bone.head.copy(), rotation, bone.matrix.to_scale())
        if bone.rotation_quaternion.dot(old) < 0:
            bone.rotation_quaternion.negate()
        bone.keyframe_insert("rotation_quaternion", frame=context.scene.frame_current, group=bone.name)
        context.view_layer.update()
    return h, k


def _clear_hand(context, rig, side, coords, threshold):
    """Lift only a penetrating arm about the shoulder, preserving elbow flexion."""
    points = np.vstack([coords[f"{part}.{side}"] for part in ("upper_arm", "forearm")])
    if points[:, 2].min() >= threshold:
        return False
    bone = rig.pose.bones["upper_arm_fk." + side]
    shoulder = np.array(rig.matrix_world @ bone.head)
    toward = points[np.argmin(points[:, 2])] - shoulder
    axis = np.cross(toward, [0, 0, 1])
    if np.linalg.norm(axis) < 1e-5:
        axis = np.cross(
            np.array(rig.matrix_world.to_quaternion() @ bone.matrix.to_quaternion() @ Vector((0, 0, 1))), [0, 0, 1]
        )
    if np.linalg.norm(axis) < 1e-5:
        return False
    axis /= np.linalg.norm(axis)
    angles = np.radians(np.arange(0, 71, 0.5))
    clearance = shoulder[2] + _rotation_heights(points - shoulder, axis, angles).min(axis=1)
    ok = np.flatnonzero(clearance >= threshold)
    angle = angles[ok[0] if len(ok) else np.argmax(clearance)]
    delta = (
        rig.matrix_world.to_quaternion().inverted()
        @ Quaternion(Vector(axis), angle)
        @ rig.matrix_world.to_quaternion()
    )
    old = bone.rotation_quaternion.copy()
    bone.matrix = Matrix.LocRotScale(bone.head.copy(), delta @ bone.matrix.to_quaternion(), bone.matrix.to_scale())
    if bone.rotation_quaternion.dot(old) < 0:
        bone.rotation_quaternion.negate()
    bone.keyframe_insert("rotation_quaternion", frame=context.scene.frame_current, group=bone.name)
    context.view_layer.update()
    return True


def _apply_actor(context, rig, first, last, height, rows):
    from rig_library import PARTS

    identity = rig["production_identity"]
    meshes = {part: context.scene.objects[identity + "_" + name] for part, name in PARTS.items()}
    support, approaches = _support_schedule(rows, first, last, set(meshes))
    corrections, locations = [], []
    scene = context.scene
    for i, parts in enumerate(support):
        scene.frame_set(first + i + 1)
        locations.append(rig.location.copy())
        coords = _vertices(meshes, context.evaluated_depsgraph_get())
        heights = _heights(coords)
        heights["seat"] = _seat(coords, rig)
        base = height - min(heights[p] for p in parts) if parts else None
        if i in approaches:
            target, weight = approaches[i]
            end = height - min(heights[p] for p in target)
            base = (base or 0.0) * (1 - weight) + end * weight
        corrections.append(base)
    previous = {"L": (0.0, 0.0), "R": (0.0, 0.0)}
    limited, adjusted, arms_adjusted = [], [], []
    for i, dz in enumerate(_fill(corrections)):
        frame = first + i
        scene.frame_set(frame + 1)
        rig.location = locations[i]
        context.view_layer.update()
        coords = _vertices(meshes, context.evaluated_depsgraph_get())
        parts = support[i]
        seat = parts and "seat" in parts
        guided_leg = seat or i in approaches
        if guided_leg:
            # Resolve below-floor legs using the measured rigid segment
            # surfaces. Re-evaluate the seated contact when the thigh rotates.
            for side in ("L", "R"):
                previous[side] = _leg_clearance(context, rig, side, coords, height - dz, previous[side])
            if any(any(abs(x) > 0.1 for x in angles) for angles in previous.values()):
                adjusted.append(frame)
            coords = _vertices(meshes, context.evaluated_depsgraph_get())
            if seat:
                # The hip contact patch itself rotates with the thigh. Close
                # this small coupling using evaluated geometry, not the
                # pre-solve estimate of the seated root height.
                for _ in range(4):
                    seat_z = _seat(coords, rig)
                    leg_z = min(
                        coords[f"{p}.{side}"][:, 2].min() for side in ("L", "R") for p in ("thigh", "shin")
                    )
                    if leg_z >= seat_z - 0.0005:
                        break
                    for side in ("L", "R"):
                        _leg_clearance(context, rig, side, coords, seat_z, (0.0, 0.0))
                    coords = _vertices(meshes, context.evaluated_depsgraph_get())
                dz = height - _seat(coords, rig)
            arm_changes = [_clear_hand(context, rig, side, coords, height - dz) for side in ("L", "R")]
            if any(arm_changes):
                arms_adjusted.append(frame)
            coords = _vertices(meshes, context.evaluated_depsgraph_get())
        heights = _heights(coords)
        floor_offset = height - min(heights.values())
        if floor_offset > dz + 0.002:
            limited.append(frame)
        dz = max(dz, floor_offset)
        move = Vector((0, 0, dz))
        if rig.parent:
            move = (rig.parent.matrix_world @ rig.matrix_parent_inverse).to_3x3().inverted() @ move
        rig.location = locations[i] + move
        rig.keyframe_insert("location", frame=frame + 1, group="Calibrated ground")
    clearance_review = None
    if adjusted:
        from .pair_ground_clearance import clear_grounded_legs

        clearance_review = clear_grounded_legs(context, rig, meshes, first, last, set(adjusted))

    clearances, residuals = [], []
    for i, parts in enumerate(support):
        frame = first + i
        scene.frame_set(frame + 1)
        final = _vertices(meshes, context.evaluated_depsgraph_get())
        heights = _heights(final)
        residual = height - min(heights.values())
        if residual > 1e-6:
            # Rigify dependencies and evaluated skinning can move a vertex
            # slightly even when the correction was about the world Z axis.
            move = Vector((0, 0, residual))
            if rig.parent:
                move = (rig.parent.matrix_world @ rig.matrix_parent_inverse).to_3x3().inverted() @ move
            rig.location += move
            rig.keyframe_insert("location", frame=frame + 1, group="Calibrated ground")
            context.view_layer.update()
            final = _vertices(meshes, context.evaluated_depsgraph_get())
            heights = _heights(final)
        clearances.append(min(heights.values()) - height)
        heights["seat"] = _seat(final, rig)
        if parts:
            residuals.append((frame, min(heights[p] for p in parts) - height))
    return {
        "height": height,
        "support_intervals": rows,
        "ground_checked_frames": last - first + 1,
        "min_surface_clearance": min(clearances),
        "leg_adjusted_ranges": _ranges(adjusted),
        "arm_adjusted_ranges": _ranges(arms_adjusted),
        "leg_surface_review": clearance_review,
        "floor_limited_ranges": _ranges(limited),
        "max_support_gap": max((gap for _, gap in residuals), default=None),
        "support_gap_ranges_over_0_01": _ranges(n for n, gap in residuals if gap > 0.01),
    }


def apply_ground(context, rigs, first, last, ground):
    """Apply each explicit per-actor support track after image-plane placement."""
    if not isinstance(ground, dict):
        raise ValueError("地面支撑需要 height 和 supports")
    height = ground.get("height")
    supports = ground.get("supports")
    if type(height) not in (int, float) or not math.isfinite(height):
        raise ValueError("地面高度必须是有限的世界 Z 坐标")
    names = {rig["production_identity"] for rig in rigs}
    if not isinstance(supports, dict) or set(supports) != names:
        raise ValueError("请为本次两位角色各声明支撑区间，未确认的角色可填空列表")
    return {
        rig["production_identity"]: _apply_actor(
            context, rig, first, last, height, supports[rig["production_identity"]]
        )
        for rig in rigs
    }
