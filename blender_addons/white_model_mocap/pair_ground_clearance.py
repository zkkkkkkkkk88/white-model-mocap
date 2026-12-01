"""Separate grounded leg blocks by adjusting hip heading without changing support height."""

from itertools import groupby, product
import math

import numpy as np
from mathutils import Matrix, Quaternion, Vector


_ANGLES = np.arange(-65, 66, 5, dtype=float)
_RADIANS = np.deg2rad(_ANGLES)
_ROT = np.stack(
    [
        np.array(((np.cos(a), -np.sin(a), 0), (np.sin(a), np.cos(a), 0), (0, 0, 1)))
        for a in _RADIANS
    ]
)


def _box(obj, graph):
    ev = obj.evaluated_get(graph)
    points = np.asarray([tuple(ev.matrix_world @ v.co) for v in ev.data.vertices])
    # Template limbs have rectangular faces; use two orthogonal face normals
    # to retain the exact orientation even for a square cross section.
    axes = []
    for face in sorted(ev.data.polygons, key=lambda p: -p.area):
        n = ev.matrix_world.to_3x3().inverted().transposed() @ face.normal
        n.normalize()
        if n.length > 0.5 and (not axes or abs(n.dot(Vector(axes[0]))) < 0.002):
            axes.append(np.array(n))
            if len(axes) == 2:
                break
    if len(axes) == 2:
        a, b = axes
        c = np.cross(a, b)
        c /= np.linalg.norm(c)
        axes = np.array([a, np.cross(c, a), c])
    else:
        axes = np.eye(3)
    local = points @ axes.T
    lo, hi = local.min(axis=0), local.max(axis=0)
    return ((lo + hi) * 0.5) @ axes, axes, (hi - lo) * 0.5


def _trim_at_hip(box, hip, knee):
    center, axes, radii = box
    delta = knee - hip
    axis = np.argmax(np.abs(axes @ delta))
    unit = np.sign(axes[axis] @ delta) * axes[axis]
    # Template hip sockets lie inside the square torso. Rank collisions of
    # its distal thigh/knee region; the proximal joint is shared by design.
    trim = 0.65 * radii[axis]
    radii = radii.copy()
    radii[axis] -= trim
    return center + trim * unit, axes, radii


def _rotated(box, pivot, rotations=_ROT):
    center, axes, radii = box
    return (
        pivot + rotations @ (center - pivot),
        axes @ rotations.transpose(0, 2, 1),
        radii,
    )


def _penetration(a, b):
    """Signed minimum separating-axis overlap for every pair of candidate boxes."""
    ac, ax, ar = a
    bc, bx, br = b
    ax = ax[:, None]
    bx = bx[None, :]
    delta = bc[None, :] - ac[:, None]
    cos = ax @ np.swapaxes(bx, -1, -2)
    abs_cos = np.abs(cos)
    local = np.einsum("...ij,...j->...i", ax, delta)
    other = np.einsum("...ij,...j->...i", bx, delta)
    minimum = np.minimum(
        np.min(ar + abs_cos @ br - np.abs(local), axis=-1),
        np.min(br + np.swapaxes(abs_cos, -1, -2) @ ar - np.abs(other), axis=-1),
    )
    for i in range(3):
        k, l = (i + 1) % 3, (i + 2) % 3
        for j in range(3):
            m, n = (j + 1) % 3, (j + 2) % 3
            length = np.sqrt(np.maximum(0, 1 - cos[..., i, j] ** 2))
            overlap = (
                ar[k] * abs_cos[..., l, j]
                + ar[l] * abs_cos[..., k, j]
                + br[m] * abs_cos[..., i, n]
                + br[n] * abs_cos[..., i, m]
                - np.abs(
                    local[..., l] * cos[..., k, j] - local[..., k] * cos[..., l, j]
                )
            )
            normalized = np.divide(
                overlap,
                length,
                out=np.full_like(overlap, np.inf),
                where=length > 0.0001,
            )
            minimum = np.minimum(minimum, normalized)
    # A small margin also protects faces meeting along an edge under rounding.
    return np.maximum(0, minimum + 0.001)


def _costs(context, rig, meshes):
    boxes = {k: _box(v, context.evaluated_depsgraph_get()) for k, v in meshes.items()}
    obstacles = {
        k: (pos[None, :], ax[None, :], r)
        for k, (pos, ax, r) in boxes.items()
        if k in ("torso", "head")
    }
    legs, penalties = [], []
    for side in ("L", "R"):
        bone = rig.pose.bones["thigh_fk." + side]
        hip, knee = (
            np.array(rig.matrix_world @ point) for point in (bone.head, bone.tail)
        )
        thigh = boxes["thigh." + side]
        upper = _rotated(thigh, hip)
        trimmed = _rotated(_trim_at_hip(thigh, hip, knee), hip)
        lower = _rotated(boxes["shin." + side], hip)
        leg_cost = np.zeros(len(_ANGLES))
        for key, static in obstacles.items():
            for moved in ((trimmed if key == "torso" else upper), lower):
                gap = _penetration(moved, static)[:, 0]
                leg_cost += gap**2
        legs.append((upper, lower))
        penalties.append(leg_cost)
    combined = penalties[0][:, None] + penalties[1]
    for a in legs[0]:
        for b in legs[1]:
            combined += _penetration(a, b) ** 2
    return combined * 5e8 + 0.10 * (_ANGLES[:, None] ** 2 + _ANGLES**2)


def _headings(costs, continues_after):
    """Choose a continuous pair of headings over the whole adjusted interval."""
    change = (_ANGLES[:, None] - _ANGLES) ** 2
    previous = change[len(_ANGLES) // 2][:, None] + change[len(_ANGLES) // 2]
    links = []
    for cost in costs:
        left_cost = previous[:, :, None] + change[:, None, :]
        left = np.argmin(left_cost, axis=0)
        right_cost = np.min(left_cost, axis=0)[:, :, None] + change[:, None, :]
        right = np.argmin(right_cost, axis=0)
        previous = cost + np.min(right_cost, axis=0)
        links.append((left, right))
    if continues_after:
        previous += change[:, len(_ANGLES) // 2, None] + change[:, len(_ANGLES) // 2]
    i, j = np.unravel_index(np.argmin(previous), previous.shape)
    out = []
    for left, right in reversed(links):
        out.append((_ANGLES[i], _ANGLES[j]))
        old_j = right[i, j]
        i, j = left[old_j, i], old_j
    return out[::-1]


_ARM_DIRECTIONS = [
    np.array(axis) / np.linalg.norm(axis)
    for axis in product((-1, 0, 1), repeat=3)
    if any(axis)
]
_ARM_ANGLES = np.array(
    [[0.0, 0.0, 0.0]]
    + [axis * angle for angle in range(5, 66, 5) for axis in _ARM_DIRECTIONS]
)


def _arm_costs(context, rig, meshes, side):
    graph = context.evaluated_depsgraph_get()
    boxes = {k: _box(v, graph) for k, v in meshes.items()}
    neutral = np.flatnonzero(np.all(_ARM_ANGLES == 0, axis=1))[0]
    upper_bone = rig.pose.bones["upper_arm_fk." + side]
    pivot = rig.matrix_world @ upper_bone.head
    elbow = rig.matrix_world @ upper_bone.tail
    rotations = [Quaternion()] + [
        Quaternion(Vector(v).normalized(), math.radians(np.linalg.norm(v)))
        for v in _ARM_ANGLES[1:]
    ]
    matrices = np.array([q.to_matrix() for q in rotations])
    arms = [
        _rotated(boxes[k + side], np.array(pivot), matrices)
        for k in ("upper_arm.", "forearm.")
    ]
    distal_upper = _rotated(
        _trim_at_hip(boxes["upper_arm." + side], np.array(pivot), np.array(elbow)),
        np.array(pivot),
        matrices,
    )
    penalty = np.zeros(len(rotations))
    zmin = np.full(len(rotations), np.inf)
    for pos, ax, radii in arms:
        zmin = np.minimum(zmin, pos[:, 2] - np.abs(ax[:, :, 2]) @ radii)
    floor = min(pos[2] - np.abs(ax[:, 2]) @ rad for pos, ax, rad in boxes.values())
    penalty += np.maximum(0, floor - zmin) ** 2
    if zmin[neutral] - floor < 0.01:
        penalty += (zmin - zmin[neutral]) ** 2
    for key, (pos, ax, radii) in boxes.items():
        if key in ("upper_arm." + side, "forearm." + side):
            continue
        for moved in ((distal_upper if key == "torso" else arms[0]), arms[1]):
            gap = _penetration(moved, (pos[None, :], ax[None, :], radii))[:, 0]
            if not key.startswith(("thigh.", "shin.")):
                gap = np.maximum(0, gap - gap[neutral])
            penalty += gap**2
    directions = []
    for part in ("upper_arm_fk.", "forearm_fk."):
        bone = rig.pose.bones[part + side]
        axis = rig.matrix_world.to_3x3() @ (bone.tail - bone.head)
        directions.append(matrices @ np.array(axis.normalized()))
    return penalty * 5e8 + 0.14 * (_ARM_ANGLES**2).sum(axis=1), rotations, directions


def _turn(context, rig, side, world_rotation, chain):
    world = rig.matrix_world.to_quaternion()
    delta = world.inverted() @ world_rotation @ world
    bones = [rig.pose.bones[p + side] for p in chain]
    rotations = [b.matrix.to_quaternion() for b in bones]
    for bone, rotation in zip(bones, rotations):
        old = bone.rotation_quaternion.copy()
        bone.matrix = Matrix.LocRotScale(
            bone.head.copy(), delta @ rotation, bone.matrix.to_scale()
        )
        if old.dot(bone.rotation_quaternion) < 0:
            bone.rotation_quaternion.negate()
        bone.keyframe_insert(
            "rotation_quaternion", frame=context.scene.frame_current, group=bone.name
        )
        context.view_layer.update()


def clear_grounded_legs(context, rig, meshes, first, last, active_frames):
    frames = sorted(set(active_frames))
    if any(not first <= f <= last for f in frames):
        raise ValueError("地面腿部净距校正帧须位于镜头内")
    adjusted = []
    saved = (context.scene.frame_current, context.scene.frame_subframe)
    try:
        for _, run in groupby(enumerate(frames), lambda item: item[1] - item[0]):
            block = [n for i, n in run]
            costs = []
            for n in block:
                context.scene.frame_set(n + 1)
                costs.append(_costs(context, rig, meshes))
            for n, (left, right) in zip(block, _headings(costs, block[-1] < last)):
                if left or right:
                    context.scene.frame_set(n + 1)
                    for side, angle in (("L", left), ("R", right)):
                        if angle:
                            _turn(
                                context,
                                rig,
                                side,
                                Quaternion(Vector((0, 0, 1)), math.radians(angle)),
                                ("thigh_fk.", "shin_fk."),
                            )
                    adjusted.append(
                        {
                            "frame": n,
                            "chain": "legs",
                            "left_deg": float(left),
                            "right_deg": float(right),
                        }
                    )
            # Lateral shoulder lift separates a folded arm from a raised knee
            # when turning the leg alone would cause an abrupt change of heading.
            for side in ("L", "R"):
                steps = ((_ARM_ANGLES[:, None] - _ARM_ANGLES) ** 2).sum(axis=2)
                neutral = np.flatnonzero(np.all(_ARM_ANGLES == 0, axis=1))[0]
                previous = steps[neutral].astype(float)
                links, rotations = [], []
                prior_directions = None
                for n in block:
                    context.scene.frame_set(n + 1)
                    cost, quats, directions = _arm_costs(context, rig, meshes, side)
                    total = previous[:, None] + steps
                    if prior_directions is not None:
                        # When the capture arm already moves quickly, a departing
                        # clearance offset can amplify the same gesture. Measure the
                        # evaluated upper/forearm directions, not just offset angles.
                        for before, after in zip(prior_directions, directions):
                            turns = np.degrees(np.arccos(np.clip(before @ after.T, -1, 1)))
                            excess = np.maximum(0.0, turns - turns[neutral, neutral])
                            total += 12.0 * excess**2
                    prior_directions = directions
                    previous = cost + np.min(total, axis=0)
                    links.append(np.argmin(total, axis=0))
                    rotations.append(quats)
                index = np.argmin(
                    previous + (steps[neutral] if block[-1] < last else 0)
                )
                route = []
                for link in reversed(links):
                    route.append(index)
                    index = link[index]
                for n, idx, quat in zip(block, reversed(route), rotations):
                    if idx != neutral:
                        context.scene.frame_set(n + 1)
                        _turn(
                            context,
                            rig,
                            side,
                            quat[idx],
                            ("upper_arm_fk.", "forearm_fk."),
                        )
                        adjusted.append(
                            {
                                "frame": n,
                                "chain": "arm." + side,
                                "world_rotation_vector_deg": _ARM_ANGLES[idx].tolist(),
                            }
                        )
    finally:
        context.scene.frame_set(saved[0], subframe=saved[1])
    return {"method": "ground_preserving_hip_heading", "adjustments": adjusted}
