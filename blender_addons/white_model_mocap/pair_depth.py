"""Fit one shot-wide depth offset on the template's X/Z viewing plane."""

import math

import numpy as np
from mathutils import Vector


def _triangles(obj, graph):
    evaluated = obj.evaluated_get(graph)
    mesh = evaluated.to_mesh()
    try:
        mesh.calc_loop_triangles()
        vertices = np.empty(3 * len(mesh.vertices), dtype=np.float32)
        faces = np.empty(3 * len(mesh.loop_triangles), dtype=np.int32)
        mesh.vertices.foreach_get("co", vertices)
        mesh.loop_triangles.foreach_get("vertices", faces)
        transform = np.asarray(evaluated.matrix_world, dtype=float)
        world = vertices.reshape(-1, 3) @ transform[:3, :3].T + transform[:3, 3]
        return world[faces.reshape(-1, 3)]
    finally:
        evaluated.to_mesh_clear()


def _cross(ax, az, bx, bz):
    return ax * bz - az * bx


def _projected_gap(front, back):
    """Max front Y minus back Y at a shared X/Z point of two triangles."""
    ax, ay, az = back[0]
    dx, dy, dz = back[1] - back[0]
    ex, ey, ez = back[2] - back[0]
    area = _cross(dx, dz, ex, ez)
    if abs(area) <= 1e-12:
        # An edge-on back face lacks a single depth at a projected point.
        # Its vertex extrema give a conservative bound for this face pair.
        return front[:, 1].max() - back[:, 1].min()
    winding = 1 if area > 0 else -1
    polygon = list(front)
    for i in range(3):
        x, _, z = back[i - 1]
        sx, _, sz = back[i] - back[i - 1]
        distances = [winding * _cross(sx, sz, p[0] - x, p[2] - z) for p in polygon]
        clipped = []
        for j, p in enumerate(polygon):
            before, after = distances[j - 1], distances[j]
            if (before >= 0) != (after >= 0):
                q = polygon[j - 1]
                clipped.append(q + (p - q) * (before / (before - after)))
            if after >= 0:
                clipped.append(p)
        if not clipped:
            return -math.inf
        polygon = clipped
    # Depth difference is affine on the clipped polygon. Its maximum is at
    # a vertex, including silhouette edge intersections inside both triangles.
    return max(y - (ay + (dy * _cross(x - ax, z - az, ex, ez)
                           + ey * _cross(dx, dz, x - ax, z - az)) / area)
               for x, y, z in polygon)


class _Part:
    def __init__(self, obj, graph):
        self.tris = _triangles(obj, graph)
        if not len(self.tris):
            raise ValueError(f"角色部件没有可评估的三角面：{obj.name}")
        self.low = self.tris.min(axis=1)
        self.high = self.tris.max(axis=1)
        self.minimum = self.low.min(axis=0)
        self.maximum = self.high.max(axis=0)

    def separation(self, back, best):
        for axis in (0, 2):
            if self.maximum[axis] < back.minimum[axis] or back.maximum[axis] < self.minimum[axis]:
                return best
        if self.maximum[1] - back.minimum[1] <= best:
            return best
        bound = self.high[:, None, 1] - back.low[:, 1]
        candidates = (bound > best)
        for axis in (0, 2):
            candidates &= self.high[:, None, axis] >= back.low[:, axis]
            candidates &= back.high[:, axis] >= self.low[:, None, axis]
        a, b = np.where(candidates)
        # Work from the largest upper bound so most exact triangle clips can
        # be skipped once another pose or face has set the shot's separation.
        upper = bound[a, b]
        for i in np.argsort(upper)[::-1]:
            if upper[i] <= best:
                break
            best = max(best, _projected_gap(self.tris[a[i]], back.tris[b[i]]))
        return best


def validate_depth(depth, identities):
    if depth is None:
        return
    if not isinstance(depth, dict) or set(depth) - {"front", "clearance"} or depth.get("front") not in identities:
        raise ValueError("depth.front 须指定这个镜头中靠近模板正视机位的角色 ID")
    margin = depth.get("clearance", 0.0)
    if type(margin) not in (int, float) or not math.isfinite(margin) or margin < 0:
        raise ValueError("depth.clearance 须为有限的非负 Blender 单位数值")


def apply_depth(context, rigs, first, last, depth):
    """Apply an explicitly ordered, constant separation after ground and pose edits."""
    if depth is None:
        return {"status": "unchanged", "reason": "no_depth_order"}
    identities = [rig["production_identity"] for rig in rigs]
    validate_depth(depth, identities)
    front_index = identities.index(depth["front"])
    ordered = [rigs[front_index], rigs[1 - front_index]]
    objects = [[obj for obj in context.scene.objects if obj.type == "MESH" and not obj.hide_render
                and (obj.parent == rig or obj.find_armature() == rig)] for rig in ordered]
    if not all(objects):
        raise ValueError("双人纵深校准需要每个人的可见白模网格")
    scene = context.scene
    saved_frame = (scene.frame_current, scene.frame_subframe)
    clearance = depth.get("clearance", 0.0)
    # Geometry with sufficient separation needs no further offset.
    margin = clearance + 1e-5  # Keep tangent faces distinct after float32 key storage.
    best = -margin
    local_offsets = []
    try:
        for index in range(first, last + 1):
            scene.frame_set(index + 1)
            graph = context.evaluated_depsgraph_get()
            fronts, backs = [[_Part(obj, graph) for obj in group] for group in objects]
            for a in fronts:
                for b in backs:
                    best = a.separation(b, best)
            # Preserve existing depth keys, X/Z root paths and any parent-space
            # orientation. Snapshot all keys before writing animation channels.
            locations = []
            for rig in ordered:
                direction = Vector((0, 1, 0))
                if rig.parent:
                    parent = rig.parent.matrix_world @ rig.matrix_parent_inverse
                    direction = parent.to_3x3().inverted() @ direction
                locations.append((rig.location.copy(), direction))
            local_offsets.append(locations)
        shift = max(0.0, float(best + margin))
        if shift > 1e-7:
            for frame, locations in enumerate(local_offsets, first + 1):
                for rig, (location, direction), sign in zip(ordered, locations, (-1, 1), strict=True):
                    rig.location = location + direction * (sign * 0.5 * shift)
                    for axis, amount in enumerate(direction):
                        if abs(amount) > 1e-9:
                            rig.keyframe_insert(data_path="location", index=axis, frame=frame,
                                                group="Source depth order")
        return {"status": "applied", "method": "constant_template_depth_from_projected_meshes",
                "front": identities[front_index], "back": identities[1 - front_index],
                "source_range": [first, last], "added_separation": shift,
                "clearance": clearance, "view_direction": "+Y"}
    finally:
        scene.frame_set(saved_frame[0], subframe=saved_frame[1])
