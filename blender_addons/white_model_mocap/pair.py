"""Bake two independently tracked subjects onto a shared white-model stage."""

from fractions import Fraction
from itertools import combinations
import json
import math
from statistics import median

import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector

from . import motion
from .observations import MIN_CONFIDENCE
from .pair_placement import hip_paths
from .stage_guide import validate_stage_guide


ROLES = ("primary", "secondary", "third", "fourth", "additional")
SHOULDERS = ("upper_arm_fk.L", "upper_arm_fk.R")
UP = Vector((0, 0, 1))


def _clip(capture):
    try:
        first, last = capture["source_range"]
        count = capture["source_frame_count"]
        width, height = capture.get("analysis_size") or capture["source_size"]
        rate = Fraction(capture["fps"])
    except (KeyError, TypeError, ValueError, ZeroDivisionError, OverflowError) as error:
        raise ValueError("双人动捕的源片元数据无效") from error
    if (any(type(item) is not int for item in (first, last, count, width, height))
            or not (0 <= first < last < count and width > 0 and height > 0 and rate > 0)):
        raise ValueError("双人动捕的源片范围、尺寸或帧率无效")
    return first, last, count, width, height, rate


def _torso_centers(samples, aspect):
    """Use the shoulders when visible and the hips as a fallback."""
    centers = {}
    for index, row in enumerate(samples):
        if row is None:
            continue
        if len(row) != 33 or any(len(point) != 6 for point in row):
            raise ValueError("双人动捕的关键点格式无效")
        for left, right in ((11, 12), (23, 24)):
            lx, ly, lc = row[left][3:]
            rx, ry, rc = row[right][3:]
            if (min(lc, rc) >= MIN_CONFIDENCE and 0 <= lx <= 1 and 0 <= rx <= 1
                    and 0 <= ly <= 1 and 0 <= ry <= 1):
                centers[index] = ((lx + rx) / 2, math.hypot(lx - rx, (ly - ry) / aspect))
                break
    return centers


def _opening_layout(capture, clip):
    first, last, _, width, height, rate = clip
    subjects = capture.get("subjects")
    if (not isinstance(subjects, (list, tuple)) or len(subjects) != 2
            or any(not isinstance(subject, dict) for subject in subjects)):
        raise ValueError("双人动捕必须提供两份独立的识别结果")
    observed = []
    for subject in subjects:
        if (_clip(subject) != clip
                or ("source" in capture and subject.get("source") != capture["source"])):
            raise ValueError("两份识别结果必须来自同一源片及帧范围")
        samples = subject.get("samples")
        if not isinstance(samples, list) or len(samples) != last - first + 1:
            raise ValueError("双人动捕的姿态采样帧数不一致")
        try:
            centers = _torso_centers(samples, width / height)
        except TypeError as error:
            raise ValueError("双人动捕的关键点格式无效") from error
        if not centers:
            raise ValueError("有一人缺少可确认的躯干位置")
        observed.append(centers)

    if subjects[0]["samples"] == subjects[1]["samples"]:
        raise ValueError("两份识别结果包含同一条人物姿态轨迹")
    overlap = sorted(observed[0].keys() & observed[1].keys())
    window = max(1, round(float(rate) * 0.25))
    layouts = []
    for centers in observed:
        frames = overlap or sorted(centers)
        frames = [index for index in frames if index < frames[0] + window]
        layouts.append({
            "source_x": median(centers[index][0] for index in frames),
            "source_torso_span": median(centers[index][1] for index in frames),
            "anchor_source_frames": [index + first for index in frames],
        })
    return subjects, layouts, bool(overlap)


def _camera_offsets(scene, rigs, layout):
    camera = scene.camera
    if camera is None or camera.data.type not in {"ORTHO", "PERSP"}:
        return None
    rotation = camera.matrix_world.to_quaternion()
    # The view-plane direction that stays horizontal on the ground preserves the camera depth.
    right = (rotation @ Vector((0, 0, -1))).cross(UP)
    if right.length < 1e-5:
        right = rotation @ Vector((1, 0, 0))
        right.z = 0
    right.normalize()
    offsets = []
    for rig, entry in zip(rigs, layout, strict=True):
        center = (rig.pose.bones[SHOULDERS[0]].head + rig.pose.bones[SHOULDERS[1]].head) / 2
        center = rig.matrix_world @ center
        screen = world_to_camera_view(scene, camera, center)
        delta = world_to_camera_view(scene, camera, center + right).x - screen.x
        if screen.z <= 1e-5 or not math.isfinite(delta) or abs(delta) < 1e-5:
            return None
        offsets.append(right * ((entry["source_x"] - screen.x) / delta))
    return offsets


def _template_offsets(rigs, layout):
    """Keep the pair centered in a camera-less scene using template proportions."""
    span = median(entry["source_torso_span"] for entry in layout)
    shoulder_l, shoulder_r = (rigs[0].data.bones[name].head_local for name in SHOULDERS)
    scale = (shoulder_l - shoulder_r).length / max(span, 0.04)
    center_x = median(entry["source_x"] for entry in layout)
    return [Vector(((entry["source_x"] - center_x) * scale, 0, 0)) for entry in layout]


def _stage_pair(context, rigs, reports, layout, simultaneous):
    scene = context.scene
    scene.frame_set(min(entry["anchor_source_frames"][0] for entry in layout) + 1)
    offsets = _camera_offsets(scene, rigs, layout)
    camera = scene.camera.name if offsets is not None else None
    method = "scene_camera_horizontal" if camera is not None else "template_x_from_torso_span"
    if offsets is None:
        offsets = _template_offsets(rigs, layout)
    for rig, report, entry, offset in zip(rigs, reports, layout, offsets, strict=True):
        rig.location += offset
        report["semantic_role"] = rig["production_role"]
        report["root_translation"] = "static_horizontal_pair_placement"
        report["pair_layout"] = {
            **entry,
            "method": method,
            "camera": camera,
            "simultaneous_anchor": simultaneous,
            "world_offset": list(offset),
            "other_identity": rigs[1 if rig == rigs[0] else 0]["production_identity"],
            "depth": "unchanged_from_template",
            "horizontal_motion": "not_reconstructed",
            "inter_character_contacts": "manual",
        }
        note = bpy.data.texts[report["report_text"]]
        note.clear()
        note.write(json.dumps(report, ensure_ascii=False, indent=2))
    context.view_layer.update()


def _append_frame(ranges, frame):
    if ranges and ranges[-1][1] == frame - 1:
        ranges[-1][1] = frame
    else:
        ranges.append([frame, frame])


def _self_candidates(rig, objects):
    from rig_library import PARTS

    identity = rig["production_identity"]
    parts = {f"{identity}_{name}": part for part, name in PARTS.items()}
    joints = {frozenset(("head", "torso"))}
    for side in ("L", "R"):
        for first, second in (("upper_arm", "forearm"), ("thigh", "shin")):
            joints.add(frozenset(("torso", f"{first}.{side}")))
            joints.add(frozenset((f"{first}.{side}", f"{second}.{side}")))
    return [(a.name, b.name) for a, b in combinations(objects, 2)
            if a.name in parts and b.name in parts and frozenset((parts[a.name], parts[b.name])) not in joints]


def _surface_review(context, rigs, first, last, *, check_self=False):
    """Screen the two staged meshes for intersecting surfaces at each source frame."""
    try:
        from collision_scan import geometry
    except ModuleNotFoundError as error:
        if error.name != "collision_scan":
            raise
        return {"status": "unavailable", "reason": "toolkit_missing_collision_scan"}
    parts = [
        [obj for obj in context.scene.objects if obj.type == "MESH" and not obj.hide_render
         and (obj.parent == rig or obj.find_armature() == rig)]
        for rig in rigs
    ]
    if not all(parts):
        return {"status": "unavailable", "reason": "missing_character_meshes"}
    ranges, pair_counts = [], {}
    internal = [_self_candidates(rig, group) for rig, group in zip(rigs, parts)] if check_self else []
    self_ranges = [{names: [] for names in candidates} for candidates in internal]
    count = 0
    for frame in range(first, last + 1):
        context.scene.frame_set(frame + 1)
        meshes = [{obj.name: geometry(obj)["tree"] for obj in group} for group in parts]
        hits = [(a, b) for a, left in meshes[0].items() for b, right in meshes[1].items() if left.overlap(right)]
        for mesh, by_part in zip(meshes, self_ranges):
            for (a, b), intervals in by_part.items():
                if mesh[a].overlap(mesh[b]):
                    _append_frame(intervals, frame)
        if hits:
            count += 1
            _append_frame(ranges, frame)
            for names in hits:
                pair_counts[names] = pair_counts.get(names, 0) + 1
    report = {
        "status": "checked", "scope": "inter_character_mesh_surfaces_at_source_frames",
        "checked_frames": last - first + 1, "intersecting_frames": count, "source_ranges": ranges,
        "mesh_pairs": [{"objects": list(names), "frames": total} for names, total in sorted(pair_counts.items())],
    }
    if check_self:
        report["non_adjacent_surfaces"] = {
            rig["production_identity"]: [{"objects": list(names), "source_ranges": intervals}
                                         for names, intervals in hits.items() if intervals]
            for rig, hits in zip(rigs, self_ranges)
        }
    return report


def _make_ground(context, rigs, first, last, height):
    """Place a renderable, editable floor under the complete shot."""
    bounds = []
    for frame in range(first + 1, last + 2):
        context.scene.frame_set(frame)
        bounds.extend(tuple(rig.matrix_world @ rig.pose.bones["torso"].head) for rig in rigs)
    # Leave space on each side for limbs, projected shadows and camera framing.
    padding = 4 * max(rig.dimensions.length for rig in rigs)
    left = min(p[0] for p in bounds) - padding
    right = max(p[0] for p in bounds) + padding
    front = min(p[1] for p in bounds) - padding
    back = max(p[1] for p in bounds) + padding
    mesh = bpy.data.meshes.new("白模地面")
    mesh.from_pydata([(left, front, height), (right, front, height),
                      (right, back, height), (left, back, height)], [], [(0, 1, 2, 3)])
    mesh.update()
    floor = bpy.data.objects.new("白模动捕_地面", mesh)
    context.scene.collection.objects.link(floor)
    material = bpy.data.materials.new("白模动捕_浅灰地面")
    material.diffuse_color = (0.52, 0.52, 0.52, 1.0)
    material.roughness = 0.9
    mesh.materials.append(material)
    floor["white_model_mocap_ground"] = True
    return floor.name


def _stage_independent(context, rigs, reports, subjects, clip, stage_guide=None):
    first, last, _, width, height, rate = clip
    scene = context.scene
    scene.frame_set(first + 1)
    hips = ("thigh_fk.L", "thigh_fk.R")
    rest_centers, torso_lengths, shoulder_widths = [], [], []
    for rig in rigs:
        left_hip, right_hip, left_shoulder, right_shoulder = (
            rig.matrix_world @ rig.data.bones[name].head_local for name in hips + SHOULDERS
        )
        center = (left_hip + right_hip) * 0.5
        rest_centers.append(center)
        torso_lengths.append(((left_shoulder + right_shoulder) * 0.5 - center).length)
        shoulder_widths.append((left_shoulder - right_shoulder).length)

    paths, evidence = hip_paths(
        [subject["samples"] for subject in subjects], width / height, rate, first, median(torso_lengths)
    )
    common_center = (rest_centers[0] + rest_centers[1]) * 0.5
    if paths is None:
        # Placing the first valid detections from different timestamps in one
        # world frame manufactured overlaps in the old static fallback.
        lane_half_width = median(shoulder_widths) * 1.5
        for rig, center, lane in zip(rigs, rest_centers, (-lane_half_width, lane_half_width)):
            rig.location.x += common_center.x + lane - center.x
    else:
        for n in range(first, last + 1):
            scene.frame_set(n + 1)
            for index, rig in enumerate(rigs):
                a, b = (rig.pose.bones[name].head for name in hips)
                actual = rig.matrix_world @ ((a + b) * 0.5)
                target_x, target_z = paths[index][n - first]
                delta = Vector(
                    (common_center.x + target_x - actual.x, 0, common_center.z + target_z - actual.z)
                )
                if rig.parent:
                    parent_space = rig.parent.matrix_world @ rig.matrix_parent_inverse
                    delta = parent_space.to_3x3().inverted() @ delta
                # Correct the evaluated hip, which may already move relative to
                # the object inside the baked Action. Preserve the depth axis.
                rig.location += delta
                rig.keyframe_insert(data_path="location", frame=n + 1, group="Source hip translation")

    ground = (stage_guide or {}).get("ground")
    depth = (stage_guide or {}).get("depth")
    limbs = (stage_guide or {}).get("limbs")
    if limbs:
        from .pair_limb_guide import apply_limb_guides
        limb_results = apply_limb_guides(context, rigs, first, last, limbs)
    support_results = {}
    if ground is not None:
        from .pair_ground import apply_ground
        support_results = apply_ground(context, rigs, first, last, ground)
    if depth is not None:
        from .pair_depth import apply_depth
        depth_result = apply_depth(context, rigs, first, last, depth)
    floor = _make_ground(context, rigs, first, last, ground["height"]) if ground is not None else None
    check_self = bool(ground or limbs or (stage_guide or {}).get("facing"))
    surfaces = _surface_review(context, rigs, first, last, check_self=check_self)
    for index, (rig, report) in enumerate(zip(rigs, reports, strict=True)):
        info = {k: v for k, v in evidence.items() if k not in ("gaps", "observed_hip_frames")}
        if paths is not None:
            info.update(
                gaps=evidence["gaps"][index], observed_hip_frames=evidence["observed_hip_frames"][index]
            )
        method = "source_hip_xy_on_template_xz" if paths is not None else "separate_preview_lanes"
        report["semantic_role"] = rig["production_role"]
        report["root_translation"] = method
        report["pair_surface_review"] = surfaces
        for frame_range in surfaces.get("source_ranges", []):
            report["review_ranges"].append({
                "control": "pair", "source_range": frame_range, "treatment": "review",
                "reason": "inter_character_mesh_surfaces_intersect",
            })
        report["pair_layout"] = {
            **info,
            "method": method,
            "other_identity": rigs[1 - index]["production_identity"],
            "depth": "unchanged_from_template",
            "camera_motion": "included_in_image_path" if paths is not None else "unknown",
            "ground_height": "uncalibrated",
            "inter_character_contacts": "manual",
        }
        if stage_guide is not None:
            report["stage_calibration"] = {"guide": stage_guide}
            if limbs and rig["production_identity"] in limb_results:
                report["stage_calibration"]["limbs"] = limb_results[rig["production_identity"]]
            if ground is not None:
                report["stage_calibration"].update(ground=support_results[rig["production_identity"]], floor_object=floor)
                report["pair_layout"]["ground_height"] = ground["height"]
            if depth is not None:
                report["stage_calibration"]["depth"] = depth_result
                report["pair_layout"]["depth"] = depth_result["method"]
        note = bpy.data.texts[report["report_text"]]
        note.clear()
        note.write(json.dumps(report, ensure_ascii=False, indent=2))
    context.view_layer.update()


def bake_pair(context, *, toolkit, capture, identities, roles, sync_timeline, gait_mode="auto", stage_guide=None):
    """Bake two new template rigs, rolling back both if either fails."""
    if (not isinstance(identities, (tuple, list)) or len(identities) != 2
            or any(not isinstance(name, str) or not name.strip() for name in identities)):
        raise ValueError("需要填写两个不同的角色身份")
    identities = tuple(name.strip() for name in identities)
    if identities[0] == identities[1]:
        raise ValueError("需要填写两个不同的角色身份")
    if (not isinstance(roles, (tuple, list)) or len(roles) != 2
            or (roles[0] == roles[1] and roles[0] != "additional") or any(role not in ROLES for role in roles)):
        raise ValueError("双人动捕需按色板选角色，仅第五位起可共用紫色")
    if any(rig.type == "ARMATURE" and (rig.get("production_identity") in identities
                                       or (rig.get("production_role") != "additional" and rig.get("production_role") in roles))
           for rig in bpy.data.objects):
        raise ValueError("已有白模使用了其中一个角色身份或颜色角色")
    if gait_mode not in motion.GAIT_MODES:
        raise ValueError(f"不支持的下肢补全模式 {gait_mode}")

    clip = _clip(capture)
    if stage_guide is not None:
        validate_stage_guide(stage_guide, *clip[:2])
        if capture.get("pair_mode") != "independent":
            raise ValueError("镜头校准需要匹配同一镜头的逐人捕捉")
    facing = (stage_guide or {}).get("facing", {})
    limbs = (stage_guide or {}).get("limbs")
    if limbs:
        from .pair_limb_guide import validate_limbs
        validate_limbs(limbs, identities, *clip[:2])
    if facing:
        from .pair_facing import validate_facing
        if facing.keys() - set(identities):
            raise ValueError("facing 中的角色 ID 与当前双人捕捉不一致")
        for segments in facing.values():
            validate_facing(segments, *clip[:2])
    subjects, layout, simultaneous = _opening_layout(capture, clip)
    scene = context.scene
    frame = scene.frame_current, scene.frame_subframe
    start, end = scene.frame_start, scene.frame_end
    fps, fps_base = scene.render.fps, scene.render.fps_base
    existing = set(bpy.data.user_map())
    try:
        baked = [
            motion.bake(context, toolkit=toolkit,
                        capture={**subject, "facing_guide": facing[identity]} if identity in facing else subject,
                        identity=identity, role=role,
                        sync_timeline=sync_timeline and index == 0, body_view="auto", gait_mode=gait_mode,
                        stabilize_arm_holds=True)
            for index, (subject, identity, role) in enumerate(zip(subjects, identities, roles, strict=True))
        ]
        rigs, reports = zip(*baked, strict=True)
        if capture.get("pair_mode") == "independent":
            _stage_independent(context, rigs, reports, subjects, clip, stage_guide)
        else:
            _stage_pair(context, rigs, reports, layout, simultaneous)
        return rigs, reports
    except BaseException:
        try:
            created = set(bpy.data.user_map()) - existing
            if created:
                bpy.data.batch_remove(ids=created)
        finally:
            scene.render.fps, scene.render.fps_base = fps, fps_base
            scene.frame_start = min(scene.frame_start, start)
            scene.frame_end = end
            scene.frame_start = start
        raise
    finally:
        scene.frame_set(frame[0], subframe=frame[1])
