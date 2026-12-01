"""Preserve corroborated body tilt without inventing limb sides or walking."""

from itertools import groupby
import math

from mathutils import Quaternion, Vector

from .observations import (
    TORSO_POINTS, _is_visible, _screen_point, _torso_rotation, _torso_vector, _world_point,
)
from .stabilize import angle


UP = Vector((0, 0, 1))
LONG_AXIS = Vector((0, 1, 0))
LEG_PARTS = tuple(f"{part}.{side}" for side in ("L", "R") for part in ("thigh", "shin"))
POSTURE_REASONS = {"corroborated_non_upright_torso", "non_upright_orientation_uncertain",
                   "non_upright_incompatible_with_rear_view"}
REVIEW_REASONS = POSTURE_REASONS | {"non_upright_occluded_leg", "tilted_knee_bend_plane_ambiguous",
                                  "observed_tilted_leg_clearance_unresolved"}


def ranges(values, *, part, source_start):
    """Compact source-indexed review reasons without changing frame times."""
    result = []
    for value, indices in groupby(enumerate(values), lambda row: row[1]):
        if value is None:
            continue
        frames = [i + source_start for i, _ in indices]
        treatment, reason = value
        result.append({"control": part, "source_range": [frames[0], frames[-1]],
                       "treatment": treatment, "reason": reason})
    return result


def torso_evidence(sample, size):
    """Recognize a credible non-upright projection and its optional 3D rotation."""
    if sample is None or not size or not all(_is_visible(sample[i], .58) for i in TORSO_POINTS):
        return False, None
    pixels = {i: _screen_point(sample[i], size) for i in TORSO_POINTS}
    spine_2d = _torso_vector(pixels)
    shoulder_screen = pixels[11] - pixels[12]
    hip_screen = pixels[23] - pixels[24]
    shoulder_width = shoulder_screen.length
    hip_width = hip_screen.length
    if (min(shoulder_width, hip_width) < .026 * size[1]
            or spine_2d.length < max(.052 * size[1], .40 * max(shoulder_width, hip_width))
            or spine_2d.y >= .67 * spine_2d.length):
        return False, None
    if not all(_is_visible(sample[i], .70) for i in TORSO_POINTS):
        return True, None
    points = {i: _world_point(sample[i]) for i in TORSO_POINTS}
    spine = _torso_vector(points)
    if spine.length < .09 or spine.z >= .72 * spine.length:
        return True, None
    planar = Vector((spine.x, spine.z))
    if planar.length < .28 * spine.length or planar.normalized().dot(spine_2d.normalized()) < .75:
        return True, None
    shoulders, hips = points[11] - points[12], points[23] - points[24]
    for lateral, screen in ((shoulders, shoulder_screen), (hips, hip_screen)):
        projection = Vector((lateral.x, lateral.z))
        if (projection.length >= .40 * lateral.length and screen.length >= .04 * size[1]
                and projection.normalized().dot(screen.normalized()) < .35):
            return True, None
    longitudinal = spine.normalized()
    shoulders -= longitudinal * shoulders.dot(longitudinal)
    hips -= longitudinal * hips.dot(longitudinal)
    if (min(shoulders.length, hips.length) < .13 * spine.length
            or shoulders.normalized().dot(hips.normalized()) < .35):
        return True, None
    return True, _torso_rotation(points, spine)


def guide_non_upright(frames, evidence, *, fps, source_start):
    """Accept coherent bilateral orientation; never swap anatomical landmark labels."""
    rate = float(fps)
    minimum = max(3, min(5, round(.12 * rate)))
    step = math.radians(max(18, min(48, 920 / rate)))
    accepted = set()
    run = []
    for index, (_, rotation) in enumerate(evidence):
        if rotation is None or run and angle(evidence[run[-1]][1], rotation) > step:
            if len(run) >= minimum:
                accepted.update(run)
            run = []
        if rotation is not None:
            run.append(index)
    if len(run) >= minimum:
        accepted.update(run)
    findings = [None] * len(frames)
    for index, (risk, rotation) in enumerate(evidence):
        if not risk:
            continue
        prior = frames[index]["torso"]
        if index in accepted:
            frames[index]["torso"] = rotation
            if prior is None or angle(prior, rotation) > math.radians(10):
                findings[index] = "guided", "corroborated_non_upright_torso"
        else:
            if prior is None or (prior @ UP).z > .67 or rotation is not None:
                # An upright shoulder prior or an isolated 3D reading is weaker
                # than the projection. Let gap filling use the surrounding body motion.
                frames[index]["torso"] = None
            findings[index] = "unresolved", "non_upright_orientation_uncertain"
    return ranges(findings, part="torso", source_start=source_start)


def non_upright_mask(torso, reviews, source_start):
    """Identify frames where standing-only priors lack support."""
    blocked = [(rotation @ UP).z < .63 for rotation in torso]
    for row in reviews:
        if row.get("reason") in POSTURE_REASONS:
            first, last = (frame - source_start for frame in row["source_range"])
            blocked[first:last + 1] = [True] * (last - first + 1)
    return blocked


def posture_summary(reviews, gait_report):
    """Expose the capture-level decision alongside the detailed interval report."""
    return {
        "guided_source_ranges": [row["source_range"] for row in reviews
                                 if row.get("reason") == "corroborated_non_upright_torso"],
        "review_ranges": [row for row in reviews
                          if row.get("reason") in REVIEW_REASONS and row["treatment"] == "unresolved"],
        "upright_prior_suppressed_frames": gait_report.get("non_upright_prior_suppressed_frames", 0),
    }


def retain_leg_observations(tracks, original, offsets, gait_ranges, diagnostics, blocked, source_start):
    """Discard completed walking/standing fallback only inside posture-risk spans."""
    kept = []
    for row in gait_ranges:
        start, end = (frame - source_start for frame in row["source_range"])
        for retain, frames in groupby(range(start, end + 1), lambda i: not blocked[i]):
            short = list(frames)
            if retain:
                kept.append({**row, "source_range": [short[0] + source_start, short[-1] + source_start]})
    for i, block in enumerate(blocked):
        if block:
            offsets[i] = Vector((0, 0, 0))
            for part in LEG_PARTS:
                tracks[part][i] = original[part][i]
    diagnostics["non_upright_prior_suppressed_frames"] = sum(blocked)
    diagnostics["inferred_frames"] = {
        side: sum(row["source_range"][1] - row["source_range"][0] + 1
                  for row in kept if row["control"] == f"knee.{side}") for side in ("L", "R")
    }
    return kept


def retain_observed_leg_bends(legs, original, clearance_ranges, retain, source_start):
    """Avoid replacing an observed recumbent action with a neutral leg pose."""
    result = []
    for row in clearance_ranges:
        if row["reason"] != "opposite_leg_clearance_neutralized":
            result.append(row)
            continue
        start, end = (frame - source_start for frame in row["source_range"])
        for preserve, indices in groupby(range(start, end + 1), retain.__getitem__):
            frames = list(indices)
            evidence = {**row, "source_range": [frames[0] + source_start, frames[-1] + source_start]}
            if preserve:
                for part in LEG_PARTS:
                    for index in frames:
                        legs[part][index] = original[part][index]
                evidence.update(treatment="unresolved", reason="observed_tilted_leg_clearance_unresolved")
            result.append(evidence)
    return result


def align_observed_knee(upper, target_direction, hinge_local):
    """Allow a limited thigh roll to preserve corroborated tilted-leg flexion."""
    axis = upper @ LONG_AXIS
    radial = target_direction - axis * target_direction.dot(axis)
    if radial.length < math.sin(math.radians(12)):
        return upper, False
    radial.normalize()
    hinge = upper @ hinge_local
    deviation = math.atan2(axis.dot(hinge.cross(radial)), hinge.dot(radial))
    bound = math.radians(42)
    if abs(deviation) > bound + math.radians(42):
        return upper, True
    correction = max(-bound, min(bound, deviation))
    return (Quaternion(axis, correction) @ upper).normalized(), False
