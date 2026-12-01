"""Fit two hip paths on a shared front-view plane from source-image observations."""

from bisect import bisect_left
from itertools import groupby
import math
from statistics import median


def joint_center(row, a, b, aspect):
    if row is None:
        return None
    pair = (row[a][3:], row[b][3:])
    if not all(0 <= x <= 1 and 0 <= y <= 1 and confidence >= 0.65 for x, y, confidence in pair):
        return None
    # Keep x and y in the same units (fractions of the displayed image height).
    return (aspect * (pair[0][0] + pair[1][0]) * 0.5, (pair[0][1] + pair[1][1]) * 0.5)


def _complete(points, first, rate):
    """Linear interpolation inside gaps, constant endpoints; report every missing run."""
    known = [i for i, point in enumerate(points) if point is not None]
    result = []
    for i, point in enumerate(points):
        if point is not None:
            result.append(point)
            continue
        j = bisect_left(known, i)
        if j == 0 or j == len(known):
            result.append(points[known[0] if j == 0 else known[-1]])
        else:
            a, b = known[j - 1 : j + 1]
            t = (i - a) / (b - a)
            result.append(tuple(x + (y - x) * t for x, y in zip(points[a], points[b])))

    gaps = []
    for missing, block in groupby(range(len(points)), lambda i: points[i] is None):
        if missing:
            run = list(block)
            lo, hi = run[0], run[-1]
            if lo == 0 or hi == len(points) - 1:
                method = "held_at_observation"
            elif len(run) > round(0.25 * float(rate)):
                method = "long_gap_linear_estimate"
            else:
                method = "short_gap_linear_estimate"
            gaps.append({"source_range": [first + lo, first + hi], "method": method})

    # A three-sample median rejects a one-frame jump without moving a monotonic
    # drop. Disable it at low sample rates where three frames span a full gesture.
    if float(rate) >= 15:
        filtered = result.copy()
        for i in range(1, len(result) - 1):
            filtered[i] = tuple(median(values) for values in zip(*result[i - 1 : i + 2]))
        result = filtered
    return result, gaps


def hip_paths(samples, aspect, rate, first, rest_torso_length):
    """Return relative X/Z targets in rig units, plus explicit uncertainty."""
    min_frames = max(2, math.ceil(float(rate) * 0.08))
    hip_rows, lengths = [], []
    for track in samples:
        hips = [joint_center(row, 23, 24, aspect) for row in track]
        hip_rows.append(hips)
        spans = []
        for row, hip in zip(track, hips):
            shoulder = joint_center(row, 11, 12, aspect)
            if shoulder is not None and hip is not None:
                span = math.dist(shoulder, hip)
                if span > 0.015:
                    spans.append(span)
        if len(spans) >= min_frames:
            # The upper half of lengths is less sensitive to foreshortened poses.
            spans.sort()
            lengths.append(median(spans[len(spans) // 2 :]))
    simultaneous = [i for i, (a, b) in enumerate(zip(*hip_rows)) if a is not None and b is not None]
    if not lengths or len(simultaneous) < min_frames:
        return None, {
            "reason": (
                "insufficient_common_hips"
                if len(simultaneous) < min_frames
                else "unreliable_projected_torso_length"
            ),
            "simultaneous_hip_frames": len(simultaneous),
        }
    scale = rest_torso_length / median(lengths)
    origin_frames = [i for i in simultaneous if i < simultaneous[0] + max(1, round(0.25 * float(rate)))]
    origin = [median(hip_rows[k][i][axis] for k in range(2) for i in origin_frames) for axis in (0, 1)]
    paths, gaps = [], []
    for hips in hip_rows:
        clean, missing = _complete(hips, first, rate)
        paths.append([((x - origin[0]) * scale, (origin[1] - y) * scale) for x, y in clean])
        gaps.append(missing)
    return paths, {
        "simultaneous_hip_frames": len(simultaneous),
        "origin_source_frames": [first + i for i in origin_frames],
        "origin_xy_in_image_heights": origin,
        "units_per_image_height": scale,
        "observed_hip_frames": [sum(x is not None for x in row) for row in hip_rows],
        "gaps": gaps,
    }
