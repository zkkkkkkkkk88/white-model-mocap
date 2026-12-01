"""Source-frame front/back guides in the template viewing plane."""

from bisect import bisect_right
from itertools import groupby
import math


def validate_facing(segments, first, last):
    if not isinstance(segments, list) or not segments:
        raise ValueError("角色朝向需包含至少一个镜头内区间")
    previous = first - 1
    for segment in segments:
        if not isinstance(segment, dict) or set(segment) - {"keys", "blend_frames"}:
            raise ValueError("朝向区间应包含 keys，可选 blend_frames")
        fade = segment.get("blend_frames", 3)
        keys = segment.get("keys")
        if (
            type(fade) is not int
            or fade < 0
            or not isinstance(keys, list)
            or len(keys) < 2
        ):
            raise ValueError("每个朝向区间需至少两个关键帧，过渡长度为非负整数")
        for key in keys:
            if not isinstance(key, dict) or set(key) != {"frame", "yaw"}:
                raise ValueError("每个朝向键需提供源帧 frame 和角度 yaw")
            frame = key["frame"]
            yaw = key["yaw"]
            if type(frame) is not int or not previous < frame <= last:
                raise ValueError("角色朝向键须在镜头内依次递增，各区间不得重叠")
            if type(yaw) not in (int, float) or not math.isfinite(yaw):
                raise ValueError("yaw 需要有限角度")
            previous = frame


def facing_schedule(segments, first, last):
    """Return target yaw and blend weight, or None outside each declared interval."""
    validate_facing(segments, first, last)
    result = [None] * (last - first + 1)
    for segment in segments:
        keys = segment["keys"]
        frames = [k["frame"] for k in keys]
        angles = [math.radians(math.remainder(k["yaw"], 360.0)) for k in keys]
        start, end = frames[0], frames[-1]
        fade = segment.get("blend_frames", 3)
        for frame in range(start, end + 1):
            left = min(bisect_right(frames, frame) - 1, len(keys) - 2)
            t = (frame - frames[left]) / (frames[left + 1] - frames[left])
            yaw = angles[left] + t * math.remainder(
                angles[left + 1] - angles[left], math.tau
            )
            weight = 1.0
            if fade:
                if start > first:
                    weight = min(weight, (frame - start) / fade)
                if end < last:
                    weight = min(weight, (end - frame) / fade)
                weight = weight * weight * (3 - 2 * weight)
            result[frame - first] = (yaw, weight, start)
    return result


def orient_chest(chest, schedule):
    """Twist about the observed spine while keeping its camera-space lean."""
    from mathutils import Matrix, Quaternion, Vector

    corrected = []
    last_segment, last_twist = None, None
    for base, entry in zip(chest, schedule, strict=True):
        if entry is None or entry[1] == 0:
            corrected.append(base)
            last_segment, last_twist = None, None
            continue
        yaw, weight = entry[:2]
        up = base @ Vector((0, 0, 1))
        # Absolute compass yaw is ill-conditioned for a horizontal spine.
        # Keep a recumbent observation instead of turning its tilt into a roll.
        if abs(up.z) < 0.15:
            corrected.append(base)
            continue
        x, y = math.sin(yaw), -math.cos(yaw)
        forward = Vector((x, y, -(up.x * x + up.y * y) / up.z)).normalized()
        side = forward.cross(up) * -1
        target = Matrix((side, -forward, up)).transposed().to_quaternion()
        # Blending the signed twist preserves both the spine and the unit frame.
        original_front = base @ Vector((0, -1, 0))
        towards = target @ Vector((0, -1, 0))
        twist = math.atan2(
            up.dot(original_front.cross(towards)), original_front.dot(towards)
        )
        if last_segment == entry[2] and last_twist is not None:
            # Blending between opposite headings can alternate +179/-179
            # from detector noise. Keep a continuous twist within this shot span.
            twist = last_twist + math.remainder(twist - last_twist, math.tau)
        last_segment, last_twist = entry[2], twist
        corrected.append((Quaternion(up, twist * weight) @ base).normalized())
    return corrected


def relabel_mask(samples, schedule, size):
    """Reconcile detector side labels only with sustained opposite screen order."""
    width, height = size
    votes = []
    for row, entry in zip(samples, schedule, strict=True):
        vote = None
        if (
            row is not None
            and entry
            and entry[1] > 0.48
            and abs(math.cos(entry[0])) > 0.28
        ):
            expected = 1 if math.cos(entry[0]) > 0 else -1
            signs = []
            for l, r, span in ((11, 12, 0.026), (23, 24, 0.014)):
                a, b = row[l], row[r]
                dx = (a[3] - b[3]) * width / height
                if min(a[5], b[5]) >= 0.57 and abs(dx) >= span:
                    signs.append(1 if dx > 0 else -1)
            if signs and all(s == signs[0] for s in signs):
                vote = signs[0] != expected
        votes.append(vote)
    result = [False] * len(votes)
    for i, vote in enumerate(votes):
        entry = schedule[i]
        if not entry or entry[1] <= 0.48 or samples[i] is None:
            continue
        local = [
            votes[j]
            for j in range(max(0, i - 2), min(len(votes), i + 3))
            if votes[j] is not None and schedule[j][2] == entry[2]
        ]
        # A clear correctly ordered frame can be the exact recovery frame of
        # the detector. Do not delay it just because the previous frames failed.
        result[i] = (
            vote is not False
            and local.count(True) >= 2
            and (vote is True or local.count(True) > local.count(False))
        )
    return result


def masks_to_ranges(mask, first):
    return [
        [frames[0], frames[-1]]
        for state, group in groupby(enumerate(mask, first), lambda e: e[1])
        if state and (frames := [i for i, _ in group])
    ]


def relabel_rows(samples, swapped, bilateral_pairs):
    result = list(samples)
    for i, change in enumerate(swapped):
        if change and samples[i] is not None:
            row = list(samples[i])
            for left, right in bilateral_pairs:
                row[left], row[right] = row[right], row[left]
            result[i] = row
    return result
