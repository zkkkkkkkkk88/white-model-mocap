"""Corroborate a visible hip-to-knee segment separately from its ankle."""

from itertools import groupby
from math import hypot


def thigh_weights(samples, accepted, side, size, aperture, fps):
    """Return tapered weights for sustained hip/knee evidence in the visible frame."""
    hip = 23 if side == "L" else 24
    width, height = size
    left, top, right, bottom = aperture
    confidence = []
    for row, usable in zip(samples, accepted, strict=True):
        score = 0.0
        if usable and row is not None:
            hx, hy, hc = row[hip][3:]
            kx, ky, kc = row[hip + 2][3:]
            inside = (
                left + 0.006 <= min(hx, kx)
                and max(hx, kx) <= right - 0.006
                and top + 0.006 <= min(hy, ky)
                and max(hy, ky) <= bottom - 0.006
            )
            if inside and hc >= 0.62 and hypot((hx - kx) * width, (hy - ky) * height) >= 0.025 * height:
                score = kc
        confidence.append(score)

    # Borderline observations require a nearby, stronger knee detection.
    reach = max(1, round(0.16 * float(fps)))
    minimum = max(2, round(0.12 * float(fps)))
    transition = max(1, round(0.12 * float(fps)))
    supported = [
        c >= 0.5 and max(confidence[max(0, i - reach) : i + reach + 1]) >= 0.62
        for i, c in enumerate(confidence)
    ]
    result = [0.0] * len(supported)
    for visible, run in groupby(range(len(supported)), supported.__getitem__):
        if not visible:
            continue
        run = list(run)
        if len(run) < minimum:
            continue
        for i in run:
            start = (i - run[0] + 1) / transition if run[0] else 1.0
            end = (run[-1] - i + 1) / transition if run[-1] + 1 < len(result) else 1.0
            result[i] = min(1.0, start, end)
    return result
