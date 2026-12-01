"""Choose an initial capture orientation for a single marked torso."""
from math import hypot, isfinite


def should_probe_orientation(region, width, height):
    """Use a wide seed as a reason to try both views, not as a pose label."""
    if region is None:
        return False
    left, top, right, bottom = region
    return (right-left)*width >= 1.50*(bottom-top)*height


def _midpoint(sample, indices, width, height):
    points = [sample[i] for i in indices]
    if any(p[5] < .60 or not all(isfinite(v) for v in p[3:6]) for p in points):
        return None
    return (sum(p[3] for p in points)*width/len(points),
            sum(p[4] for p in points)*height/len(points))


def _seed_score(sample, direction, region, width, height):
    if sample is None:
        return None
    head = _midpoint(sample, (0,), width, height)
    shoulders = _midpoint(sample, (11, 12), width, height)
    hips = _midpoint(sample, (23, 24), width, height)
    if None in (head, shoulders, hips):
        return None
    x0, y0, x1, y1 = region
    rw, rh = (x1-x0)*width, (y1-y0)*height
    cx, cy = (x0+x1)*width/2, (y0+y1)*height/2
    dx, dy = hips[0]-shoulders[0], hips[1]-shoulders[1]
    length = hypot(dx,dy)
    if length < .16*min(rw,rh):
        return None
    # The center of the observed torso should match the marked area. A standing
    # bystander's shoulder alone can easily fall inside a recumbent actor's box.
    off_x = abs((hips[0]+shoulders[0])/2-cx)/rw
    off_y = abs((hips[1]+shoulders[1])/2-cy)/rh
    if off_x > .30 or off_y > .38:
        return None
    hx, hy = shoulders[0]-head[0], shoulders[1]-head[1]
    if direction == "upright":
        # A loose box can genuinely select a standing actor. Require its upper
        # and lower torso to agree on the central subject before locking it.
        if (dy <= 1.4*abs(dx) or hy <= .06*length
                or max(abs(hips[0]-cx),abs(shoulders[0]-cx)) > .25*rw
                or max(abs(hips[1]-cy),abs(shoulders[1]-cy)) > .55*rh):
            return None
    else:
        sign = 1 if direction == "head_left" else -1
        if (sign*dx <= .90*abs(dy) or sign*hx < .055*length
                or sign*dx < .19*rw or abs(shoulders[0]-cx) > .56*rw
                or abs(hips[0]-cx) > .59*rw):
            return None
    return hypot(off_x,off_y)


def choose_orientation(region, width, height, native, rotated):
    """Return the unique supported orientation, or None for an uncertain seed.

    All inputs are 33-point candidate samples mapped back to source UV. An
    ambiguous seed stays unresolved rather than handing identity to a nearby
    bystander. Call this before initializing a track, not after the person moves.
    """
    choices = []
    for key, sample in (("upright",native), ("head_left",rotated.get("head_left")),
                        ("head_right",rotated.get("head_right"))):
        score = _seed_score(sample,key,region,width,height)
        if score is not None:
            choices.append((score,key))
    choices.sort()
    if not choices or len(choices)>1 and choices[1][0]-choices[0][0]<.15:
        return None
    return choices[0][1]
