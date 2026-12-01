"""Two independent masked detector views, expressed in original picture coordinates."""

from bisect import bisect_right
from itertools import groupby

import cv2
import numpy as np

from subject_tracking import checked_region, _duplicate_groups


class BoxGuide:
    def __init__(self, keys, first, last):
        if not isinstance(keys, list) or not keys:
            raise ValueError("每人至少需要一个全身范围关键帧")
        self.frames = []
        self.boxes = []
        for key in keys:
            frame = key.get("frame") if isinstance(key, dict) else None
            if (type(frame) is not int or not first <= frame <= last
                    or (self.frames and frame <= self.frames[-1])):
                raise ValueError("范围关键帧须为镜头内严格递增的原片帧号")
            self.frames.append(frame)
            self.boxes.append(checked_region(key.get("box")))

    def at(self, index):
        end = bisect_right(self.frames, index)
        if not end or end == len(self.frames):
            return self.boxes[0 if not end else -1]
        start = end - 1
        weight = (index - self.frames[start]) / (self.frames[end] - self.frames[start])
        return (1 - weight) * self.boxes[start] + weight * self.boxes[end]


class Crop:
    def __init__(self, box, size, side):
        self.size = size
        self.box = box
        self.side = max(8, round(float(side)))
        self.origin = np.rint((box[:2] + box[2:]) * .5 * size - self.side / 2)

    def image(self, frame):
        # Fixed square sensor per identity. Surroundings and off-picture padding
        # have the same neutral value, even when the target touches a frame edge.
        output = min(512, self.side)
        scale = self.side / output
        x, y = self.origin
        transform = np.array([[scale, 0, x + .5 * (scale - 1)], [0, scale, y + .5 * (scale - 1)]])
        crop = cv2.warpAffine(frame, transform, (output, output),
                              flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderValue=(105, 105, 105))
        grid = (np.arange(output, dtype=np.float32) + .5) * scale - .5
        left, top, right, bottom = self.box * np.tile(self.size, 2)
        feather = max(2, .024 * self.side)
        dx = np.minimum(x + grid - left, right - x - grid)
        dy = np.minimum(y + grid - top, bottom - y - grid)
        alpha = np.clip(1 + np.minimum(dy[:, None], dx[None, :]) / feather, 0, 1)[..., None]
        return np.uint8(105 + (crop.astype(np.float32) - 105) * alpha)

    def restore(self, sample):
        # MediaPipe world xyz are already hip-centred metres. Only the image
        # coordinates change under this translation and uniform resize.
        points = np.array(sample, dtype=float)
        points[:, 3:5] = (self.origin + points[:, 3:5] * self.side) / self.size
        return points.tolist()


def torso_color(frame, points):
    shoulders = points[:2].mean(axis=0)
    hips = points[2:].mean(axis=0)
    center = shoulders * .6 + hips * .4
    radius = max(1, round(.13 * np.linalg.norm(hips - shoulders)))
    left, top = np.maximum(0, np.rint(center - radius).astype(int))
    right, bottom = np.rint(center + radius + 1).astype(int)
    patch = frame[top:max(top, bottom):2, left:max(left, right):2]
    if patch.size:
        return np.median(patch.reshape(-1, 3), axis=0) / 255
    return None


class IsolatedTrack:
    def __init__(self, region, size, fps, guide):
        self.region = checked_region(region)
        self.size = size
        self.fps = float(fps)
        self.guide = guide
        extent = self.region[2:] - self.region[:2]
        # A first-frame torso selection is expanded for the head, arms and legs.
        self.box = np.clip(self.region + extent[[0, 1, 0, 1]] * [-.47, -.62, .47, 1.20], 0, 1)
        boxes = guide.boxes if guide is not None else [self.box]
        self.side = 1.30 * max(np.max((box[2:] - box[:2]) * size) for box in boxes)
        self.center = None
        self.color = None
        self.spine = None
        self.spine_length = None
        self.last_index = None
        self.velocity = np.zeros(2)
        self.history = []

    def shift(self, index):
        return self.velocity * min(index - self.last_index, max(1, round(.15 * self.fps)))

    def crop(self, index):
        if self.guide is not None:
            box = self.guide.at(index)
        else:
            shift = self.shift(index) if self.last_index is not None else np.zeros(2)
            box = self.box + np.tile(shift, 2)
            # Keep the crop large enough when a subject approaches the camera.
            self.side = max(self.side, 1.20 * np.max((box[2:] - box[:2]) * self.size))
        return Crop(box, self.size, self.side)

    def proposal(self, crop, sample, frame, index):
        sample = crop.restore(sample)
        torso = np.asarray(sample)[[11, 12, 23, 24], 3:6]
        if not np.isfinite(sample).all() or np.min(torso[:, 2]) < .35:
            return None
        center = torso[:, :2].mean(axis=0)
        extent = crop.box[2:] - crop.box[:2]
        offset = (center - .5 * (crop.box[:2] + crop.box[2:])) / extent
        if np.max(np.abs(offset)) > .54 or not np.all((center >= 0) & (center <= 1)):
            return None
        score = np.linalg.norm(offset) + .1 * (1 - torso[:, 2].mean())
        torso_pixels = torso[:, :2] * self.size
        color = torso_color(frame, torso_pixels)
        spine = torso_pixels[2:].mean(axis=0) - torso_pixels[:2].mean(axis=0)
        length = np.linalg.norm(spine)
        if self.center is not None:
            residual = (center - self.center - self.shift(index)) / extent
            distance = np.linalg.norm(residual)
            difference = np.mean(np.abs(self.color - color)) if self.color is not None and color is not None else 0
            # Guide keys can reacquire a person at a new location after a long
            # occlusion. Automatic tracking has only continuity and appearance.
            if self.guide is None and (distance > .60 or difference > .31):
                return None
            # In an unguided crop a bent leg can be re-detected as an entire
            # upside-down person after the original tracker loses its target.
            # A real turn need not shrink the visible body and reverse its axis
            # simultaneously. Reacquisition under both changes needs a guide.
            lost = index - self.last_index > 1
            if (self.guide is None and lost and length < .78 * self.spine_length
                    and np.dot(self.spine, spine) < -.28 * np.linalg.norm(self.spine) * length):
                return None
            if self.guide is not None and index - self.last_index <= 2 and distance > .75:
                return None
            score += min(distance, 1) + difference
        elif self.guide is None or not self.history:
            seed_mid = .5 * (self.region[:2] + self.region[2:])
            seed_size = self.region[2:] - self.region[:2]
            # Existing torso seeds may be drawn around the shoulders. With
            # a whole-body guide, also honor an explicit first-frame seed.
            offsets = (np.stack([center, torso[:2, :2].mean(axis=0)]) - seed_mid) / seed_size
            if np.min(np.max(np.abs(offsets), axis=1)) > .55:
                return None
            score += np.min(np.linalg.norm(offsets, axis=1))
        return score, sample, center, color, spine

    def finish(self, candidate, index, crop, status):
        self.history.append((index, status))
        if candidate is None:
            return None
        _, sample, center, color, spine = candidate
        if self.center is not None:
            velocity = (center - self.center) / (index - self.last_index)
            self.velocity = .5 * (self.velocity + velocity)
        self.last_index, self.center = index, center
        length = np.linalg.norm(spine)
        self.spine_length = length if self.spine_length is None else .92 * self.spine_length + .08 * length
        self.spine = spine
        if color is not None:
            self.color = color if self.color is None else .95 * self.color + .05 * color
        if self.guide is None:
            points = np.asarray(sample)
            visible = points[points[:, 5] > .65, 3:5]
            if len(visible) >= 6:
                low, high = np.min(visible, axis=0), np.max(visible, axis=0)
                current = crop.box[2:] - crop.box[:2]
                # Ignore isolated outliers and avoid collapsing onto a partial skeleton.
                observed = np.clip(1.20 * (high - low), .85 * current, 1.20 * current)
                extent = .75 * current + .25 * observed
                midpoint = .75 * .5 * (crop.box[:2] + crop.box[2:]) + .25 * (low + high) * .5
                midpoint = np.clip(midpoint, center - .4 * extent, center + .4 * extent)
                self.box = np.r_[midpoint - .5 * extent, midpoint + .5 * extent]
            else:
                self.box = crop.box
        return sample

    def report(self):
        ranges, provenance = [], []
        for matched, group in groupby(self.history, lambda item: item[1] == "observed"):
            frames = [index for index, _ in group]
            ranges.append({"source_range": [frames[0], frames[-1]], "status": "matched" if matched else "lost"})
        for reason, group in groupby(self.history, lambda item: item[1]):
            frames = [index for index, _ in group]
            provenance.append({"source_range": [frames[0], frames[-1]], "status": reason})
        matched = sum(status == "observed" for _, status in self.history)
        return {"region": self.region.tolist(), "matched_frames": matched, "lost_frames": len(self.history) - matched,
                "masked_recovery_frames": 0, "ranges": ranges, "observation_ranges": provenance,
                "crop_source": "region_tracks" if self.guide else "tracked_torso_seed",
                "region_keyframes": self.guide.frames if self.guide else []}


class IndependentPair:
    def __init__(self, regions, width, height, fps, keys, first, last):
        if not isinstance(regions, (tuple, list)) or len(regions) != 2:
            raise ValueError("双人动捕需要两个按身份排序的目标范围")
        if keys is not None and (not isinstance(keys, list) or len(keys) != 2):
            raise ValueError("逐人全身范围需要两组关键帧")
        guides = [None, None] if keys is None else [BoxGuide(track, first, last) for track in keys]
        size = np.array([width, height])
        self.aspect = size / height
        self.tracks = [IsolatedTrack(region, size, fps, guide) for region, guide in zip(regions, guides, strict=True)]

    def detect(self, frame, index, detect):
        crops = [track.crop(index) for track in self.tracks]
        selected, reasons = [], []
        for actor, (track, crop) in enumerate(zip(self.tracks, crops, strict=True)):
            poses = detect(actor, crop.image(frame))
            proposal = track.proposal(crop, poses[0], frame, index) if poses else None
            selected.append(proposal)
            reasons.append("observed" if proposal else "identity_rejected" if poses else "no_detection")
        if all(candidate is not None for candidate in selected):
            groups = _duplicate_groups([item[1] for item in selected], self.aspect)
            if groups[0] == groups[1]:
                scores = [item[0] for item in selected]
                reject = (0, 1) if abs(scores[0] - scores[1]) < .14 else (int(np.argmax(scores)),)
                for actor in reject:
                    selected[actor], reasons[actor] = None, "duplicate_rejected"
        return tuple(track.finish(candidate, index, crop, reason)
                     for track, candidate, crop, reason in zip(self.tracks, selected, crops, reasons, strict=True))
