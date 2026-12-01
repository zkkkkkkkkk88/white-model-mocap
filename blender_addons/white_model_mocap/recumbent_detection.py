"""Recover a named horizontal subject in a quarter-turned, shot-local crop."""

from collections import deque
from itertools import groupby
import math

import cv2
import numpy as np


def restore_sample(sample, crop, frame_size, direction):
    """Undo the detector's camera-plane rotation in both image and world space."""
    x, y, w, h = crop
    fw, fh = frame_size
    restored = np.array(sample, dtype=float)
    if restored.shape != (33, 6) or not np.isfinite(restored).all():
        return None
    a, b, _, u, v, _ = restored.T.copy()
    if direction == "head_left":  # We turned the input clockwise.
        restored[:, 0], restored[:, 1] = b, -a
        sx, sy = v, 1 - u
    else:
        restored[:, 0], restored[:, 1] = -b, a
        sx, sy = 1 - v, u
    restored[:, 3], restored[:, 4] = (x + w * sx) / fw, (y + h * sy) / fh
    return restored


class RecumbentDetector:
    def __init__(self, region, width, height, fps, direction):
        if direction not in ("head_left", "head_right"):
            raise ValueError("横卧识别需要指定头部在画面左侧或右侧")
        self.region = np.asarray(region, dtype=float)
        if (
            self.region.shape != (4,)
            or not np.all(np.isfinite(self.region))
            or min(self.region) < 0
            or max(self.region) > 1
            or np.any(self.region[:2] >= self.region[2:])
        ):
            raise ValueError("横卧识别需要首帧人物范围")
        self.size = np.array((width, height))
        self.fps = float(fps)
        self.direction = direction
        self.last = self.anchor_color = None
        self.last_index = None
        self.history = []
        self.face_to_torso_history = deque(maxlen=12)
        self.landmark_reviews = []

    def _crops(self):
        fw, fh = self.size
        left, top, right, bottom = self.region
        span, tall = right - left, bottom - top
        head_left = self.direction == "head_left"
        left -= span * (0.45 if head_left else 1.1)
        right += span * (1.1 if head_left else 0.45)
        # Leave room beyond the marked torso for knees/feet and for a fall.
        regions = [
            (left, top, right, bottom + tall * 1.15),
            (left, top - tall * 0.45, right, bottom + tall * 0.65),
        ]
        if self.last is not None:
            center, length, _ = self.last
            cx, cy = center / self.size
            regions.insert(
                0,
                (
                    cx - length * (1.15 if head_left else 2.05) / fw,
                    cy - 0.82 * length / fh,
                    cx + length * (2.05 if head_left else 1.15) / fw,
                    cy + 1.1 * length / fh,
                ),
            )
        seen = set()
        for region in regions:
            x, y, x1, y1 = np.rint(np.clip(region, 0, 1) * np.tile(self.size, 2)).astype(int)
            key = (x, y, x1 - x, y1 - y)
            if min(key[2:]) >= 32 and key not in seen:
                seen.add(key)
                yield key

    def _score(self, frame, row, index):
        conf = row[:, 5]
        xy = row[:, 3:5] * self.size
        visible = (conf >= 0.55) & ((row[:, 3:5] >= 0) & (row[:, 3:5] <= 1)).all(axis=1)
        if not all(visible[[11, 12, 23, 24]]) or sum(visible[:11]) < 4:
            return None
        head = np.median(xy[:11][visible[:11]], axis=0)
        shoulder = xy[11:13].mean(axis=0)
        hip = xy[23:25].mean(axis=0)
        spine = hip - shoulder
        length = float(np.linalg.norm(spine))
        sign = 1 if self.direction == "head_left" else -1
        if length < 0.065 * self.size[1] or sign * spine[0] < 0.73 * length:
            return None
        head_axis = shoulder - head
        head_length = float(np.linalg.norm(head_axis))
        if (
            not 0.12 * length <= head_length <= 1.05 * length
            or sign * head_axis[0] < 0.42 * head_length
            or head_axis.dot(spine) < 0.37 * head_length * length
        ):
            return None
        # Both sides should describe the same torso. Midpoints alone can join
        # the shoulder of a bystander with the hip of the foreground subject.
        for a, b in ((11, 23), (12, 24)):
            side = xy[b] - xy[a]
            if sign * side[0] < 0.32 * length or side.dot(spine) < 0.36 * length**2:
                return None

        center = (shoulder + hip) / 2
        radius = max(2, round(0.065 * length))
        patches = []
        for t in (0.28, 0.50, 0.72):
            x, y = np.rint(shoulder + t * spine).astype(int)
            patches.append(
                frame[max(0, y - radius) : y + radius + 1, max(0, x - radius) : x + radius + 1 : 2].reshape(
                    -1, 3
                )
            )
        color = np.median(np.concatenate(patches), axis=0) / 255
        confidence = float(np.mean(conf[[11, 12, 23, 24]]))
        if self.last is None:
            lo, hi = self.region[:2] * self.size, self.region[2:] * self.size
            if np.any(center < lo) or np.any(center > hi):
                return None
            score = float(np.linalg.norm((center - (lo + hi) * 0.5) / (hi - lo)))
        else:
            old, old_length, old_color = self.last
            time = max(1, index - self.last_index) / self.fps
            jump = float(np.linalg.norm(center - old)) / old_length
            ratio = length / old_length
            color_delta = float(np.mean(np.abs(color - old_color)))
            if (
                jump > min(1.45, 0.40 + 2.6 * time)
                or not 0.53 <= ratio <= 1.85
                or color_delta > 0.27
                or np.mean(np.abs(color - self.anchor_color)) > 0.31
            ):
                return None
            score = 0.52 * jump + 0.30 * abs(math.log(ratio)) + 0.8 * color_delta
        return score + 0.1 * (1 - confidence), (center, length, color)

    def _review_proportions(self, sample, index, torso_length):
        # A forward roll can foreshorten the trunk. Alternatively the hips
        # may have been refitted to the chest. Keep the pose but flag this
        # projection change for review against the source.
        if sample[[2, 5, 7, 8], 5].min() < 0.55:
            return
        xy = sample[:, 3:5] * self.size
        face_span = (np.linalg.norm(xy[2] - xy[5]) + np.linalg.norm(xy[7] - xy[8])) / 2
        observed = face_span / torso_length
        if observed < 0.055:
            return  # Very narrow profiles are poor scale references.
        if len(self.face_to_torso_history) >= 3 and observed > 1.60 * np.median(self.face_to_torso_history):
            if self.landmark_reviews and self.landmark_reviews[-1]["source_range"][1] == index - 1:
                self.landmark_reviews[-1]["source_range"][1] = index
            else:
                self.landmark_reviews.append(
                    {
                        "control": "torso",
                        "source_range": [index, index],
                        "treatment": "unresolved",
                        "reason": "recumbent_projection_ratio_change",
                    }
                )
        else:
            self.face_to_torso_history.append(observed)

    def detect(self, frame, index, detect_image):
        """The callback accepts a BGR image and returns independent pose_samples."""
        if tuple(frame.shape[1::-1]) != tuple(self.size):
            raise ValueError("人物范围与分析栅格不匹配")
        ranked = []
        rotation = (
            cv2.ROTATE_90_CLOCKWISE if self.direction == "head_left" else cv2.ROTATE_90_COUNTERCLOCKWISE
        )
        for crop in self._crops():
            x, y, w, h = crop
            view = cv2.rotate(frame[y : y + h, x : x + w], rotation)
            for candidate in detect_image(view):
                sample = restore_sample(candidate, crop, self.size, self.direction)
                if sample is None:
                    continue
                result = self._score(frame, sample, index)
                if result is not None:
                    score, state = result
                    ranked.append((score, state, sample))
        ranked.sort(key=lambda item: item[0])
        if ranked:
            score, state, sample = ranked[0]
            # The same person from neighboring crops is expected. Competing,
            # nearly tied people are left unresolved, including on the first frame.
            competing = any(
                other - score < 0.14 and np.linalg.norm(s[0] - state[0]) > 0.36 * state[1]
                for other, s, _ in ranked[1:]
            )
            if not competing:
                self.last = state
                self.last_index = index
                if self.anchor_color is None:
                    self.anchor_color = state[2].copy()
                self.history.append((index, "matched"))
                self._review_proportions(sample, index, state[1])
                return sample.tolist()
        self.history.append((index, "lost"))
        return None

    def report(self):
        ranges = []
        for status, group in groupby(self.history, key=lambda row: row[1]):
            times = [n for n, _ in group]
            ranges.append({"source_range": [times[0], times[-1]], "status": status})
        hits = sum(s == "matched" for _, s in self.history)
        return {
            "region": self.region.tolist(),
            "matched_frames": hits,
            "lost_frames": len(self.history) - hits,
            "masked_recovery_frames": 0,
            "ranges": ranges,
            "capture_orientation": self.direction,
            "landmark_review_ranges": self.landmark_reviews.copy(),
        }
