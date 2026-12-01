"""Unit tests for directed image recovery. No model or source footage required."""

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender_addons/white_model_mocap"))
from recumbent_detection import RecumbentDetector, restore_sample


class DirectedDetectionTests(unittest.TestCase):
    def test_inverse_quarter_turn(self):
        row = np.zeros((33, 6))
        row[:] = [0.4, -0.8, 0.23, 0.25, 0.8, 0.91]
        left = restore_sample(row, (20, 30, 200, 100), (400, 200), "head_left")
        right = restore_sample(row, (20, 30, 200, 100), (400, 200), "head_right")
        np.testing.assert_allclose(left[0], [-0.8, -0.4, 0.23, 0.45, 0.525, 0.91])
        np.testing.assert_allclose(right[0], [0.8, 0.4, 0.23, 0.15, 0.275, 0.91])
        np.testing.assert_allclose(row[0], [0.4, -0.8, 0.23, 0.25, 0.8, 0.91])

    def setUp(self):
        self.frame = np.full((180, 320, 3), 100, dtype=np.uint8)
        self.tracker = RecumbentDetector([0.1, 0.2, 0.68, 0.8], 320, 180, 24, "head_left")

    def horizontal(self):
        sample = np.zeros((33, 6))
        sample[:, 5] = 0.95
        sample[:11, 3:5] = [0.2, 0.49]
        sample[[11, 12], 3:5] = [(0.34, 0.40), (0.34, 0.58)]
        sample[[23, 24], 3:5] = [(0.64, 0.40), (0.64, 0.58)]
        return sample

    def test_direction_and_mixed_torso(self):
        sample = self.horizontal()
        self.assertIsNotNone(self.tracker._score(self.frame, sample, 0))
        sample[:, 3] = 1 - sample[:, 3]
        self.assertIsNone(self.tracker._score(self.frame, sample, 0))
        mirror = RecumbentDetector([0.1, 0.2, 0.8, 0.8], 320, 180, 24, "head_right")
        self.assertIsNotNone(mirror._score(self.frame, sample, 0))
        sample = self.horizontal()
        sample[23, 3:5] = [0.33, 0.38]
        self.assertIsNone(self.tracker._score(self.frame, sample, 0))
        sample = self.horizontal()
        sample[[23, 24], 3:5] = [(0.35, 0.78), (0.36, 0.91)]
        self.assertIsNone(self.tracker._score(self.frame, sample, 0))

    def test_ambiguity_and_missing_appearance(self):
        # Feed two separate people symmetrically placed around the seed center.
        candidate = self.horizontal()
        candidate[:, 3] -= 0.20
        other = candidate.copy()
        other[:, 3] += 0.20
        crop = (0, 0, 320, 180)
        self.tracker._crops = lambda: [crop]

        def turned(row):
            result = row.copy()
            result[:, 3] = 1 - row[:, 4]
            result[:, 4] = row[:, 3]
            return result.tolist()

        self.assertIsNone(self.tracker.detect(self.frame, 0, lambda _: [turned(candidate), turned(other)]))
        self.assertIsNotNone(self.tracker.detect(self.frame, 1, lambda _: [turned(candidate)]))
        self.assertIsNone(
            self.tracker.detect(np.full_like(self.frame, 250), 2, lambda _: [turned(candidate)])
        )
        report = self.tracker.report()
        self.assertEqual((report["matched_frames"], report["lost_frames"]), (1, 2))

    def test_projection_warning_preserves_matches_and_merges_adjacent_frames(self):
        pose = self.horizontal()
        self.tracker._crops = lambda: [(0, 0, 320, 180)]

        def detect_face(span, index, confidence=0.95):
            pose[[2, 7], 4] = 0.49 - span / 2
            pose[[5, 8], 4] = 0.49 + span / 2
            pose[[2, 5, 7, 8], 5] = confidence
            turned = pose.copy()
            turned[:, 3] = 1 - pose[:, 4]
            turned[:, 4] = pose[:, 3]
            self.assertIsNotNone(self.tracker.detect(self.frame, index, lambda _: [turned]))

        for index in range(3):
            detect_face(0.07, index)
        detect_face(0.14, 3, confidence=0.4)
        detect_face(0.14, 4)
        detect_face(0.14, 5)
        detect_face(0.07, 6)
        report = self.tracker.report()
        self.assertEqual(report["matched_frames"], 7)
        self.assertEqual(
            report["landmark_review_ranges"],
            [
                {
                    "source_range": [4, 5],
                    "control": "torso",
                    "treatment": "unresolved",
                    "reason": "recumbent_projection_ratio_change",
                }
            ],
        )


if __name__ == "__main__":
    unittest.main()
