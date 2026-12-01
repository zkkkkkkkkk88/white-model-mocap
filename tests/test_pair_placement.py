"""Projected single-actor crops must keep the pair on one time and scale basis."""

import importlib.util
from pathlib import Path
import unittest

path = Path(__file__).resolve().parents[1] / "blender_addons/white_model_mocap/pair_placement.py"
spec = importlib.util.spec_from_file_location("pair_placement", path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def sample(x, y, scale=0.2):
    points = [[0.0, 0.0, 0.0, x, y, 0.0] for _ in range(33)]
    for a, b, h in ((11, 12, y - scale), (23, 24, y)):
        points[a][3:] = (x - 0.02, h, 0.9)
        points[b][3:] = (x + 0.02, h, 0.9)
    return points


class PlacementTest(unittest.TestCase):
    def test_seated_hip_drop_preserves_shared_horizontal_distances(self):
        a = [sample(0.3 + i * 0.01, 0.5) for i in range(10)]
        b = [sample(0.7, 0.5 + i * 0.025) for i in range(10)]
        (first, second), report = module.hip_paths([a, b], 1.5, 25, 100, 0.6)
        self.assertAlmostEqual(second[0][0] - first[0][0], 0.4 * 1.5 * 3)
        self.assertAlmostEqual(second[9][1] - second[0][1], -0.225 * 3)
        self.assertAlmostEqual(first[0][1], first[-1][1])
        self.assertEqual(report["origin_source_frames"][0], 100)

    def test_gaps_do_not_turn_into_observations(self):
        a = [sample(0.2, 0.5)] * 18
        b = [None] + [sample(0.6, 0.4)] * 3 + [None] * 9 + [sample(0.7, 0.6)] * 3 + [None] * 2
        paths, evidence = module.hip_paths([a, b], 1, 25, 8, 0.5)
        self.assertIsNotNone(paths)
        self.assertEqual(evidence["observed_hip_frames"], [18, 6])
        self.assertEqual(
            evidence["gaps"][1],
            [
                {"source_range": [8, 8], "method": "held_at_observation"},
                {"source_range": [12, 20], "method": "long_gap_linear_estimate"},
                {"source_range": [24, 25], "method": "held_at_observation"},
            ],
        )
        self.assertEqual(paths[1][0], paths[1][1])

    def test_no_shared_frame_and_low_confidence_hips(self):
        row = sample(0.3, 0.4)
        row[23][5] = 0.1
        paths, evidence = module.hip_paths(
            [[row, None, sample(0.2, 0.4)], [sample(0.7, 0.5), None, None]], 1, 25, 0, 0.5
        )
        self.assertIsNone(paths)
        self.assertEqual(evidence["simultaneous_hip_frames"], 0)
        self.assertEqual(evidence["reason"], "insufficient_common_hips")

    def test_common_hips_without_observed_torso_scale(self):
        a, b = sample(0.2, 0.4), sample(0.7, 0.5)
        for row in (a, b):
            row[11][5] = 0.1
        paths, evidence = module.hip_paths([[a] * 3, [b] * 3], 1, 25, 0, 0.5)
        self.assertIsNone(paths)
        self.assertEqual(evidence["simultaneous_hip_frames"], 3)
        self.assertEqual(evidence["reason"], "unreliable_projected_torso_length")


if __name__ == "__main__":
    unittest.main()
