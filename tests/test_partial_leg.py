"""A missing ankle must not discard a sustained, visible hip-to-knee vector."""

import importlib.util
from pathlib import Path
import unittest


path = Path(__file__).resolve().parents[1] / "blender_addons/white_model_mocap/partial_leg.py"
spec = importlib.util.spec_from_file_location("partial_leg", path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def sample(knee_confidence, knee_y=0.6):
    points = [[0.0] * 6 for _ in range(33)]
    points[24][3:] = (0.7, 0.75, 0.98)
    points[26][3:] = (0.65, knee_y, knee_confidence)
    points[28][3:] = (0.62, 0.75, 0.22)
    return points


def weights(rows, accepted=None, aperture=(0, 0, 1, 1)):
    accepted = [True] * len(rows) if accepted is None else accepted
    return module.thigh_weights(rows, accepted, "R", (720, 576), aperture, 25)


class PartialLegTest(unittest.TestCase):
    def test_recovers_a_sustained_thigh_despite_missing_ankle(self):
        values = weights([sample(c) for c in (0.3, 0.4, 0.53, 0.57, 0.61, 0.64, 0.67)])
        self.assertEqual(values[:2], [0, 0])
        self.assertGreater(values[2], 0)
        self.assertEqual(values[-1], 1)
        self.assertEqual(values, sorted(values))

    def test_rejects_transient_and_persistently_weak_estimates(self):
        self.assertFalse(any(weights([sample(c) for c in (0.3, 0.8, 0.7, 0.3, 0.3)])))
        self.assertFalse(any(weights([sample(0.55)] * 6)))
        self.assertFalse(any(weights([sample(0.9)] * 6, [False] * 6)))

    def test_checks_visible_aperture_and_projected_span(self):
        row = sample(0.9)
        self.assertFalse(any(weights([row] * 6, aperture=(0, 0, 0.68, 1))))
        row[26][3:5] = (0.7, 0.75)
        self.assertFalse(any(weights([row] * 6)))


if __name__ == "__main__":
    unittest.main()
