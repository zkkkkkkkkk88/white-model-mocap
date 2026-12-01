"""Exercise the grounded leg solver inside Blender's numeric environment."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender_addons"))
from white_model_mocap.pair_ground_clearance import (
    _ANGLES,
    _headings,
    _penetration,
    _rotated,
)


class GroundedClearanceTests(unittest.TestCase):
    def test_horizontal_correction_clears_intersection_and_keeps_sole_height(self):
        pivot = np.array([0.0, 0.0, 0.65])
        leg = (np.array([0.46, 0.0, 0.3]), np.eye(3), np.array([0.24, 0.075, 0.3]))
        obstacle = (
            np.array([[0.52, 0.0, 0.32]]),
            np.eye(3)[None],
            np.array([0.2, 0.09, 0.3]),
        )
        positions, axes, radii = _rotated(leg, pivot)
        depth = _penetration((positions, axes, radii), obstacle)[:, 0]
        self.assertGreater(depth[_ANGLES == 0].item(), 0.1)
        self.assertTrue(np.any(depth == 0))
        np.testing.assert_allclose(
            positions[:, 2] - np.abs(axes[:, :, 2]) @ radii, 0, atol=1e-10
        )

    def test_brief_obstruction_has_continuous_entry_and_exit(self):
        base = 0.10 * (_ANGLES[:, None] ** 2 + _ANGLES**2)
        costs = [base.copy() for _ in range(9)]
        costs[4][_ANGLES < 30, :] += 1e8
        route = np.asarray(_headings(costs, True))
        self.assertGreaterEqual(route[4, 0], 30)
        np.testing.assert_equal(route[:, 1], 0)
        self.assertLessEqual(np.abs(np.diff(np.r_[0, route[:, 0], 0])).max(), 15)


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(GroundedClearanceTests)
    if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
        raise AssertionError("Grounded limb clearance tests failed")
