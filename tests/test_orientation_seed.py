import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"blender_addons/white_model_mocap"))
from orientation_seed import choose_orientation, should_probe_orientation


def pose(nose, shoulders, hips):
    row = [[0.,0.,0.,0.,0.,0.] for _ in range(33)]
    for joint, point in ((0,nose),(11,shoulders),(12,shoulders),(23,hips),(24,hips)):
        row[joint][3:] = [*point,.94]
    return row


class OrientationSeedTests(unittest.TestCase):
    box = (.20,.26,.72,.70)
    standing = pose((.46,.24),(.45,.38),(.47,.61))
    left = pose((.245,.50),(.34,.475),(.585,.51))
    right = pose((.67,.48),(.585,.50),(.34,.47))
    bystander = pose((.64,.18),(.622,.29),(.635,.50))

    def choose(self, native=None, **rotated):
        return choose_orientation(self.box,1280,720,native,rotated)

    def test_uses_display_pixels_and_requires_a_region(self):
        self.assertTrue(should_probe_orientation(self.box,1280,720))
        self.assertFalse(should_probe_orientation(self.box,720,1280))
        self.assertFalse(should_probe_orientation(None,1280,720))

    def test_centered_upright_actor_in_loose_wide_box(self):
        self.assertEqual(self.choose(self.standing),"upright")

    def test_edge_of_background_torso_is_insufficient(self):
        self.assertIsNone(self.choose(self.bystander))
        self.assertEqual(self.choose(self.bystander,head_left=self.left),"head_left")

    def test_direction_and_ambiguity(self):
        self.assertEqual(self.choose(None,head_right=self.right),"head_right")
        self.assertIsNone(self.choose(None,head_right=self.left))
        self.assertIsNone(self.choose(self.standing,head_left=self.left))

    def test_unreliable_hips_cannot_establish_identity(self):
        sample = pose((.245,.50),(.34,.475),(.585,.51))
        sample[24][5] = .2
        self.assertIsNone(self.choose(None,head_left=sample))


if __name__=="__main__":
    unittest.main()
