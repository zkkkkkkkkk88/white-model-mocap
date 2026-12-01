import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender_addons/white_model_mocap"))
from independent_capture import BoxGuide, Crop, IndependentPair


def pose_in_view(crop, center, spine=20):
    """Create a known torso in source pixels, expressed in detector coordinates."""
    cx, cy = center
    points = np.tile([.11, -.32, .43, cx, cy, .95], (33, 1))
    points[:11, 4] -= spine
    points[[11, 12], 4] -= spine / 2
    points[[23, 24], 4] += spine / 2
    points[[11, 23], 3] -= 4
    points[[12, 24], 3] += 4
    points[:, 3:5] = (points[:, 3:5] - crop.origin) / crop.side
    return points.tolist()


class IndependentCaptureTests(unittest.TestCase):
    def test_guide_holds_endpoints_in_absolute_frame_numbers(self):
        a, b = [.1, .2, .4, .7], [.2, .1, .6, .8]
        guide = BoxGuide([{"frame": 12, "box": a}, {"frame": 18, "box": b}], 10, 20)
        np.testing.assert_allclose(guide.at(10), a)
        np.testing.assert_allclose(guide.at(15), np.mean([a, b], axis=0))
        np.testing.assert_allclose(guide.at(20), b)
        with self.assertRaises(ValueError):
            BoxGuide([{"frame": 12, "box": a}, {"frame": 12, "box": b}], 10, 20)

    def test_edge_crop_masks_rival_and_restores_normalized_uv_only(self):
        size = np.array([160, 80])
        frame = np.full((80, 160, 3), 230, np.uint8)
        crop = Crop(np.array([0, .05, .25, .55]), size, 100)
        image = crop.image(frame)
        self.assertTrue(np.all(image[0, 0] == 105))  # square extends off the picture
        self.assertTrue(np.all(image[50, 50] == 230))  # target
        self.assertTrue(np.all(image[50, -1] == 105))  # in-frame but outside mask
        sample = pose_in_view(crop, [20, 24])
        row = crop.restore(sample)
        np.testing.assert_allclose(row[15], [.11, -.32, .43, 20 / 160, 24 / 80, .95])

    def test_same_body_on_overlapping_guides_cannot_fill_both_subjects(self):
        box = [.1, .1, .7, .9]
        keys = [[{"frame": 3, "box": box}]] * 2
        track = IndependentPair([box, box], 160, 80, 24, keys, 3, 12)
        crops = [actor.crop(3) for actor in track.tracks]
        calls = []
        def detect(actor, image):
            calls.append(actor)
            return [pose_in_view(crops[actor], [64, 40])]
        frame = np.zeros((80, 160, 3), np.uint8)
        self.assertEqual(track.detect(frame, 3, detect), (None, None))
        self.assertEqual(calls, [0, 1])
        self.assertEqual(track.tracks[0].report()["observation_ranges"][0]["status"], "duplicate_rejected")

    def test_lost_track_rejects_reversed_shrunken_skeleton(self):
        pair = IndependentPair([[.1, .2, .4, .6], [.6, .2, .9, .6]], 160, 80, 25, None, 3, 12)
        actor = pair.tracks[0]
        frame = np.zeros((80, 160, 3), np.uint8)
        crop = actor.crop(3)
        initial = actor.proposal(crop, pose_in_view(crop, [40, 30], 24), frame, 3)
        self.assertIsNotNone(initial)
        actor.finish(initial, 3, crop, "observed")
        crop = actor.crop(6)
        self.assertIsNone(actor.proposal(crop, pose_in_view(crop, [42, 30], -11), frame, 6))
        self.assertIsNotNone(actor.proposal(crop, pose_in_view(crop, [42, 30], 20), frame, 6))


if __name__ == "__main__":
    unittest.main()
