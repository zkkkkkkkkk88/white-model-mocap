"""Run with Blender: blender -b --python-exit-code 1 --python tests/test_body_context.py."""

import math
from pathlib import Path
import sys
import unittest

from mathutils import Quaternion, Vector

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender_addons"))

from white_model_mocap.body_context import (
    LEG_PARTS, align_observed_knee, guide_non_upright, non_upright_mask, posture_summary,
    retain_leg_observations, retain_observed_leg_bends, torso_evidence,
)
from white_model_mocap.observations import observations


SIZE = (1280, 720)
UP = Vector((0, 0, 1))


def sample(world, screen=None):
    template = {
        0: (.0, -.1, .6), 7: (.09, 0, .58), 8: (-.09, 0, .58),
        11: (.22, 0, .40), 12: (-.22, 0, .40),
        23: (.18, 0, -.06), 24: (-.18, 0, -.06),
        25: (-.03, -.24, -.35), 26: (.03, .24, -.35),
        27: (-.19, -.25, -.65), 28: (.19, .25, -.65),
    }
    screen = world if screen is None else screen
    output = [[0,0,0,.5,.5,0] for _ in range(33)]
    for i, point in template.items():
        v = world @ Vector(point)
        p = screen @ Vector(point)
        output[i] = [v.x,-v.z,v.y,.5 + .34*p.x,.5 - .60*p.z,.96]
    return output


class PostureTests(unittest.TestCase):
    def test_corroborated_sideways_restores_full_rotation_and_keeps_leg_identity(self):
        tilted = Quaternion((0,1,0),math.radians(90))
        data = [sample(tilted) for _ in range(6)]
        evidence = [torso_evidence(row,SIZE) for row in data]
        frames = [observations(row,SIZE) for row in data]
        legs = {key: frames[2][key].copy() for key in LEG_PARTS}
        old_torso = frames[2]['torso']
        diagnostics = guide_non_upright(frames,evidence,fps=24,source_start=12)
        self.assertTrue(all(flag for flag,_ in evidence))
        self.assertTrue(old_torso is None or abs((old_torso@UP).z)>.5)
        self.assertLess(abs((frames[2]['torso']@UP).z),.01)
        self.assertGreater((frames[2]['torso']@UP).dot(tilted@UP),.99)
        self.assertEqual({key: frames[2][key] for key in LEG_PARTS},legs)
        self.assertEqual(diagnostics[0]['source_range'],[12,17])
        self.assertEqual(diagnostics[0]['reason'],'corroborated_non_upright_torso')

    def test_inverted_observed_pose_is_not_rejected_by_up_sign(self):
        inverted = Quaternion((0,1,0),math.pi)
        tilt,evidence = torso_evidence(sample(inverted),SIZE)
        self.assertTrue(tilt)
        self.assertIsNotNone(evidence)
        self.assertLess((evidence@UP).z,-.99)

    def test_disagreement_flags_gap_without_overwriting_leg_labels(self):
        data = sample(Quaternion(),Quaternion((0,1,0),math.pi/2))
        tilted,pose = torso_evidence(data,SIZE)
        frames = [{'torso':Quaternion(),'thigh.L':Vector((1,0,0))}]
        reports=guide_non_upright(frames,[(tilted,pose)],fps=24,source_start=5)
        self.assertEqual((tilted,pose),(True,None))
        self.assertIsNone(frames[0]['torso'])
        self.assertEqual(frames[0]['thigh.L'],Vector((1,0,0)))
        self.assertEqual(reports[0]['treatment'],'unresolved')

    def test_isolated_lateral_flip_remains_unresolved(self):
        angle_90 = Quaternion((0,1,0),math.pi/2)
        flip = Quaternion(angle_90 @ UP,math.pi) @ angle_90
        frames = [{'torso':None} for _ in range(7)]
        evidence = [(True,angle_90)]*3 + [(True,flip)] + [(True,angle_90)]*3
        reports=guide_non_upright(frames,evidence,fps=24,source_start=0)
        self.assertIsNone(frames[3]['torso'])
        self.assertEqual(reports[1]['reason'],'non_upright_orientation_uncertain')

    def test_world_bilateral_flip_opposed_by_projection_remains_unresolved(self):
        screen = Quaternion((0, 1, 0), math.pi / 2)
        world = Quaternion(screen @ UP, math.pi) @ screen
        self.assertEqual(torso_evidence(sample(world, screen), SIZE), (True, None))
        frames = [{"torso": screen}]
        reports = guide_non_upright(frames, [(True, None)], fps=24, source_start=0)
        self.assertEqual(frames[0]["torso"], screen)
        self.assertEqual(reports[0]["reason"], "non_upright_orientation_uncertain")

    def test_upright_pose_is_unchanged(self):
        standing = Quaternion()
        raw = sample(standing)
        self.assertEqual(torso_evidence(raw,SIZE),(False,None))
        frames = [observations(raw,SIZE)]
        self.assertEqual(guide_non_upright(frames,[(False,None)],fps=24,source_start=0),[])
        self.assertEqual(non_upright_mask([frames[0]['torso']],[],0),[False])

    def test_seated_or_brief_head_dip_does_not_trigger_posture_fallback(self):
        leaned=Quaternion((1,0,0),math.radians(24))
        raw=sample(leaned)
        for index in (0,7,8):
            raw[index][4]+=.09
        self.assertEqual(torso_evidence(raw,SIZE),(False,None))
        self.assertEqual(non_upright_mask([leaned],[],0),[False])

    def test_only_non_upright_frames_lose_walking_fallback(self):
        posture=Quaternion((0,1,0),math.pi/2)
        mask=non_upright_mask([Quaternion(),posture,posture,Quaternion()],[],20)
        original={key:[(0,-1,0)]*4 for key in LEG_PARTS}
        completion={key:[(0,0,-1)]*4 for key in LEG_PARTS}
        offsets=[Vector((0,0,.1)) for _ in range(4)]
        gait_ranges=[{'control':'knee.L','source_range':[20,23],'treatment':'inferred'}]
        report={}
        ranges=retain_leg_observations(completion,original,offsets,gait_ranges,report,mask,20)
        self.assertEqual([r['source_range'] for r in ranges],[[20,20],[23,23]])
        self.assertEqual(completion['shin.L'],[(0,0,-1),(0,-1,0),(0,-1,0),(0,0,-1)])
        self.assertAlmostEqual(offsets[0].z,.1)
        self.assertEqual(offsets[1].length,0)
        self.assertEqual(report['inferred_frames']['L'],2)
        self.assertEqual(posture_summary([],report)['upright_prior_suppressed_frames'],2)

    def test_leg_clearance_still_keeps_small_improvements(self):
        before={key:['raw']*3 for key in LEG_PARTS}
        adjusted={key:['edited']*3 for key in LEG_PARTS}
        review=[{'control':'legs','source_range':[11,11],'treatment':'corrected','reason':'opposite_leg_clearance'},
                {'control':'legs','source_range':[12,13],'treatment':'corrected','reason':'opposite_leg_clearance_neutralized'}]
        result=retain_observed_leg_bends(adjusted,before,review,[True,True,False],11)
        self.assertEqual(adjusted['thigh.R'],['edited','raw','edited'])
        self.assertEqual(result[1]['reason'],'observed_tilted_leg_clearance_unresolved')

    def test_thigh_twist_respects_anatomical_bound(self):
        base=Quaternion()
        lower=Vector((.5,.707,.5)).normalized()
        u,ambiguous=align_observed_knee(base,lower,Vector((0,0,1)))
        self.assertFalse(ambiguous)
        self.assertLessEqual(abs(u.angle),math.radians(42.01))
        self.assertGreater((u@Vector((0,0,1))).dot(lower),.69)
        u,ambiguous=align_observed_knee(base,Vector((0,.7,-.7)).normalized(),Vector((0,0,1)))
        self.assertTrue(ambiguous)
        self.assertEqual(u,base)


if __name__ == '__main__':
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(PostureTests)
    outcome=unittest.TextTestRunner(verbosity=2).run(suite)
    if not outcome.wasSuccessful():
        raise RuntimeError('posture regression failed')
