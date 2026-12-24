from types import SimpleNamespace
import unittest

import torch

from miranda_motor.walk_effort import UpperBodyMotion


class UpperBodyMotionTests(unittest.TestCase):
    def setUp(self):
        self.dt = .02
        # Sites are reordered in the actual rig. Include an extra unused marker.
        names = ("knee.L", *reversed(UpperBodyMotion.markers))
        self.names = names
        self.clip = torch.zeros(2, 17, len(names), 3)
        self.clip[1, 7:, names.index("hand.L"), 0] = .06
        self.env = SimpleNamespace(dt=self.dt, sites=SimpleNamespace(names=names),
                                   clips=self.clip, site_ids=torch.arange(len(names)),
                                   offsets=torch.zeros(len(names), 3))
        self.metric = UpperBodyMotion(self.env)
        self.poses = torch.zeros(1, len(names), 7)
        self.poses[..., 6] = 1.

    def measure(self, sites, clip=0, tick=7):
        return self.metric.measure(self.poses, sites, torch.tensor([clip]), torch.tensor([tick])).item()

    def test_translation_and_reference_swing_cost_zero(self):
        sites = self.clip[1:2, 7].clone() + torch.tensor([.24, -.32, .07])
        self.assertEqual(self.measure(sites, clip=1), 0.)
        self.assertEqual(self.measure(sites, clip=1, tick=5), 0.)
        self.assertGreater(self.measure(sites, clip=0), .8)
        self.assertGreater(self.measure(sites, clip=1, tick=14), .8)

    def test_allowance_preserves_balance_and_charges_excess_in_physical_units(self):
        i = self.names.index("hand.R")
        sites = self.poses[..., :3].clone()
        sites[:, i, 0] = .3 * self.dt
        self.assertEqual(self.measure(sites), 0.)
        sites[:, i, 0] = 1.35 * self.dt
        self.assertAlmostEqual(self.measure(sites), 1./7**.5, places=6)

    def test_torso_turn_and_measured_marker_offsets(self):
        # A rapid turn moves both shoulders around the pelvis. Elbows/hands
        # moving together with their shoulder do not add arm-relative motion.
        sites = self.poses[..., :3].clone()
        for side, direction in ((".L", 1), (".R", -1)):
            for limb in ("hand", "elbow", "shoulder"):
                sites[:, self.names.index(limb+side), 1] = direction * 1.18 * self.dt
        self.assertAlmostEqual(self.measure(sites), (2./7)**.5, places=6)
        i = self.names.index("hand.R")
        self.env.offsets[i, 0] = .5
        self.metric = UpperBodyMotion(self.env)
        self.poses[:, i, 3:] = torch.tensor([0., 0., 1., 0.])
        sites = self.poses[..., :3].clone()
        sites[:, i, 0] = -.5
        self.assertEqual(self.measure(sites), 0.)
