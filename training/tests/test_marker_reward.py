import unittest

import torch

from miranda_motor.marker_reward import tracking_rate, locomotion_rate


class MarkerRewardTests(unittest.TestCase):
    def test_large_errors_remain_distinguishable(self):
        distances = torch.tensor([[0.], [.3], [.5], [1.0], [1.25]])
        score = tracking_rate(distances, torch.tensor([.07]))
        self.assertEqual(float(score[0]), 1.)
        self.assertTrue((score[:-1] > score[1:]).all())
        self.assertGreater(float(score[3] - score[4]), .01)

    def test_forward_credit_requires_closing_error_and_support(self):
        # Reference is 0.5 m forward. Idle, forward, backward, airborne,
        # overshooting and a qualified advancing strike are measured separately.
        actual = torch.zeros(6, 3, 3)
        goal = actual.clone()
        goal[:, :, 1] = -.5
        actual[4, :, 1] = -.7
        state = dict(speed=torch.tensor([0., .3, -.3, .3, .3, .3]),
                     up=torch.ones(6), contact=torch.ones(6, 2, dtype=torch.bool))
        state["contact"][3] = False
        strike = torch.tensor([0., 0., 0., 0., 0., 1.])
        rate = locomotion_rate(torch.ones(6), actual, goal, 0, [1, 2], state, strike, 1/60)
        self.assertGreater(rate[1], rate[0])
        self.assertLess(rate[2], rate[0])
        self.assertAlmostEqual(float(rate[3]), float(rate[0]))
        self.assertLess(rate[4], rate[0])
        self.assertAlmostEqual(float((rate[5] - rate[1]) / 60), .06, places=6)
