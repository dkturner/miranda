import unittest

import torch

from miranda_motor.walk_metrics import Pace, walking_score


class WalkingMeasures(unittest.TestCase):
    def test_partial_blocks_and_first_fall(self):
        # Two 0.25 s blocks following a 0.25 s ramp; the second lane falls
        # halfway through the first block, then receives unrelated reset data.
        pace = Pace(torch.zeros(2), .125, .25)
        first = torch.tensor([0., 0.])
        for tick in range(1, 7):
            live = torch.tensor([True, tick <= 3])
            first += torch.tensor([.125 if tick <= 4 else 0., .25 if tick <= 3 else 99.])
            pace.step(tick, first, torch.full((2,), tick*.125), live)
        speed, requested, rmse = pace.results()
        torch.testing.assert_close(speed, torch.tensor([.5, 2.]))
        torch.testing.assert_close(requested, torch.ones(2))
        torch.testing.assert_close(rmse, torch.tensor([.5**.5, 1.]))
        torch.testing.assert_close(pace.elapsed, torch.tensor([.5, .125]))

    def test_walk_specific_four_steps_outrank_a_forward_fall(self):
        baseline = dict(controlled_walk=0., four_touchdowns=0., three_touchdowns=0.,
                        two_touchdowns=.75, completed_clip=0., clip_fraction=.5,
                        pace_rmse_m_s=1., marker_error_m=.25)
        stand = dict(baseline, two_touchdowns=0.)
        walked = dict(baseline, controlled_walk=.5, four_touchdowns=.75, three_touchdowns=1.,
                      two_touchdowns=1., completed_clip=.5, clip_fraction=.8, pace_rmse_m_s=.2)
        self.assertGreater(walking_score(walked, stand), walking_score(baseline, stand))
        self.assertGreater(walking_score(walked, stand), walking_score(walked, walked))
        staying_still = dict(stand, clip_fraction=1., completed_clip=1., pace_rmse_m_s=.3)
        self.assertGreater(walking_score(baseline, stand), walking_score(staying_still, stand))
