import unittest

import torch
from torch import nn

from miranda_motor.physical_validation import scale_commands, scale_head, target_score, stepping_score


class Handoff(unittest.TestCase):
    def test_saved_head_reproduces_trial_without_reactivating_released_muscles(self):
        actor = nn.Module()
        actor.feedback = nn.Sequential(nn.Linear(5, 12))
        with torch.no_grad():
            actor.feedback[-1].weight[8:].zero_()
            actor.feedback[-1].bias[8:] = torch.tensor([-1., -1.5, .2, .7])
        obs = torch.randn(3, 5)
        initial = actor.feedback(obs).detach()
        expected = scale_commands(initial, .025)
        scale_head(actor, .025)
        torch.testing.assert_close(actor.feedback(obs), expected)
        torch.testing.assert_close(expected[:, 8:], initial[:, 8:])

    def test_paired_tracking_needs_both_commands_to_succeed(self):
        # Matched resets: ideal, dead standing lane, runaway standing lane,
        # both frozen, and dead walking lane.
        goal = torch.full((5,), .2)
        walk = torch.tensor([.2, .2, .2, 0., .2])
        stand = torch.tensor([0., 0., .5, 0., 0.])
        walking = target_score(walk, goal, goal, torch.tensor([1, 1, 1, 1, 0]).bool())
        stationary = target_score(stand, torch.zeros_like(goal), goal, torch.tensor([1, 0, 1, 1, 1]).bool())
        torch.testing.assert_close(walking * stationary, torch.tensor([1., 0., 0., 0., 0.]))

    def test_sustained_landings_require_progress_and_survival(self):
        goal = torch.full((5,), .48)
        forward = torch.tensor([.48, .24, .48, 0., -.48])
        steps = torch.tensor([2., 1., 3., 5., 2.])
        alive = torch.tensor([True, True, False, True, True])
        torch.testing.assert_close(stepping_score(steps, forward, goal, alive),
                                   torch.tensor([1., .25, 0., 0., 0.]))
