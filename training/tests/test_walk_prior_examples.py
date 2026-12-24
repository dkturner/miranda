import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from miranda_motor.course import LEVELS
from miranda_motor.tasks import WALK
from miranda_motor.walk_prior_training import demonstration_mask, fit_teacher


class WalkingPriorExamples(unittest.TestCase):
    def test_only_live_straight_frames_or_supported_local_transfer_are_admitted(self):
        h = torch.zeros(40, 3, 11)
        h[:, :, 0] = 1.
        h[:, :, 3] = h[:, :, 4] = torch.arange(40)[:, None] * .05 * .3
        h[:, :, 5:7] = 1.
        h[16:, 1, 1] = 3.
        h[:, 1, 2] = -1.
        h[:, 1, 8] = .8
        h[20:, 0, 0] = 0.
        y = torch.zeros(40, 3)
        y[:, 1] = .9
        l = torch.zeros_like(y)
        l[:, 2] = .4
        keep, transfer = demonstration_mask(h, y, l, .05)
        self.assertEqual(keep[:, 0].sum().item(), 20)
        self.assertFalse(keep[:, 2].any())
        self.assertTrue(torch.equal(keep[:, 1], transfer[:, 1]))
        self.assertEqual(keep[:, 1].nonzero().flatten().tolist(), list(range(10, 25)))

    def test_late_recovery_requires_full_survival_upright_posture_and_load(self):
        history = torch.zeros(8, 2, 11)
        history[:, :, 0] = 1.
        history[:, :, 5:8] = 1.
        history[7, 0, 7] = 0.
        far = torch.ones(8, 2)
        selected, _ = demonstration_mask(history, far, far, .5, torch.tensor([True, False]))
        self.assertEqual(selected.nonzero().tolist(), [[6, 0]])
        history[6, 0, 6] = .3
        selected, _ = demonstration_mask(history, far, far, .5, torch.tensor([True, False]))
        self.assertFalse(selected.any())

    def test_fits_both_physical_labels_and_reports_source_counts(self):
        x = torch.tensor([[1.], [2.]])
        y = x + 4.
        launch_x = torch.tensor([[3.]])
        launch_y = launch_x + 5.
        env = SimpleNamespace(lookahead_clips=torch.zeros(WALK*len(LEVELS)+1, 241, 3, 3),
                              place='cpu', lookahead_ticks=torch.tensor([1, 6, 15]), j=31,
                              actions=93, origin=torch.zeros(1, 3))
        prior = Mock()
        with (patch("miranda_motor.walk_prior_training.cycle_examples", return_value=(x, y, torch.tensor([0, 1]), 1)),
              patch("miranda_motor.walk_prior_training.WalkMemory.fit") as memory,
              patch("miranda_motor.walk_imitation.launch_examples", return_value=(launch_x, launch_y)),
              patch("miranda_motor.walk_prior_training.WalkPrior.create", return_value=prior)):
            fitted, summary = fit_teacher(None, env, 3, lambda: False)
        memory.assert_called_once()
        torch.testing.assert_close(memory.call_args.args[0], x)
        self.assertIs(fitted, prior)
        obs, action = prior.fit.call_args.args
        torch.testing.assert_close(obs, torch.cat((x, launch_x)))
        torch.testing.assert_close(action, torch.cat((y, launch_y)))
        self.assertEqual(summary, dict(teacher_frames=3, cycle_frames=2, launch_frames=1, transfer_frames=1))
