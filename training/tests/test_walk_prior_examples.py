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
        h[:, 0, 7] = .8
        h[20:, 0, 0] = 0.
        y = torch.zeros(40, 3)
        y[:, 1] = .9
        l = torch.zeros_like(y)
        l[:, 2] = .4
        keep, transfer = demonstration_mask(h, y, l, .05, pelvis_up=torch.ones_like(y),
                                            completed=torch.zeros(3, dtype=torch.bool),
                                            recovery_lanes=torch.zeros(3, dtype=torch.bool))
        self.assertEqual(keep[:, 0].sum().item(), 16)
        self.assertFalse(keep[:, 2].any())
        self.assertTrue(torch.equal(keep[:, 1], transfer[:, 1]))
        self.assertEqual(keep[:, 1].nonzero().flatten().tolist(), list(range(10, 25)))

    def test_late_recovery_requires_full_survival_upright_posture_and_load(self):
        history = torch.zeros(8, 2, 11)
        history[:, :, 0] = 1.
        history[:, :, 5:8] = 1.
        history[7, 0, 7] = 0.
        far = torch.ones(8, 2)
        endpoint = dict(pelvis_up=torch.ones(8, 2), completed=torch.ones(2, dtype=torch.bool),
                        recovery_lanes=torch.tensor([True, False]))
        selected, _ = demonstration_mask(history, far, far, .5, **endpoint)
        self.assertEqual(selected.nonzero().tolist(), [[6, 0]])
        history[6, 0, 6] = .3
        selected, _ = demonstration_mask(history, far, far, .5, **endpoint)
        self.assertFalse(selected.any())

    def test_rejects_onsets_of_pelvic_tilt_height_loss_and_flight_and_past_resets(self):
        h = torch.zeros(16, 5, 11)
        h[:, :, 0] = 1
        h[:, :, 5:8] = 1
        pelvis = torch.ones(16, 5)
        pelvis[7, 0] = .55
        h[7, 1, 5] = .88
        h[5:10, 2, 7] = 0.
        h[7, 3, 0] = 0.  # A physically reset lane appears upright again.
        far = torch.zeros_like(pelvis)
        keep, _ = demonstration_mask(h, far, far, .05, pelvis_up=pelvis,
                                     completed=torch.tensor([False, False, False, False, True]),
                                     recovery_lanes=torch.zeros(5, dtype=torch.bool))
        self.assertFalse(keep[4:8, 0].any())
        self.assertFalse(keep[8, 0])  # Command input still had the tilted pelvis.
        self.assertFalse(keep[4, 1])
        self.assertFalse(keep[4, 2])
        self.assertFalse(keep[3:, 3].any())
        self.assertTrue(keep[:-4, :3][0].all())
        self.assertFalse(keep[-3:, :3].any())
        self.assertTrue(keep[:, 4].all())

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
