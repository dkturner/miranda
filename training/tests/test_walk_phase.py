import unittest

import torch
from torch import nn

from miranda_motor.marker_policy import MarkerMotor, N_OBS
from miranda_motor.walk_prior import WalkPrior


class FixedMemory(nn.Module):
    def forward(self, obs, phase, linear):
        return torch.ones_like(linear)


class PhaseTests(unittest.TestCase):
    def make_prior(self):
        torch.manual_seed(56)
        motion = torch.randn(150, 6, 3)*.05
        motion[:, :, 2] = 0.
        width = 150 + 31 + 6 + 8*7
        return WalkPrior(motion, torch.zeros(width, 93), torch.zeros(16),
                         torch.zeros(93, dtype=torch.long), torch.arange(12).reshape(6, 2),
                         torch.arange(6).reshape(2, 3), torch.zeros(93, 2), torch.zeros(93))

    def test_search_lanes_and_deployed_actor_share_phase_offsets(self):
        prior = self.make_prior()
        x = torch.zeros(3, N_OBS)
        x[:, 2] = -1.
        x[:2, -18:] = prior.motion[[12, 41]].flatten(1)
        hidden = torch.zeros(3, 2)
        p = prior.search_parameters()
        p[16] = .5
        for memory in (None, FixedMemory()):
            prior.memory = memory
            prior.set_search_parameters(torch.zeros_like(p))
            baseline = prior.correction(x, hidden)
            tested = prior.correction(x, hidden, p.expand(3, -1))
            prior.set_search_parameters(p)
            torch.testing.assert_close(prior.correction(x, hidden), tested, rtol=0, atol=0)
            delta = tested - baseline
            self.assertEqual(float(delta[0].abs().sum() + delta[2].abs().sum()), 0.)
            self.assertGreater(float(delta[1, prior.phase_channels[0]]), .4)
            self.assertEqual(int(delta.count_nonzero()), 1)
            proposals = torch.stack((p, torch.zeros_like(p), p))
            torch.testing.assert_close(prior.correction(x, hidden, proposals), baseline)

    def test_old_and_new_checkpoints_have_identical_optimizer_parameter_layout(self):
        prior = self.make_prior()
        actor = MarkerMotor()
        prior.anchor_weight = actor.feedback[-1].weight.detach().clone()
        prior.anchor_bias = actor.feedback[-1].bias.detach().clone()
        actor.prior = prior
        names = [k for k, _ in actor.named_parameters()]
        old = actor.state_dict()
        self.assertNotIn("prior.phase_offsets", old)
        p = prior.search_parameters()
        p[-1] = .25
        prior.set_search_parameters(p)
        fresh = MarkerMotor()
        fresh.load_state_dict(actor.state_dict())
        torch.testing.assert_close(fresh.prior.phase_offsets, prior.phase_offsets)
        self.assertEqual(names, [k for k, _ in fresh.named_parameters()])
        fresh.load_state_dict(old)
        self.assertIsNone(fresh.prior.phase_offsets)
        self.assertTrue(torch.equal(fresh.prior.search_parameters()[16:], torch.zeros_like(p[16:])))


if __name__ == "__main__":
    unittest.main()
