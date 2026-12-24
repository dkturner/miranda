import unittest
import torch

from miranda_motor.marker_policy import MarkerMotor, N_OBS
from miranda_motor.walk_prior import WalkPrior
from miranda_motor.walk_memory import WalkMemory


class PriorTests(unittest.TestCase):
    def test_memory_conditions_on_measured_state_and_falls_back_beyond_examples(self):
        x = torch.zeros(12,N_OBS)
        x[6:,:164] = 1.
        y = torch.cat((torch.zeros(6,3), torch.ones(6,3)))
        memory = WalkMemory.fit(x,y,torch.arange(6).repeat(2))
        q = x[[0,6,6]]
        out = memory(q, torch.tensor([3,3,20]), torch.full((3,3), -.4))
        torch.testing.assert_close(out[0], torch.zeros(3), atol=.015, rtol=0.)
        torch.testing.assert_close(out[1], torch.ones(3), atol=.015, rtol=0.)
        torch.testing.assert_close(out[2], torch.full((3,), -.4))

    def test_measured_feedback_distinguishes_torso_rate_and_relaxed_knees(self):
        phase = torch.randn(48,6,3)*.05
        width = WalkPrior.readout_width(48,31)
        prior = WalkPrior(phase, torch.zeros(width,93), torch.zeros(16),
                          torch.zeros(93,dtype=torch.long), torch.arange(12).reshape(6,2),
                          torch.arange(6).reshape(2,3), torch.zeros(93,2), torch.zeros(93))
        obs = torch.zeros(2,N_OBS)
        obs[:,:3] = torch.tensor([0.,0.,-1.])
        obs[:,-18:] = phase[3].flatten()
        obs[1,6] = .12
        obs[1,40:71] = .18
        features = prior.features(obs)[0]
        self.assertEqual(features.shape, (2,width))
        self.assertGreater(float((features[1]-features[0]).abs().sum()), 1.)

    def test_plain_checkpoint_standing_and_trainable_walk_residual(self):
        torch.manual_seed(8)
        actor = MarkerMotor()
        plain = actor.state_dict()
        x = torch.randn(4, N_OBS)
        x[:, :3] = torch.tensor([0.,0.,-1.])
        x[:, -18:] = 0.
        prior_motion = torch.randn(48,6,3)*.07
        prior_motion[:,:,2] = 0.
        x[:2,-18:] = prior_motion[7].flatten()
        before = actor(x).detach()
        width = 48+31+6+8*2
        actor.prior = WalkPrior(prior_motion, torch.randn(width,93)*.02, torch.zeros(16),
                                torch.zeros(93,dtype=torch.long), torch.arange(12).reshape(6,2),
                                torch.arange(6).reshape(2,3), actor.feedback[-1].weight, actor.feedback[-1].bias)
        prediction = actor(x)
        torch.testing.assert_close(prediction[2:],before[2:],rtol=0,atol=0)
        self.assertFalse(torch.allclose(prediction[:2],before[:2]))
        expected = prediction.detach()
        prediction[:2].mean().backward()
        self.assertGreater(float(actor.feedback[-1].weight.grad.abs().sum()), 0.)
        renewed = MarkerMotor()
        renewed.load_state_dict(actor.state_dict())
        torch.testing.assert_close(renewed(x),expected,rtol=0,atol=0)
        renewed.load_state_dict(plain)
        self.assertIsNone(renewed.prior)
        torch.testing.assert_close(renewed(x),before,rtol=0,atol=0)
