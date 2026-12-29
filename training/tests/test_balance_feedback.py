"""Shared training learns from the calibrated reflex while old policies replay unchanged."""
import unittest

import torch

from miranda_motor import ppo
from miranda_motor.marker_policy import (
    BalanceFeedback, MarkerAgent, MarkerMotor, CONTACT_OFFSET, MARKER_OFFSET, N_OBS,
)
from miranda_motor.rig import Rig


class BalanceFeedbackTests(unittest.TestCase):
    def test_learning_starts_at_calibration_and_has_independent_leg_outputs(self):
        feedback = BalanceFeedback()
        obs = torch.zeros(3, N_OBS)
        action = torch.zeros(3, 93)
        action[:, 62:] = -1.
        for i, sole in enumerate(feedback.soles[::3]):
            obs[i, CONTACT_OFFSET + sole * 3 + 2] = 1.
        initial = feedback(obs, action)
        feedback.enable_learning()
        torch.testing.assert_close(feedback(obs, action), initial, rtol=0, atol=0)
        with torch.no_grad():
            # The last three features are left load, right load and bias.
            feedback.reflex[::2, -3] = 4.
            feedback.reflex[1::2, -2] = 4.
        output = feedback(obs, action)
        change = output - initial
        _, drive, tension = change.chunk(3, dim=1)
        self.assertTrue((drive[:2, feedback.ankles].diagonal() > .24).all())
        self.assertTrue((drive[:2, feedback.roll].diagonal() > .24).all())
        for j, side in zip(feedback.legs, feedback.side):
            self.assertGreater(tension[side, j], .29)
            self.assertEqual(tension[1 - side, j], 0.)
        self.assertEqual(int(torch.count_nonzero(change[2])), 0)
        self.assertEqual(int(torch.count_nonzero(change.reshape(3, 3, -1)[:, :, Rig().arm_joints])), 0)

    def test_upgrade_and_resume_keep_adam_moments_and_learned_reflex(self):
        agent = MarkerAgent()
        old = ppo.optimizer(agent, 1.e-6)
        for p in (agent.actor.logstd, agent.critic[0].bias):
            p.grad = torch.ones_like(p)
        old.step()
        saved = old.state_dict()
        agent.actor.enable_balance()
        opt = ppo.optimizer(agent, 1.e-6)
        ppo.restore_optimizer(opt, saved)
        for p in (agent.actor.logstd, agent.critic[0].bias):
            torch.testing.assert_close(opt.state[p], old.state[p])
        reflex = agent.actor.balance.reflex
        self.assertNotIn(reflex, opt.state)
        self.assertTrue(any(p is reflex for p in ppo.actor_parameters(opt)))
        opt.zero_grad(set_to_none=True)
        obs = torch.zeros(3, N_OBS)
        action = torch.zeros(3, 93)
        action[:, 62:] = -1.
        agent.actor.balance(obs, action).sum().backward()
        opt.step()
        self.assertTrue((reflex.detach().norm(dim=1) > 0).all())
        agent.actor.enable_balance()
        agent.actor.load_state_dict(agent.actor.state_dict())
        self.assertIs(reflex, agent.actor.balance.reflex)
        restored = MarkerAgent()
        restored.actor.load_state_dict(agent.actor.state_dict())
        resumed = ppo.optimizer(restored, 1.e-6)
        ppo.restore_optimizer(resumed, opt.state_dict())
        torch.testing.assert_close(restored.actor.balance.reflex, reflex)
        torch.testing.assert_close(resumed.state[restored.actor.balance.reflex], opt.state[reflex])

    def test_correction_preserves_arms_and_ignores_common_translation(self):
        feedback = BalanceFeedback(-.4, 5., 1., .5)
        obs = torch.zeros(4, N_OBS)
        obs[1, MARKER_OFFSET:MARKER_OFFSET + 60:3] = .3
        obs[1, MARKER_OFFSET + 1:MARKER_OFFSET + 60:3] = .25
        obs[2, 4] = -.2
        obs[3, MARKER_OFFSET + 3 * feedback.pelvis + 1] = .3
        action = torch.zeros(4, 93)
        action[:, 62:] = -1.
        out = feedback(obs, action)
        torch.testing.assert_close(out[0], out[1])
        ref, drive, tension = out.chunk(3, dim=1)
        torch.testing.assert_close(ref, action[:, :31])
        torch.testing.assert_close(drive[:, feedback.ankles], torch.tensor(
            [[0., 0.], [0., 0.], [.2, .2], [.5, .5]]))
        self.assertTrue((tension[:, feedback.legs] == -.4).all())
        self.assertTrue((tension[:, Rig().arm_joints] == -1.).all())

    def test_loading_standard_policy_removes_calibration(self):
        actor = MarkerMotor()
        standard = actor.state_dict()
        x = torch.randn(3, N_OBS)
        with torch.no_grad():
            before = actor(x)
            actor.balance = BalanceFeedback(-.4, 5., 1., .5)
            calibrated = actor.state_dict()
            expected = actor(x)
            self.assertFalse(torch.equal(before, expected))
            actor.load_state_dict(standard)
            self.assertIsNone(actor.balance)
            torch.testing.assert_close(actor(x), before)
            actor.load_state_dict(calibrated)
            torch.testing.assert_close(actor(x), expected)
