"""Reach-transfer task tests. No Vulkan device or training checkpoint required."""

import unittest

import numpy as np
import torch

from miranda_motor.policy import N_OBS, Motor
from miranda_motor.rig import Rig
from miranda_motor.transfer import FEATURES, RADIUS_M, REACH, Reach


class TransferTests(unittest.TestCase):
    def setUp(self):
        rig = Rig()
        self.poses = torch.tensor(np.hstack((rig.centers, rig.quats)), dtype=torch.float32).repeat(
            6, 1, 1
        )
        self.goal = Reach(6, "cpu", rig)
        self.rng = np.random.default_rng(38)
        self.goal.reset(
            torch.arange(6),
            np.array([REACH] * 4 + [0, 4]),
            np.linspace(0.0, 1.0, 6),
            self.poses,
            self.rng,
        )

    def tick(self, finish=False, failed=False, dt=1 / 60):
        rate = torch.full((6,), 0.75)
        fail = torch.full((6,), failed)
        timeout = torch.full((6,), finish)
        ok = timeout.clone()
        ok[2] = False  # failed stand test
        return self.goal.step(self.poses, rate, fail, timeout, ok, dt)

    def test_stationary_target_and_passthrough(self):
        goal = self.goal
        initial = goal.target.clone()
        obs = goal.observe(self.poses)
        self.assertEqual(obs.shape, (6, FEATURES))
        self.assertTrue((obs[:4, 1:4].norm(dim=1) > RADIUS_M).all())
        self.assertEqual(obs[4:].count_nonzero(), 0)
        self.poses[:, :, :3] += 0.1
        torch.testing.assert_close(goal.target, initial)
        torch.testing.assert_close(goal.observe(self.poses)[:4, 1:7], obs[:4, 1:7] - 0.1)
        rate, fail, _, ok = self.tick(True)
        self.assertTrue((rate[4:] == 0.75).all())
        self.assertTrue(ok[4:].all())
        self.assertFalse(fail.any())
        self.assertFalse(ok[:4].any())

    def test_final_hold_standing_and_failure(self):
        goal = self.goal
        self.poses[:4, goal.palm, :3] = goal.target[:4]
        for _ in range(14):
            self.assertFalse(self.tick()[3].any())
        self.poses[1, goal.palm, 0] += 0.1
        self.poses[3, goal.palm, 0] = torch.nan
        rate, fail, _, ok = self.tick(True)
        self.assertEqual(ok.tolist(), [True, False, False, False, True, True])
        self.assertTrue(fail[3])
        self.assertEqual(rate[3], 0.0)
        self.assertTrue(torch.isfinite(rate).all())
        self.assertAlmostEqual(goal.metrics()["reach_hold_s"][0].item(), 0.25)
        self.assertEqual(goal.metrics()["reach_hold_s"][1], 0.0)

    def test_short_and_interrupted_hold(self):
        goal = self.goal
        self.poses[:4, goal.palm, :3] = goal.target[:4]
        for _ in range(20):
            self.tick()
        self.poses[0, goal.palm, 2] += 0.1
        self.tick()
        self.poses[0, goal.palm, 2] -= 0.1
        for _ in range(13):
            self.tick()
        self.assertFalse(self.tick(True)[3][0])
        self.assertFalse(self.tick(True, True)[3][1])

    def test_reset_is_local_and_base_rng_is_untouched(self):
        goal = self.goal
        self.poses[:4, goal.palm, :3] = goal.target[:4]
        self.tick()
        previous = goal.target.clone()
        rng_state = self.rng.bit_generator.state
        goal.reset(torch.tensor([1]), [0], [0.0], self.poses, self.rng)
        self.assertEqual(rng_state, self.rng.bit_generator.state)
        goal.reset(torch.tensor([3]), [REACH], [1.0], self.poses, self.rng)
        torch.testing.assert_close(goal.target[[0, 2]], previous[[0, 2]])
        self.assertTrue((goal.target[3] != previous[3]).any())
        self.assertFalse(goal.active[1])
        self.assertEqual(goal.ticks.tolist(), [1, 0, 1, 0, 0, 0])

    def test_transfer_update_preserves_base_actions(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(33)
            actor = Motor()
            obs = torch.zeros((6, N_OBS))
            obs[:, 0] = 1.0
            obs[:, -FEATURES:] = self.goal.observe(self.poses)
            before = actor(obs).detach()
            actor.transfer()
            optimizer = torch.optim.SGD(actor.parameters(), lr=0.1)
            optimizer.zero_grad()
            (actor(obs) - 0.1).square().mean().backward()
            optimizer.step()
            after = actor(obs).detach()
            self.assertFalse(torch.equal(after[:4], before[:4]))
            self.assertTrue(torch.equal(after[4:], before[4:]))


if __name__ == "__main__":
    unittest.main()
