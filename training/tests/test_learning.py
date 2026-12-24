import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from miranda_motor import ppo
from miranda_motor.clips import initialise, labels, support
from miranda_motor.course import Course
from miranda_motor.muscle import Pairs
from miranda_motor.policy import N_OBS, Agent
from miranda_motor.rig import Rig
from miranda_motor.runner import load, portable, save


class MotorTests(unittest.TestCase):
    def test_stiffening_and_release(self):
        rig = Rig()
        j = rig.index("lowerleg01.L")
        p = Pairs(rig, 4, "cpu")
        raw = p.last.clone()
        raw[:, 2 * p.width :] = torch.tensor([-1.0, -0.5, 0.0, 0.50])[:, None]
        p.set_target(raw, torch.zeros_like(p.exc))
        x = torch.zeros_like(p.active)
        for _ in range(100):
            cmd, cost = p.forces(x)
        torch.testing.assert_close(cmd[:, j], torch.zeros(4))
        x[:, j, 0] = 0.01
        torque, w = p.forces(x)
        restoring = -torque[:, j] * p.capacity[j]
        self.assertEqual(float(restoring[0]), 0.0)
        self.assertTrue((restoring.diff() > 0.0).all())
        self.assertTrue((cost[:, j].diff() > 0.0).all())

    def test_signed_drive_and_filter(self):
        p = Pairs(Rig(), 2, "cpu")
        raw = p.last.clone()
        raw[:, p.width : 2 * p.width] = torch.tensor([1.0, -1.0])[:, None]
        p.set_target(raw, torch.zeros_like(p.exc))
        act, _ = p.forces(torch.zeros_like(p.active))
        self.assertTrue((act[0] > 0).all() and (act[1] < 0).all())
        self.assertTrue((p.active < p.exc).all())

    def test_gae_cuts(self):
        reward = torch.tensor([[1.0, 1.0], [99.0, 2.0]])
        done = torch.tensor([[True, False], [False, True]])
        adv = ppo.advantages(
            reward, torch.zeros_like(reward), done, torch.tensor([5.0, 12.0]), 1.0, 1.0
        )
        torch.testing.assert_close(adv, torch.tensor([[1.0, 3.0], [104.0, 2.0]]))

    def test_gates_and_lane_mix(self):
        c = Course()
        rng = np.random.default_rng(1)
        good = dict(success=0.875, reward_per_s=0.8)
        bad = dict(success=0.5, reward_per_s=0.5)
        for _ in range(3):
            self.assertFalse(c.record([good] * len(c.checks()))[1])
            self.assertTrue(c.record([good] * len(c.checks()))[1])
        self.assertEqual(c.current, (1, 0.0))
        tasks, levels = c.sample(32, rng)
        self.assertEqual((tasks == 1).sum(), 24)
        self.assertEqual(set(levels[tasks == 0]), {0.0, 0.5, 1.0})
        self.assertEqual(c.sample(32, rng, [0, 9])[0].tolist(), [0, 1])
        self.assertFalse(c.record([good, bad, good, good])[1])
        self.assertEqual(c.streak, 0)
        for _ in range(24):
            c.record([good] * len(c.checks()))
        self.assertTrue(c.complete)
        self.assertTrue((Course("adapter").sample(10, rng)[0] == 5).all())

    def test_walk_rehearses_and_protects_each_crouch_depth(self):
        c = Course()
        c.restore(dict(stage=6, streak=1, best=1.0))
        self.assertEqual(c.streak, 0)
        rng = np.random.default_rng(7)
        shallow = (1, 0.0)
        checks = c.checks()
        self.assertEqual(set(checks[1:]), {(s, d) for s in (0, 1) for d in (0., .5, 1.)})
        good = dict(success=1., reward_per_s=1.)
        results = [good.copy() for _ in checks]
        results[checks.index(shallow)]["success"] = 0.
        for _ in range(2):
            self.assertFalse(c.record(results)[1])
        before = c.sample(64, rng)
        counts = list(zip(*before))
        self.assertEqual(set(counts), set(checks))
        self.assertGreater(counts.count(shallow), counts.count((1, 1.)))
        self.assertEqual(counts.count((2, 0.)), 35)
        # Partial episode resets keep the reserved current-command lanes.
        self.assertEqual(tuple(x.item() for x in c.sample(64, rng, [63])), (2, 0.))
        for n in (1, 2):
            seen = set()
            for _ in range(200):
                seen.update(zip(*c.sample(n, rng)))
            self.assertEqual(seen, set(checks))
        resumed = Course()
        resumed.restore(vars(c))
        self.assertEqual(resumed.weak_commands, [shallow])
        self.assertFalse(c.record([good] * len(checks))[1])
        self.assertTrue(c.record([good] * len(checks))[1])

    def test_base_requires_all_fifteen(self):
        c = Course()
        c.stage = 14
        self.assertEqual(len(set(c.checks())), 15)
        result = [dict(success=1.0, reward_per_s=0.9) for _ in range(15)]
        result[4]["success"] = 0.625
        c.record(result)
        self.assertFalse(c.record(result)[1])
        result[4]["success"] = 1.0
        self.assertFalse(c.record(result)[1])
        self.assertTrue(c.record(result)[1])

    def test_clips_and_checkpoint(self):
        a = Agent()
        err = initialise(a.actor)
        self.assertLess(max(err.values()), 0.13)
        r = Rig()
        p = Pairs(r, 1, "cpu")
        _, y = labels(r, 1, 1.0)
        target = y[:, : p.width] * p.span
        self.assertTrue((target >= p.lo).all() and (target <= p.hi).all())
        t = np.linspace(0.5, 4, 400)
        loads = support(t, np.ones_like(t), True)
        self.assertTrue((loads.sum(-1) == 0).any())
        self.assertTrue((loads >= 0).all())
        obs = torch.zeros(10, N_OBS)
        obs[:, :5] = torch.eye(5).repeat(2, 1)
        obs[:, 6] = torch.linspace(0.0, 1.0, len(obs))
        obs[5:, 5] = 1.0
        with tempfile.TemporaryDirectory() as td:
            name = Path(td) / "test.pt"
            save(portable(a, "initial"), name)
            b = Agent()
            load(name, b)
            torch.testing.assert_close(a.actor(obs), b.actor(obs), rtol=0, atol=0)
            self.assertTrue(torch.isfinite(b.actor(obs)).all())

    def test_timing_diagnostic_has_no_sensory_access(self):
        from miranda_motor.runner import phase_only

        agent = Agent()
        initialise(agent.actor)
        obs = torch.zeros(2, N_OBS)
        obs[:, 0] = 1.0
        obs[:, 6] = 0.25
        obs[1, 13:] = 0.3
        before = agent.actor(obs)
        self.assertFalse(torch.equal(*before))
        ablated = phase_only(agent.actor)(obs)
        torch.testing.assert_close(ablated[0], ablated[1], rtol=0, atol=0)
        torch.testing.assert_close(before, agent.actor(obs))

    def test_ppo_updates_and_retention(self):
        torch.manual_seed(1)
        obs = torch.randn(48, N_OBS) * 0.1
        obs[:, :5] = torch.eye(5)[torch.arange(48) % 5]
        obs[:, 5:7] = torch.rand(48, 2)
        obs[:, -8:] = 0.0
        a = Agent()
        initialise(a.actor)
        before = a.actor(obs).detach()
        base_dist = a.actor.distribution(obs).stddev.detach()
        a.actor.transfer()
        adapt = obs.clone()
        adapt[:, -8] = 1.0
        with torch.no_grad():
            d = a.actor.distribution(adapt)
            act = d.sample()
            batch = (adapt, act, d.log_prob(act), torch.randn(48), torch.ones(48), d.mean, d.stddev)
        result = ppo.update(a, ppo.optimizer(a, 1.0e-5), batch)
        self.assertGreater(result["kl"], 0.0)
        self.assertTrue(torch.equal(before, a.actor(obs)))
        self.assertTrue(torch.equal(base_dist, a.actor.distribution(obs).stddev))
        self.assertFalse(torch.equal(before, a.actor(adapt)))


if __name__ == "__main__":
    unittest.main()
