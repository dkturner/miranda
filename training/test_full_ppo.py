"""CPU-only tests for independent full-control PPO. No simulation needed."""

import io
import unittest

import numpy as np
import torch
from torch import nn

from training.full_ppo import (
    DT,
    GAMMA,
    KL_LIMIT,
    LAMBDA,
    Rollout,
    gae,
    kl_divergence,
    log_prob,
)


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.actor = nn.Linear(2, 67)
        self.critic = nn.Linear(2, 1)
        self.log_std = nn.Parameter(torch.full((67,), -5.0))

    def forward(self, x):
        return self.actor(x), self.critic(x).squeeze(-1)


class Lanes:
    """One fall, one invalid tick and one continuing lane. Reuse observation storage."""

    batch, place = 3, torch.device("cpu")

    def __init__(self):
        self.obs = torch.zeros(self.batch, 2)
        self.t = 0
        self.resets = []
        self.actions = []

    def observe(self):
        return self.obs

    def act(self, raw, noise_percent, generator):
        self.actions.append(raw.clone())
        raw.clamp_(0, 1)
        self.obs.add_(DT + noise_percent * torch.rand(self.obs.shape, generator=generator))
        self.t += 1
        self.valid = torch.tensor([True, self.t != 2, True])
        self.work_j, self.hold_j = torch.ones(self.batch), torch.full((self.batch,), 1.0)
        if self.t == 2:
            self.work_j[1] = float("nan")
        return torch.full((self.batch,), DT), torch.tensor([self.t == 1, False, False])

    def reset(self, tilts, instances):
        assert tilts.shape == (len(instances), 2)
        assert np.abs(tilts).max() <= 0.035
        self.resets.append(instances)
        self.obs[instances] = torch.tensor(tilts, dtype=torch.float32)
        self.valid[instances] = True


class PPOTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(381)

    def test_density_and_kl(self):
        old, new, raw = torch.randn(3, 7, 67, dtype=torch.float64)
        a, b = torch.randn(2, 67, dtype=torch.float64) * 0.25
        p = torch.distributions.Normal(old, a.exp())
        q = torch.distributions.Normal(new, b.exp())
        torch.testing.assert_close(log_prob(raw, old, a), p.log_prob(raw).sum(-1))
        torch.testing.assert_close(
            kl_divergence(old, a, new, b), torch.distributions.kl_divergence(p, q).sum(-1).mean()
        )

    def test_gae_stops_at_fall_and_bootstraps_live(self):
        rewards = torch.tensor([[-2.0, 1.0], [1.0, 2.0]])
        values = torch.tensor([[1.0, 2.0], [100.0, 3.0]])
        done = torch.tensor([[True, False], [False, True]])
        got = gae(rewards, values, done, torch.tensor([5.0, 500.0]))
        expected = torch.tensor(
            [[-3.0, 1.0 - 2.0 + GAMMA * (3.0 - LAMBDA)], [1.0 - 100.0 + GAMMA * 5.0, -1.0]]
        )
        torch.testing.assert_close(got, expected)

    def test_collection(self):
        env, actor = Lanes(), TinyModel()
        data, metrics = Rollout(env, 123, noise=0.5, energy_weight=50)._collect(actor, 4)
        obs, raw, mean, lp, _, returns, adv = data
        self.assertEqual(env.resets, [[0], [1]])
        self.assertEqual((metrics["falls"], metrics["invalid"]), (1, 1))
        self.assertEqual(metrics["effort_clip_fraction"], 1.0)
        self.assertAlmostEqual(metrics["penalty_per_s"], 11 * 0.5 / 12, places=5)
        self.assertAlmostEqual(
            metrics["reward_per_s"], (10 * DT - 11 * 0.5 * DT - 4) / (12 * DT), places=5
        )
        self.assertTrue(torch.isfinite(adv).all())
        self.assertAlmostEqual(float(returns[0]), -2 - 0.5 * DT, places=5)
        self.assertAlmostEqual(float(returns[4]), -2, places=5)
        torch.testing.assert_close(obs[:3], torch.zeros(3, 2))
        torch.testing.assert_close(raw, torch.cat(env.actions))
        torch.testing.assert_close(lp, log_prob(raw, mean, actor.log_std))

    def test_update_and_resume_on_fresh_world(self):
        actor = TinyModel()
        rollout = Rollout(Lanes(), 246, noise=0.1, energy_weight=0.05)
        old = actor.actor.weight.detach().clone()
        opt = torch.optim.Adam(actor.parameters(), lr=0.05)  # force KL backtracking
        report = rollout.update(actor, opt, steps=8, minibatch=24)
        self.assertTrue(torch.isfinite(torch.tensor(list(report.values()))).all())
        self.assertEqual(report["samples"], 24)
        self.assertLess(report["initial_log_ratio_error"], 0.01)
        self.assertLess(report["min_step_scale"], 1.0)
        self.assertLessEqual(report["kl"], KL_LIMIT + 1e-6)
        self.assertFalse(torch.equal(old, actor.actor.weight))
        f = io.BytesIO()
        torch.save(rollout.state_dict(), f)
        f.seek(0)
        resumed = Rollout(Lanes(), 912, noise=0.1, energy_weight=0.05)
        resumed.load_state_dict(torch.load(f, weights_only=True))
        rollout.env = Lanes()
        a, _ = rollout._collect(actor, steps=5)
        b, _ = resumed._collect(actor, steps=5)
        for left, right in zip(a, b):
            torch.testing.assert_close(left, right, rtol=0, atol=0)
        self.assertTrue(
            torch.equal(
                torch.randperm(16, generator=rollout.batch_rng),
                torch.randperm(16, generator=resumed.batch_rng),
            )
        )


if __name__ == "__main__":
    unittest.main()
