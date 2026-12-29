"""Shared marker training uses physical trajectories and a bounded PPO gradient."""
import copy
import unittest

import torch
from torch import nn
from torch.distributions import Independent, Normal

from miranda_motor import ppo
from miranda_motor.marker_policy import MarkerMotor, N_OBS


class Motor(nn.Linear):
    def distribution(self, x):
        return Independent(Normal(self(x), .1), 1)


class Agent(nn.Module):
    def __init__(self):
        super().__init__()
        self.actor = Motor(2, 1)
        self.critic = nn.Linear(2, 1)

    def value(self, x):
        return self.critic(x).flatten()


class Teacher:
    def loss(self, actor):
        # Drive the output bias up, opposing both replay and PPO.
        return -actor.bias.sum()

    def metrics(self, actor):
        return {}


class JointTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(314)
        self.agent = Agent()
        x = torch.randn(11, 2)
        with torch.no_grad():
            dist = self.agent.actor.distribution(x)
            y = dist.mean - .1
            self.batch = (x, y, dist.log_prob(y), torch.arange(11.), torch.zeros(11),
                          dist.mean, dist.stddev)

    def test_sampling_scale_is_idempotent_and_preserves_means_and_state(self):
        actor = MarkerMotor()
        obs = torch.randn(2, N_OBS)
        old = actor.distribution(obs)
        state = actor.state_dict()
        actor.use_shared_exploration()
        actor.use_shared_exploration()
        actor.load_state_dict(state, strict=True)
        new = actor.distribution(obs)
        torch.testing.assert_close(new.mean, old.mean)
        torch.testing.assert_close(new.stddev[0], torch.tensor([.02, .025, .015]).repeat_interleave(31))
        self.assertNotIn("exploration_scale", state)

    def test_uneven_chunks_match_the_full_batch_and_preserve_primary_direction(self):
        def run(mini):
            a = copy.deepcopy(self.agent)
            opt = ppo.optimizer(a, 1.e-4)
            stats = ppo.update(a, opt, self.batch, epochs=1, mini=mini, trajectory=Teacher(),
                               supervised_loss=lambda actor: 1000 * actor.bias.sum())
            self.assertEqual(stats["actor_steps"], 1)
            self.assertEqual(stats["actor_batch_size"], 11)
            self.assertGreater(float(a.actor.bias.detach()), float(self.agent.actor.bias.detach()))
            self.assertLess(stats["ppo_scale"], .01)
            return stats, [opt.state[p]["exp_avg"] for p in a.actor.parameters()]

        full, moments = run(11)
        chunks, accumulated = run(4)
        self.assertEqual((full["critic_steps"], chunks["critic_steps"]), (1, 3))
        torch.testing.assert_close(moments, accumulated)

    def test_first_step_cannot_escape_the_policy_change_limit(self):
        a = self.agent
        stats = ppo.update(a, ppo.optimizer(a, 1.), self.batch, epochs=2, mini=4,
                           trajectory=Teacher())
        self.assertLess(stats["actor_step_fraction"], 1.)
        self.assertLessEqual(stats["kl"], .0375)
        self.assertGreater(stats["kl"], 0.)
        self.assertEqual(stats["actor_steps"], 1)
        self.assertEqual(stats["critic_steps"], 6)
