"""Successful standing trajectories are full-body targets for the shared actor."""
from types import SimpleNamespace
import unittest

import torch
from torch import nn

from miranda_motor.standing_rehearsal import StandingReplay
from miranda_motor.walk_rehearsal import RecruitmentReplay


class Trials:
    n = 4
    place = "cpu"
    j = 2
    rig = SimpleNamespace(joints=[("foot.L",), ("shoulder.L",)])

    def seed(self, seed):
        self.tick = 0
        self.task = SimpleNamespace(horizon=torch.full((4,), 3), age=torch.zeros(4))
        self.error_sum = torch.tensor([.1, .1, .1, .1])

    def reset(self, ids, skills, levels):
        self.task.age[ids] = 0

    def observe(self):
        return torch.stack((torch.arange(4.), self.task.age), 1)

    def step(self, action):
        self.tick += 1
        self.task.age += 1
        failed = torch.tensor([False, self.tick == 1, False, False])
        done = torch.full((4,), self.tick == 3)
        # The reset lane must stay excluded even if it reports a later pass.
        ok = done & torch.tensor([True, True, False, True])
        return None, failed, done, ok

    def positions(self):
        return torch.tensor([.08, .05, .14, .04])[:, None, None]

    def targets(self, age):
        return torch.zeros(4, 1, 1)


class StandingTests(unittest.TestCase):
    def test_only_complete_successes_and_best_per_level_survive(self):
        actor = nn.Linear(2, 6)
        bank = StandingReplay("cpu")
        env = Trials()
        report = bank.collect(actor, env, 0., 12, lambda: False)
        self.assertEqual(report["successes"], 2)
        self.assertEqual(len(bank), 6)
        _, obs, actions = bank.levels[0.]
        self.assertFalse(actions.requires_grad)
        torch.testing.assert_close(obs[:, :, 0], torch.tensor([[3., 3., 3.], [0., 0., 0.]]))
        torch.testing.assert_close(obs[:, :, 1], torch.arange(3.).expand(2, -1))
        torch.testing.assert_close(actions, actor(obs))
        bank.capacity_per_level = 1
        bank.collect(actor, env, .5, 13, lambda: False)
        self.assertEqual(len(bank), 9)
        torch.testing.assert_close(bank.levels[.5][1], obs[:1])
        with self.assertRaises(InterruptedError):
            bank.collect(actor, env, .5, 14, lambda: True)
        self.assertEqual(len(bank), 9)

    def test_resume_and_full_body_supervision_alongside_leg_targets(self):
        env = Trials()
        replay = RecruitmentReplay(env)
        teacher = nn.Linear(2, 6)
        nn.init.zeros_(teacher.weight)
        nn.init.constant_(teacher.bias, .2)
        replay.standing.collect(teacher, env, 0., 15, lambda: False)
        replay.add((torch.ones(4, 2), torch.zeros(4, 6)), 16)
        saved = replay.checkpoint(32)
        resumed = RecruitmentReplay(env, saved["examples"], saved["standing"])
        self.assertEqual(len(resumed.standing), 6)
        student = nn.Linear(2, 6)
        nn.init.zeros_(student.weight)
        nn.init.zeros_(student.bias)
        resumed.loss(student).backward()
        self.assertTrue((student.bias.grad < 0).all())
        self.assertEqual(float(resumed.standing.loss(teacher).detach()), 0.)
