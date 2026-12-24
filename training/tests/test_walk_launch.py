import unittest
from unittest.mock import patch

import torch
from torch import nn

from miranda_motor.tasks import WALK
from miranda_motor.walk_launch import _action_error, distill_launch


class TinyActor(nn.Module):
    def __init__(self):
        super().__init__()
        self.feedback = nn.Linear(3, 6)

    def forward(self, x):
        return self.feedback(x)


class Lanes:
    """One deliberately invalid demonstration lane and seven surviving lanes."""
    n, dt, place = 8, .5, "cpu"

    def __init__(self):
        self.command_skill = torch.zeros(self.n, dtype=torch.long)
        self.clip_ids = self.command_skill.clone()
        self.matched_stands = 0

    def seed(self, seed):
        pass

    def reset(self, ids, skills, levels):
        self.command_skill[ids] = torch.as_tensor(skills)
        self.clip_ids[ids] = self.command_skill[ids]

    def observe(self):
        if (self.command_skill == WALK).all() and (self.clip_ids == 0).all():
            self.matched_stands += 1
        return torch.stack((self.clip_ids / 8, torch.arange(self.n)/8, torch.ones(self.n)), 1)

    def step(self, raw):
        failed = ~raw.isfinite().all(1)
        return None, failed, torch.zeros_like(failed), None


class LaunchTests(unittest.TestCase):
    def test_distils_separate_actor_with_matched_controls_and_only_surviving_samples(self):
        env = Lanes()
        actor = TinyActor()
        old = {k:v.detach().clone() for k, v in actor.state_dict().items()}
        def expert(tick):
            action = torch.zeros(env.n, 6)
            action[0] = torch.nan
            return action
        with patch("miranda_motor.walk_launch._WalkingTeacher", return_value=expert):
            candidate = distill_launch(actor, env, updates_per_round=1)
        self.assertGreater(env.matched_stands, 0)
        for k, weight in actor.state_dict().items():
            torch.testing.assert_close(weight, old[k])
        self.assertTrue(all(weight.isfinite().all() for weight in candidate.parameters()))
        self.assertFalse(torch.equal(candidate.feedback.weight, actor.feedback.weight))

    def test_cancellation_before_mutating_the_actor_or_environment(self):
        with self.assertRaises(InterruptedError):
            distill_launch(None, None, should_stop=lambda:True)

    def test_cuda_fit_restores_the_callers_precision_after_error(self):
        env = Lanes()
        env.place = "cuda"
        previous = torch.get_float32_matmul_precision()
        def interrupted(*args):
            self.assertEqual(torch.get_float32_matmul_precision(), "high")
            raise InterruptedError
        try:
            torch.set_float32_matmul_precision("highest")
            with patch("miranda_motor.walk_launch._fit", side_effect=interrupted):
                with self.assertRaises(InterruptedError):
                    distill_launch(None, env)
            self.assertEqual(torch.get_float32_matmul_precision(), "highest")
        finally:
            torch.set_float32_matmul_precision(previous)

    def test_loss_uses_effective_differential_drive(self):
        target = torch.tensor([[0., 10., 0.]])
        saturated = torch.tensor([[0., 20., 0.]])
        neutral = torch.zeros_like(target)
        self.assertLess(float(_action_error(saturated, target)), 1e-6)
        self.assertGreater(float(_action_error(neutral, target)), 1.)


if __name__ == "__main__":
    unittest.main()
