import json
import unittest
from types import SimpleNamespace

import numpy as np
import torch

from training.full_eval import evaluate, validation_starts


class MeanModel(torch.nn.Module):
    def forward(self, x):
        assert not self.training and not torch.is_grad_enabled()
        return x.expand(-1, 67), x[:, 0]


class World:
    batch = 3
    place = torch.device("cpu")

    def __init__(self, fail_all=False):
        names = ["spine05"] + [
            f"{name}.{side}" for name in ("lowerarm01", "upperarm01", "shoulder01") for side in "LR"
        ]
        self.body = SimpleNamespace(hinges=[SimpleNamespace(name=n) for n in names])
        self.stance = SimpleNamespace(pushes=SimpleNamespace(enabled=False))
        self.fail_all = fail_all

    def reset(self, tilts, *, cold=False):
        self.cold = cold
        self.tilts = tilts
        self.requested = self.stance.pushes.enabled
        self.draws = []
        self.student_steps = self.teacher_steps = 0
        self.lane_ticks = torch.zeros(self.batch, dtype=torch.long)

    def observe(self):
        return torch.full((self.batch, 1), 0.2)

    def teacher_act(self, noise, generator):
        self.teacher_steps += 1
        return self.step(noise, generator)

    def act(self, mean, noise, generator):
        assert mean.shape == (self.batch, 67) and (mean == 0.2).all()
        self.student_steps += 1
        return self.step(noise, generator)

    def step(self, noise, generator):
        self.draws.append(noise * torch.randn(self.batch, 46, generator=generator))
        self.lane_ticks += 1
        tick = len(self.draws)
        self.muscle_diagnostics = torch.full((3, 7, 6), 2.0)
        self.muscle_diagnostics[:, 0, 5] = 99.0
        self.stance.last_measures = {"error": torch.tensor([0.01, 0.02, 0.03])}
        self.valid = torch.tensor([True, True, tick != 3])
        self.work_j = torch.tensor([2.0, 20.0, 50.0])
        self.hold_j = torch.tensor([3.0, 30.0, 60.0])
        if tick >= 3:
            # Dead lanes can contain NaNs or appear to recover. Ignore both.
            self.work_j[1] = torch.nan
            self.hold_j[2] = torch.nan
        fall = torch.tensor([self.fail_all, tick == 2 or self.fail_all, self.fail_all])
        return torch.ones(self.batch), fall


class EvaluationTest(unittest.TestCase):
    def test_credits_and_survivor_energy(self):
        env = World()
        model = MeanModel()
        out = evaluate(env, model, validation_starts(3, 12), 4, 0.5, 13, pushes=True)
        self.assertTrue(env.requested)
        self.assertFalse(env.stance.pushes.enabled)
        self.assertTrue(model.training)
        self.assertEqual((env.student_steps, env.teacher_steps), (4, 0))
        self.assertEqual((out["survivors"], out["invalid"]), (1, 1))
        self.assertAlmostEqual(out["mean_seconds"], 7 / 180)
        self.assertAlmostEqual(out["mean_reward"], 7 / 3)
        self.assertAlmostEqual(out["arm_active_w"], 12.0)
        self.assertAlmostEqual(out["com_error_m"], (0.04 + 0.02 + 0.06) / 7)
        self.assertEqual(out["survivor_energy_j"], 20.0)
        self.assertEqual(out["survivor_hold_j"], 12.0)
        self.assertEqual(out["survivor_work_j"], 8.0)
        json.dumps(out, allow_nan=False)

    def test_paired_noise_after_failure(self):
        a, b = World(), World(fail_all=True)
        starts = validation_starts(3, 17)
        np.testing.assert_array_equal(starts, validation_starts(3, 17))
        evaluate(a, MeanModel(), starts, 4, 0.5, 42)
        out = evaluate(b, None, starts, 4, 0.5, 42, cold_teacher=True)
        self.assertTrue(b.cold and out["teacher_cold"])
        self.assertEqual((b.student_steps, b.teacher_steps), (0, 4))
        np.testing.assert_array_equal(a.tilts, b.tilts)
        torch.testing.assert_close(torch.stack(a.draws), torch.stack(b.draws))
        self.assertEqual(out["survivors"], 0)
        for metric in (
            "mean_seconds",
            "mean_reward",
            "arm_active_w",
            "com_error_m",
            "survivor_work_j",
            "survivor_hold_j",
            "survivor_energy_j",
        ):
            self.assertEqual(out[metric], 0)
        json.dumps(out, allow_nan=False)

    def test_invalid_settings(self):
        with self.assertRaises(ValueError):
            validation_starts(0, 0)
        with self.assertRaises(ValueError):
            evaluate(World(), None, validation_starts(2, 1), 3, 0.0, 5)
        with self.assertRaises(ValueError):
            evaluate(World(), None, validation_starts(3, 1), 0, 0.0, 5)


if __name__ == "__main__":
    unittest.main()
