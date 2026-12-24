"""Transfer, inference and standalone checkpoint contract."""

import tempfile
import unittest
from pathlib import Path

import torch

from training.full_checkpoint import load_policy, new_student, read_student, save
from training.full_policy import FullPolicy, imitate
from training.bootstrap import Demonstrator


class TransferTests(unittest.TestCase):
    def test_student_only_save_and_reload(self):
        torch.manual_seed(17)
        x = torch.randn(192, 269) * 0.01
        y = torch.cat((x[:, :21], x[:, 21:44] * 2.0, 0.5 + x[:, 44:67]), 1)
        model = FullPolicy()
        report = imitate(model, (x[:160], y[:160]), (x[160:], y[160:]), 3, 64, 14)
        layout = {
            "dynamics": "miranda-full-v1",
            "observations": list(range(269)),
            "actions": list(range(67)),
        }
        obj = new_student(model, layout, report)
        self.assertLess(report["held_out"]["excitation_rmse"], 0.05)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "student.pt"
            save(obj, path)
            state = read_student(path)
            self.assertNotIn("best", state)
            reloaded = load_policy(state)
            torch.testing.assert_close(model(x), reloaded(x), atol=0, rtol=0)
            save({"format": "legacy"}, path)
            with self.assertRaises(ValueError):
                read_student(path)

    def test_direct_arm_fit_changes_only_arm_biases(self):
        from training.relax_arms import fit_arm_biases

        torch.manual_seed(23)
        actor = FullPolicy()
        obs = torch.randn(64, 269)
        arms = torch.zeros(23, dtype=torch.bool)
        arms[[10, 11, 12, 20, 21, 22]] = True
        channels = torch.cat((torch.zeros(21, dtype=torch.bool), arms, arms))
        with torch.no_grad():
            actor.linear.bias[channels] += 4.
            mean, value = actor(obs)
        fit_arm_biases(actor, obs, arms, .1)
        fitted, critic = actor(obs)
        torch.testing.assert_close(fitted[:, ~channels], mean[:, ~channels], rtol=0, atol=0)
        torch.testing.assert_close(critic, value, rtol=0, atol=0)
        torch.testing.assert_close(fitted[:, channels].mean(0), .1 * mean[:, channels].mean(0), atol=.0002, rtol=0)
        # Perturbations can still recruit the fitted muscles.
        torch.testing.assert_close(fitted[1:, channels] - fitted[:1, channels],
                                   mean[1:, channels] - mean[:1, channels])

    def test_example_checkpoint_has_no_controller(self):
        path = Path(__file__).resolve().parent / "benchmarks/full-v1/student.pt"
        obj = read_student(path)
        l = obj["layout"]
        self.assertEqual(
            set(l["impedance"]),
            {"stretch_gain", "speed_scale", "station", "torso_axis", "pelvis_height_m", "joint_D"},
        )
        self.assertFalse(any(k in obj for k in ("teacher", "best", "members", "optimizer")))
        self.assertEqual(
            l["observations"][136:138], ["com_velocity_heading.x", "com_velocity_heading.y"]
        )
        self.assertFalse(any(key.startswith("filtered.") for key in l["observations"]))
        policy = load_policy(obj)
        x = torch.zeros(2, 269)
        mean, value = policy(x)
        self.assertEqual(mean.shape, (2, 67))
        self.assertEqual(value.shape, (2,))
        self.assertTrue(torch.isfinite(mean).all())
        self.assertTrue(all(p.requires_grad for p in policy.actor_params()))

    def test_teacher_records_final_excitations_instead_of_residuals(self):
        # A deliberate actuator correction changes the label on a non-voluntary axis.
        from types import SimpleNamespace
        from unittest.mock import patch

        demo = object.__new__(Demonstrator)
        demo.batch = 2
        demo.stance = SimpleNamespace(q_ref=torch.zeros(2, 23), noise_clipping=torch.zeros(2))
        demo.lane_ticks = torch.zeros(2, dtype=torch.long)
        demo.target = torch.zeros(2, 36)
        demo.active_ref = torch.arange(21)
        demo.observe = lambda: torch.zeros(2, 284)
        demo.student_obs = lambda x: x[:, :269]
        demo.frozen_actor = lambda x: demo.target.clone()

        def step(u):
            for f in (0.0, 0.06, 0.12):
                v = u.clone()
                v[:, 0] += f
                v[:, 1] -= f
                demo.applied.append(v)
            return torch.ones(2), torch.zeros(2, dtype=torch.bool)

        demo.step = step
        with (
            patch("training.bootstrap.decision_target", return_value=demo.target),
            patch("training.bootstrap.voluntary_command", return_value=torch.full((2, 46), 0.5)),
        ):
            demo.teacher_act(0.0, None)
        self.assertEqual(demo.label.shape, (2, 67))
        torch.testing.assert_close(demo.label[:, 21], torch.full((2,), 0.12))
        torch.testing.assert_close(demo.label[:, 44:], torch.full((2, 23), 0.5))
