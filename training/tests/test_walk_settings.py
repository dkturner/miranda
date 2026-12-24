"""Walking effort settings are shared by the preview, PPO and champion selection."""
from contextlib import ExitStack
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from miranda_motor import preview, runner, walk_training
from miranda_motor.walk_metrics import effort_cost_rate, preserves_form, walking_score
from miranda_motor.walk_settings import DEFAULT_WALK_ENERGY, adjust_energy, read_energy, set_energy


class TinyMarkerAgent(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.actor = torch.nn.Linear(1, 1)
        self.critic = torch.nn.Linear(1, 1)


class WalkingSettingsTests(unittest.TestCase):
    def test_preview_adjustments_persist_and_zero_disables_decrease(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            self.assertEqual(read_energy(run), .20)
            self.assertIn("0.20 pts/kJ", preview.walking_hud({}, read_energy(run), True)["energyText"])
            set_energy(run, .40)
            # An already-open preview can hold an older cached weight.
            self.assertEqual(adjust_energy(run, .05, fallback=.20), .45)
            self.assertEqual(read_energy(run, fallback=.20), .45)
            self.assertEqual(adjust_energy(run, -.05), .40)
            self.assertEqual(adjust_energy(run, -.50), 0.)
            panel = preview.walking_hud({}, read_energy(run, fallback=.20), True)
            self.assertTrue(panel["lessEnergyDisabled"])
            self.assertIn("0.00 pts/kJ", panel["energyText"])
            for invalid in (-1, float("nan"), float("inf")):
                with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                    set_energy(run, invalid)
                self.assertEqual(read_energy(run), 0.)

    def test_same_gait_prefers_less_effort_and_much_costlier_gain_is_rejected(self):
        metrics = dict(controlled_walk=0., four_touchdowns=0., three_touchdowns=.6,
                       two_touchdowns=1., completed_clip=0., clip_fraction=.7,
                       pace_rmse_m_s=.4, marker_error_m=.15, heading_rms_deg=10.,
                       lateral_rms_m=.05, stance_slip_m_s=.1, advancing_placements=2.)
        control = dict(metrics, three_touchdowns=0., two_touchdowns=0., advancing_placements=0.)
        quiet = dict(metrics, effort_cost_per_s=effort_cost_rate(1800., .2, .20))
        thrash = dict(metrics, effort_cost_per_s=effort_cost_rate(3900., 1.5, .20))
        self.assertGreater(walking_score(quiet, control), walking_score(thrash, control))
        self.assertTrue(preserves_form(quiet, thrash))
        self.assertFalse(preserves_form({**thrash, "straight_walk": .3}, quiet))

    def test_live_edit_and_resume_rescore_selected_actor_and_update_rollouts(self):
        with tempfile.TemporaryDirectory() as directory, ExitStack() as mocks:
            run = Path(directory)
            for module in (runner, walk_training):
                mocks.enter_context(patch.object(module, "MarkerAgent", TinyMarkerAgent))
            launch = TinyMarkerAgent()
            with torch.no_grad():
                launch.actor.bias.fill_(1.)
            runner.save(runner.portable(launch, "walking_launch"), run / "walking-launch.pt")
            env = SimpleNamespace(n=8, noise=.005, shared=False, place="cpu", inputs=1)
            mocks.enter_context(patch.object(walk_training, "MarkerSimulator", return_value=env))
            mocks.enter_context(patch.object(walk_training, "retention", return_value={}))
            assessed, weights = [], []

            def assess(actor, env, seed, energy):
                bias = float(actor.bias.detach())
                assessed.append((bias, energy))
                return dict(walk={"lanes":env.n}, standing_commands={}, score=bias - energy)

            def collect(agent, steps, energy):
                weights.append(energy)
                if len(weights) == 1:
                    adjust_energy(run, .05)
                return None, {}

            def step(agent, opt, batch):
                with torch.no_grad():
                    agent.actor.bias.fill_(-1.)
                return {}

            mocks.enter_context(patch.object(walk_training, "assessment", side_effect=assess))
            practice = mocks.enter_context(patch.object(walk_training, "WalkPractice"))
            practice.return_value.collect.side_effect = collect
            mocks.enter_context(patch.object(walk_training.ppo, "update", side_effect=step))
            journal = mocks.enter_context(patch.object(walk_training, "write_progress"))
            args = SimpleNamespace(replay_demo=None, demo_plan=None, demo_generations=0,
                                   updates=2, eval_every=10, steps=2, backend="cpu", eval_lanes=8,
                                   lanes=8, seed=5)
            walk_training._train(args, run, run / "stop", None)
            self.assertEqual(weights, [DEFAULT_WALK_ENERGY, .25])
            self.assertEqual(practice.call_count, 2)
            self.assertEqual(assessed, [(1., .20), (1., .25), (-1., .25)])
            changed = [call.args[1] for call in journal.call_args_list if call.args[1]["phase"] == "walk_energy_changed"]
            self.assertEqual(len(changed), 1)
            self.assertAlmostEqual(changed[0]["validation"]["score"], .75)

            # Change the setting while stopped. The practice actor has bias -1
            # and the champion still has +1, so validating either is observable.
            set_energy(run, .50)
            assessed.clear()
            args.updates = 1
            walk_training._train(args, run, run / "stop", None)
            self.assertEqual(assessed, [(1., .50), (-1., .50)])
            self.assertEqual(weights[-1], .50)
            selected = torch.load(run / "walking.pt", weights_only=True)
            self.assertEqual(selected["walk_energy"], .50)
            self.assertAlmostEqual(selected["validation"]["score"], .50)
            practice_state = torch.load(run / "walking-practice.pt", weights_only=True)
            self.assertEqual(practice_state["walk_energy"], .50)
