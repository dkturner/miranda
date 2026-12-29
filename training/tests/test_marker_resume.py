"""Supervised/PPO checkpoint transitions, with tiny networks in a temporary run."""
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from miranda_motor import ppo, runner
from miranda_motor.__main__ import main
from miranda_motor.course import MarkerCourse
from miranda_motor.marker_policy import MarkerAgent, N_OBS


class SmallAgent(MarkerAgent):
    def __init__(self):
        nn.Module.__init__(self)
        self.actor = nn.Module()
        self.actor.feedback = nn.Sequential(nn.Linear(N_OBS, 4), nn.Linear(4, 93))
        self.actor.use_shared_exploration = lambda: None
        self.actor.enable_balance = lambda: None
        self.critic = nn.Linear(N_OBS, 1)


class Windows:
    poses = [0]

    def refresh_policy_starts(self, env, actor, seed, gain):
        return dict(policy_starts=16, policy_released_fraction=.1)

    def __init__(self, env):
        pass

    def sample(self, n, seed, validation=False):
        return seed

    def terms(self, actor, batch):
        loss = actor.feedback[0].weight.square().mean()
        return SimpleNamespace(objective=lambda weight: loss, marker_mse=loss,
                               holding_j=loss, work_j=loss, mean_power_kw=loss, penalized_power_kw=loss)


class ResumeTests(unittest.TestCase):
    def test_shared_ppo_collects_and_resumes_gait_examples(self):
        env = SimpleNamespace(inputs=N_OBS, actions=93, place=torch.device("cpu"), n=8,
                              j=31, rig=SimpleNamespace(joints=[("foot.L",)] * 31), shared=False,
                              lengths=torch.ones(24), reset=None)
        examples = torch.ones(8, N_OBS), torch.zeros(8, 93)
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            run = Path(tmp)
            reset = stack.enter_context(patch.object(env, "reset"))
            stack.enter_context(patch.object(runner, "MarkerAgent", SmallAgent))
            stack.enter_context(patch("miranda_motor.pretrain.MarkerWindows", Windows))
            stack.enter_context(patch.object(runner.direct, "Device"))
            stack.enter_context(patch.object(runner, "simulator_for", return_value=lambda *args: env))
            study = stack.enter_context(patch("miranda_motor.walk_supervision.collect_shared_gait",
                                              return_value=(examples, {"accepted_windows": 1})))
            stack.enter_context(patch.object(ppo, "collect", return_value=(None, {})))
            update = stack.enter_context(patch.object(ppo, "update", return_value={}))
            command = ["train", "--run", tmp, "--updates", "1"]
            main(command + ["--blank"])
            self.assertEqual(set(reset.call_args.args[1]), set(range(8)))
            self.assertIs(study.call_args.args[0], update.call_args.args[0].actor)
            self.assertIsNotNone(update.call_args.kwargs["trajectory"])
            self.assertEqual(len(update.call_args.kwargs["supervised_loss"].__self__), 8)
            # Upgrade a gait-only checkpoint from a fitted standing teacher.
            state = torch.load(run / "latest.pt", weights_only=True)
            state["gait_supervision"].pop("standing")
            torch.save(state, run / "latest.pt")
            standing = {0.: (torch.ones(1), torch.ones(1, 3, N_OBS), torch.zeros(1, 3, 93))}
            torch.save(standing, run / "standing-replay.pt")
            main(command + ["--resume"])
            study.assert_called_once()
            self.assertEqual(len(update.call_args.kwargs["supervised_loss"].__self__), 8)
            self.assertEqual(len(update.call_args.kwargs["supervised_loss"].__self__.standing), 3)
            saved = torch.load(run / "latest.pt", weights_only=True)
            torch.testing.assert_close(saved["gait_supervision"]["standing"], standing)
            torch.save({}, run / "standing-replay.pt")
            self.assertEqual(saved["course"]["mode"], "markers")
            self.assertEqual(saved["settings"]["gait_supervision_every"], 32)
            self.assertEqual(saved["gait_supervision"]["update"], 0)
            self.assertEqual(saved["update"], 2)
            main(command + ["--resume", "--gait-supervision-every", "1"])
            self.assertEqual(study.call_count, 2)
            self.assertEqual(len(study.call_args.kwargs["standing"]), 3)
            self.assertEqual(study.call_args.kwargs["level"], 0.)
            main(command + ["--resume", "--gait-supervision-every", "0"])
            self.assertIsNone(update.call_args.kwargs["supervised_loss"])
            self.assertIsNotNone(update.call_args.kwargs["trajectory"])
            self.assertFalse(any(run.glob("walking*.pt")))

    def test_ppo_warmup_stop_resume_and_continue_in_place(self):
        agent = SmallAgent()
        opt = ppo.optimizer(agent, 1e-6)
        for parameter in agent.parameters():
            parameter.grad = torch.ones_like(parameter)
        opt.step()
        critic_moment = opt.state[agent.critic.weight]["exp_avg"].clone()
        course = MarkerCourse()
        course.stage, course.streak, course.best = 1, 1, 10.
        settings = SimpleNamespace(seed=13, steps=8, lanes=8, eval_lanes=4, eval_every=100,
                                   mini=16, epochs=1, energy=.04, noise=0., lr=1e-6,
                                   pretrain_energy=.0004, handoff={"gain": .1})
        env = SimpleNamespace(inputs=N_OBS, actions=93, place=torch.device("cpu"), n=8,
                              shared=False, device=None, lengths=torch.ones(24), reset=lambda *a: None)

        def check_ppo(model, optimizer, *args, supervised_loss=None, trajectory=None):
            self.assertIsNotNone(trajectory)
            self.assertFalse(any(p in optimizer.state for p in model.actor.parameters()))
            torch.testing.assert_close(optimizer.state[model.critic.weight]["exp_avg"], critic_moment)
            return {}

        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            run = Path(tmp)
            stop = run / "stop"
            latest = run / "latest.pt"
            runner.save_training(agent, opt, course, 35, settings, np.random.default_rng(13), env, latest)
            stack.enter_context(patch.object(runner, "MarkerAgent", SmallAgent))
            stack.enter_context(patch.object(runner.direct, "Device"))
            stack.enter_context(patch.object(runner, "simulator_for", return_value=lambda *args: env))
            stack.enter_context(patch("miranda_motor.pretrain.MarkerWindows", Windows))
            physical = stack.enter_context(patch("miranda_motor.physical_validation.PhysicalValidation"))
            physical.return_value.evaluate.return_value = {"gain": 1., "candidates": [{"gain": 1., "score": .5}]}
            calibration = stack.enter_context(patch.object(runner, "calibrate_handoff", return_value={"gain": 1.}))
            stack.enter_context(patch.object(ppo, "collect", return_value=(None, {})))
            update = stack.enter_context(patch.object(ppo, "update", side_effect=check_ppo))
            stack.enter_context(patch.object(runner, "train", side_effect=lambda args: runner._train(args, run, stop)))
            command = ["train", "--resume", "--run", tmp, "--updates", "1"]
            stop.touch()
            main(command + ["--pretrain-steps", "2", "--gait-supervision-every", "0"])
            saved = torch.load(latest, weights_only=True)
            self.assertEqual((saved["update"], saved["pretrain_update"]), (35, 1))
            self.assertEqual(saved["settings"]["pretrain_steps"], 2)
            self.assertEqual(saved["course"]["stage"], 1)
            self.assertEqual(saved["course"]["streak"], 0)
            self.assertLess(saved["course"]["best"], 0.)
            self.assertEqual(len(saved["optimizer"]["param_groups"]), 1)

            incumbent = torch.load(run / "pretrained.pt", weights_only=True)
            incumbent["physical_validation"] = {"score": 1000., "gain": .025}
            torch.save(incumbent, run / "pretrained.pt")
            stop.unlink()
            main(command)
            incumbent = torch.load(run / "pretrained.pt", weights_only=True)
            self.assertEqual(incumbent["physical_validation"], {"gain": 1., "score": .5})
            self.assertEqual(incumbent["physical_validation_version"], 2)
            saved = torch.load(latest, weights_only=True)
            self.assertEqual(saved["update"], 36)
            self.assertNotIn("pretrain_update", saved)
            self.assertEqual(saved["settings"]["handoff"], {"gain": 1.})
            self.assertEqual(len(saved["optimizer"]["param_groups"]), 2)
            self.assertEqual(update.call_count, 1)
            self.assertEqual(calibration.call_count, 1)

            # A stored handoff must not suppress an explicit later rescreen.
            calibration.return_value = {"gain": .4}
            stop.touch()
            main(command + ["--calibrate-handoff"])
            saved = torch.load(latest, weights_only=True)
            self.assertEqual(saved["settings"]["handoff"], {"gain": .4, "previous_gain": 1.})
            self.assertEqual((saved["update"], calibration.call_count), (36, 2))
