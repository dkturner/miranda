"""The walking supervisor has a separate replay objective and a resumable schedule."""
from contextlib import ExitStack
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn

from miranda_motor import ppo, runner, walk_training
from miranda_motor.walk_rehearsal import GaitReplay, RecruitmentReplay
from miranda_motor.walk_settings import set_energy


def environment():
    rig = SimpleNamespace(joints=[("foot.L",), ("shoulder.L",), ("hip_rotation.R",)])
    return SimpleNamespace(n=8, shared=False, inputs=2, rig=rig, j=3, place="cpu")


class Agent(nn.Module):
    def __init__(self):
        super().__init__()
        self.actor = nn.Linear(2, 9)
        self.critic = nn.Linear(2, 1)


def labels():
    return torch.ones(12, 2), torch.arange(9.).repeat(12, 1)


class RehearsalTests(unittest.TestCase):
    def test_leg_loss_and_resumable_bounded_targets(self):
        env = environment()
        bank = GaitReplay(env)
        bank.capacity = 16
        bank.add(labels(), 1)
        bank.add(labels(), 2)
        self.assertEqual(len(bank), 16)
        actor = nn.Linear(2, 9)
        resumed = GaitReplay(env, bank.examples)
        resumed.loss(actor).backward()
        self.assertGreater(float(actor.bias.grad[0].abs()), 0.)
        torch.testing.assert_close(actor.bias.grad[[1,4,7]], torch.zeros(3))
        resumed.clear()
        self.assertEqual(len(resumed), 0)

    def test_recruitment_trains_drive_and_tension_without_moving_arm_channels(self):
        bank = RecruitmentReplay(environment())
        actor = nn.Linear(2, 9)
        nn.init.zeros_(actor.weight)
        nn.init.zeros_(actor.bias)
        target = torch.zeros(4, 9)
        target[:, 3] = 1.    # positive drive at the first leg joint
        target[:, 8] = -.8   # relax the other leg joint
        bank.add((torch.zeros(4, 2), target), 1)
        bank.loss(actor).backward()
        self.assertLess(float(actor.bias.grad[3]), 0.)
        self.assertGreater(float(actor.bias.grad[8]), 0.)
        torch.testing.assert_close(actor.bias.grad[[1, 4, 7]], torch.zeros(3))

    def test_kl_cutoff_disables_supervised_actor_updates_too(self):
        from torch.distributions import Independent, Normal
        from unittest.mock import Mock

        class Motor(nn.Linear):
            def distribution(self, x):
                prediction = self(x)
                return Independent(Normal(prediction, torch.ones_like(prediction)), 1)

        agent = Agent()
        agent.actor = Motor(2, 9)
        agent.value = lambda x: agent.critic(x).squeeze(1)
        opt = ppo.optimizer(agent, 1.e-4)
        x = torch.ones(6, 2)
        with torch.no_grad():
            dist = agent.actor.distribution(x)
            target = dist.mean.clone()
            log = dist.log_prob(target)
            std = dist.stddev
        auxiliary = Mock(side_effect=lambda actor: actor(x).square().mean())
        batch = (x, target, log, torch.ones(6), torch.zeros(6))
        skipped = ppo.update(agent, opt, (*batch, target+10, std), epochs=1, supervised_loss=auxiliary)
        self.assertEqual(skipped["supervised_updates"], 0)
        self.assertNotIn("loss", skipped)
        auxiliary.assert_not_called()
        ran = ppo.update(agent, opt, (*batch, target, std), epochs=1, supervised_loss=auxiliary)
        self.assertEqual(ran["supervised_updates"], 1)
        self.assertGreater(ran["supervised_loss"], 0.)

    def test_critic_only_steps_do_not_dilute_actor_loss(self):
        from torch.distributions import Independent, Normal

        agent = Agent()
        agent.actor.distribution = lambda x: Independent(Normal(agent.actor(x), torch.ones(9)), 1)
        agent.value = lambda x: agent.critic(x).squeeze(1)
        opt = ppo.optimizer(agent, 1.e-4)
        x = torch.zeros(4, 2)
        with torch.no_grad():
            dist = agent.actor.distribution(x)
            mu = dist.mean.clone()
            mu[1:] += 10  # Only the first minibatch passes the KL check.
            batch = (x, dist.mean, dist.log_prob(dist.mean), torch.zeros(4), torch.arange(4.), mu, dist.stddev)
        with patch.object(torch, "randperm", return_value=torch.arange(4)):
            stats = ppo.update(agent, opt, batch, epochs=1, mini=1,
                               supervised_loss=lambda actor: torch.tensor(.35))
        self.assertEqual((stats["actor_steps"], stats["critic_steps"]), (1, 4))
        actor_loss = .35 - .0001 * float(dist.entropy().mean())
        self.assertAlmostEqual(stats["actor_loss"], actor_loss, places=6)
        self.assertAlmostEqual(stats["loss"], actor_loss + .5 * stats["value_mse"], places=6)

    def test_supervision_runs_at_interval_and_reprices_after_resume(self):
        with tempfile.TemporaryDirectory() as folder, ExitStack() as mocks:
            run = Path(folder)
            for module in (walk_training, runner):
                mocks.enter_context(patch.object(module, "MarkerAgent", Agent))
            runner.save(runner.portable(Agent(), "walking_launch"), run / "walking-launch.pt")
            mocks.enter_context(patch.object(walk_training, "MarkerSimulator", return_value=environment()))
            mocks.enter_context(patch.object(walk_training, "assessment", return_value=dict(walk=dict(lanes=8), standing_commands={}, score=1.)))
            mocks.enter_context(patch.object(walk_training, "retention", return_value={}))
            mocks.enter_context(patch.object(walk_training, "write_progress"))
            study = mocks.enter_context(patch("miranda_motor.walk_supervision.refine_gait",
                                              side_effect=[(None, {}, labels()), (None, {}, labels()), (None, {}, None)]))
            practice=mocks.enter_context(patch.object(walk_training, "WalkPractice"))
            practice.return_value.collect.return_value = (None,{})
            update=mocks.enter_context(patch.object(ppo, "update", return_value={}))
            args = SimpleNamespace(replay_demo=None, demo_plan=None, demo_generations=0,
                                   updates=1, eval_every=5, steps=2, backend="cpu", eval_lanes=8,
                                   lanes=8, seed=99, gait_supervision_every=2)
            def train():
                walk_training._train(args, run, run / "stop", None)
                return torch.load(run/"walking-practice.pt", weights_only=True)
            first=train()
            self.assertEqual(study.call_count, 1)
            self.assertEqual(first["gait_supervision"]["update"], 0)
            self.assertTrue(callable(update.call_args.kwargs["supervised_loss"]))
            train()
            self.assertEqual(study.call_count, 1)
            third=train()
            self.assertEqual(study.call_count, 2)
            self.assertEqual(third["gait_supervision"]["update"], 2)
            self.assertEqual(len(third["gait_supervision"]["examples"][0]), 24)
            set_energy(run,.5)
            changed=train()
            self.assertEqual(study.call_args.kwargs["energy"], .5)
            self.assertIsNone(changed["gait_supervision"]["examples"])
            self.assertNotIn("supervised_loss", update.call_args.kwargs)
