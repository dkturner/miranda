import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from miranda_motor import ppo, runner, walk_training


class TinyAgent(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.actor = torch.nn.Linear(1, 1)
        self.critic = torch.nn.Linear(1, 1)


def synthetic_assessment(actor, env, seed, energy):
    retained = float(actor.bias.item() > 0)
    walk = dict(lanes=env.n, controlled_walk=0., four_touchdowns=0., three_touchdowns=0.,
                two_touchdowns=retained)
    stand = {**walk, "two_touchdowns": 0.}
    return dict(walk=walk, standing_commands=stand, score=retained)


class RecoveryTests(unittest.TestCase):
    def test_two_matched_sweeps_across_resume_restore_validated_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as mocks:
            run = Path(tmp)
            for mod in (runner, walk_training):
                mocks.enter_context(patch.object(mod, "MarkerAgent", TinyAgent))
            launch = TinyAgent()
            with torch.no_grad():
                launch.actor.bias.fill_(1.)
            runner.save(runner.portable(launch, "walking_launch"), run/"walking-launch.pt")
            mocks.enter_context(patch.object(walk_training, "MarkerSimulator", side_effect=lambda d,n,b,s,noise:
                                            SimpleNamespace(n=n, noise=noise, shared=False, place="cpu", inputs=1)))
            mocks.enter_context(patch.object(walk_training, "WalkPractice")).return_value.collect.return_value = (None, {})
            mocks.enter_context(patch.object(walk_training, "assessment", side_effect=synthetic_assessment))
            mocks.enter_context(patch.object(walk_training, "retention", return_value={}))
            progress = mocks.enter_context(patch.object(walk_training, "write_progress"))
            def lose_step(agent, opt, batch):
                for parameter in agent.parameters():
                    parameter.grad = torch.ones_like(parameter)
                opt.step()
                with torch.no_grad():
                    agent.actor.bias.fill_(-1.)
                    agent.critic.bias.fill_(19.)
                return {}
            mocks.enter_context(patch.object(ppo, "update", side_effect=lose_step))
            args = SimpleNamespace(run=tmp, replay_demo=None, demo_plan=None, demo_generations=0,
                                   updates=1, eval_every=1, steps=2, backend="cpu", eval_lanes=8, lanes=8, seed=5)
            def step():
                walk_training._train(args, run, run/"stop", None)
                return torch.load(run/"walking-practice.pt", weights_only=True)
            first = step()
            self.assertEqual(first["recovery"]["misses"], 1)
            second = step()
            self.assertEqual(second["recovery"]["misses"], 0)
            self.assertEqual(second["update"], 2)
            torch.testing.assert_close(second["actor"]["bias"], launch.actor.bias)
            self.assertNotEqual(second["critic"]["bias"].item(), 19.)
            self.assertEqual(second["optimizer"]["state"], {})
            row = progress.call_args.args[1]
            self.assertEqual(row["recovery"], dict(champion_update=0, restored_ppo_state=True))
            self.assertEqual(row["validation"]["walk"]["two_touchdowns"], 0.)
            self.assertEqual(step()["recovery"]["misses"], 1)
            self.assertNotIn("recovery", progress.call_args.args[1])

    def test_older_champion_keeps_current_critic_and_only_its_moments(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(runner, "MarkerAgent", TinyAgent):
            agent = TinyAgent()
            opt = ppo.optimizer(agent, 1e-6)
            for parameter in agent.parameters():
                parameter.grad = torch.ones_like(parameter)
            opt.step()
            path = Path(tmp)/"walking.pt"
            champion = TinyAgent()
            runner.save(runner.portable(champion, "walking", update=6), path)
            critic_bias = agent.critic.bias.detach().clone()
            critic_step = opt.state[agent.critic.bias]["step"].clone()
            meta = walk_training.recover_champion(agent, opt, path)
            self.assertEqual(meta, dict(champion_update=6, restored_ppo_state=False))
            torch.testing.assert_close(agent.actor.bias, champion.actor.bias)
            torch.testing.assert_close(agent.critic.bias, critic_bias)
            torch.testing.assert_close(opt.state[agent.critic.bias]["step"], critic_step)
            self.assertNotIn(agent.actor.bias, opt.state)
