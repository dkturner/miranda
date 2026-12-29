"""A single gait, a physical gate at each horizon, and independent best weights."""
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from miranda_motor import imitate
from miranda_motor.marker_policy import CONTACT_OFFSET, MARKER_OFFSET, MarkerAgent, N_OBS
from miranda_motor.rig import Rig


class FakeWalk:
    def __init__(self):
        self.env = SimpleNamespace(place="cpu", sites=SimpleNamespace(lookahead_sites=(0, 1, 2)))
        self.targets = torch.ones(241, 3, 3)
        self.horizons = []

    def rollout(self, actor, ticks, *, train_from=0):
        self.horizons.append(ticks)
        return actor.feedback(torch.ones(ticks, 1)).reshape(ticks, 3, 3)


def trial(error, success=False):
    return dict(rms_m=error, success=success, ticks=24, fell=False)


class ImitateTests(unittest.TestCase):
    def test_no_floor_or_force_dependence_after_import(self):
        agent = MarkerAgent()
        agent.actor.enable_balance()
        with torch.no_grad():
            agent.actor.feedback[-1].bias[62:] = -.99
        args = SimpleNamespace(resume=False, source="shared.pt", seed=713)
        with tempfile.TemporaryDirectory() as tmp, patch.object(imitate, "checkpoint_agent", return_value=(agent, {})):
            agent, _ = imitate.initialise(args, Path(tmp) / "latest.pt")
        self.assertIsNone(agent.actor.balance)
        obs = torch.zeros(2, N_OBS)
        obs[1, CONTACT_OFFSET:MARKER_OFFSET] = 1.
        out = agent.actor(obs)
        torch.testing.assert_close(out[0], out[1])
        self.assertTrue((out[:, 62:] < -.9).all())

    def test_transfer_is_scored_even_at_the_full_horizon(self):
        goal = torch.zeros(240, 20, 3)
        pos = goal.clone()
        pos[23, 10, 0] = .04
        pos[23, 1, 2] = -.05
        loss = imitate.tracking(pos.requires_grad_(), goal, (0, 1, 10))
        loss.backward()
        self.assertGreater(float(pos.grad[23, 10, 0]), .026)
        self.assertLess(float(pos.grad[23, 1, 2]), -.033)
        self.assertGreater(float(pos.grad[23, 0, 2]), .033)

    def test_only_physical_improvement_selects_and_advances(self):
        walk = FakeWalk()
        actor = nn.Module()
        actor.feedback = nn.Linear(1, 9)
        agent = SimpleNamespace(actor=actor)
        saved = dict(seed=713, update=0, stage=0, best=None)
        # The differentiable objective improves every time. The first actual
        # trial regresses, and only the second one reaches the transfer gate.
        trials = [trial(.04), trial(.05), trial(.03, True)]
        with tempfile.TemporaryDirectory() as tmp, patch.object(imitate, "write_progress") as journal:
            run = Path(tmp)
            args = SimpleNamespace(run=tmp, updates=1, lr=.001)
            with patch.object(imitate, "physical", side_effect=trials[:2]):
                imitate.fit(agent, saved, walk, args)
            def read(name):
                return torch.load(run / name, weights_only=True)
            checkpoint = read("latest.pt")
            self.assertEqual(checkpoint["stage"], 0)
            self.assertEqual(read("best.pt")["update"], 0)
            row = journal.call_args.args[1]
            self.assertFalse(row["selected"])
            self.assertTrue(row["rejected"])
            self.assertEqual(row["avbd_after"], trials[0])
            self.assertEqual(row["avbd_rejected"], trials[1])
            self.assertEqual(checkpoint["optimizer"]["state"], {})
            torch.testing.assert_close(checkpoint["actor"], read("best.pt")["actor"])
            with patch.object(imitate, "physical", side_effect=[trials[0], trials[0], trials[2]]):
                imitate.fit(agent, checkpoint, walk, args)
            checkpoint = read("latest.pt")
            self.assertEqual(checkpoint["stage"], 1)
            self.assertEqual(read("best.pt")["update"], 2)
            self.assertEqual(int(checkpoint["optimizer"]["state"][0]["step"]), 1)
            self.assertEqual(walk.horizons, [24, 24, 24])

    def test_recovers_legacy_checkpoint_and_saves_replayable_swing(self):
        walk = FakeWalk()
        walk.seed = 713
        walk.motion = torch.randn(240, 6, 3) * .1
        walk.env.rig = Rig()
        walk.rollout = lambda actor, ticks, **kw: walk.targets[1:ticks+1]
        agent = MarkerAgent()
        best = dict(trial(.047), transfer=True, steps=0, right_first=False, ticks=42)
        fallen = dict(trial(.118), fell=True, ticks=22)
        landed = dict(best, steps=1, right_first=True, rms_m=.039, success=True)
        with tempfile.TemporaryDirectory() as tmp, patch.object(imitate, "write_progress") as journal:
            run = Path(tmp)
            args = SimpleNamespace(run=tmp, updates=1, lr=None, resume=True)
            imitate.save(imitate.portable(agent, imitate.KIND, seed=713, stage=1, update=38,
                                          avbd=best), run / "best.pt")
            with torch.no_grad():
                agent.actor.feedback[-1].bias.fill_(100.)
            imitate.save(imitate.portable(agent, imitate.KIND, seed=713, stage=1, update=139,
                                          best=best, optimizer={"stale": True}), run / "latest.pt")
            agent, saved = imitate.initialise(args, run / "latest.pt")
            with patch.object(imitate, "physical", side_effect=[fallen, best, landed]):
                imitate.fit(agent, saved, walk, args)
            row = journal.call_args.args[1]
            self.assertEqual(row["recovered_from_update"], 38)
            self.assertEqual(row["method"], "swing")
            self.assertEqual(row["avbd_before"], best)
            self.assertEqual(torch.load(run / "latest.pt", weights_only=True)["stage"], 2)
            replay, data = imitate.checkpoint_agent(run / "best.pt")
            self.assertEqual(data["update"], 140)
            obs = torch.zeros(2, N_OBS)
            obs[0, -18:] = walk.motion[20].flatten()
            actual = replay.actor(obs)
            torch.testing.assert_close(actual, agent.actor(obs))
            change = actual - replay.actor.feedback(obs)
            self.assertLess(float(change[0, 15].detach()), -.2)
            self.assertGreater(float(change[0, 16].detach()), .2)
            torch.testing.assert_close(change[1], torch.zeros_like(change[1]))
            self.assertLess(float(actual.detach().abs().max()), 2.)

    def test_rejected_landing_trials_preserve_the_first_step(self):
        walk = FakeWalk()
        walk.seed, walk.env.rig = 713, Rig()
        actor = MarkerAgent().actor
        actor.enable_swing(torch.randn(240, 6, 3) * .1)
        before = dict(trial(.11), ticks=78, steps=1, right_first=True, transfer=True)
        worse = dict(before, steps=0, rms_m=.04)
        original = actor.swing_offsets.detach().clone()

        def check_candidate(walk, actor, stage):
            torch.testing.assert_close(actor.swing_offsets[:24], original[:24])
            self.assertFalse(torch.equal(actor.swing_offsets, original))
            return worse

        with patch.object(imitate, "physical", side_effect=check_candidate):
            self.assertIsNone(imitate.swing_trial(walk, actor, 2, before, 2, 144))
        torch.testing.assert_close(actor.swing_offsets, original)

        opt = torch.optim.Adam([actor.swing_offsets], lr=.01)
        opt.param_groups[0]["base_lr"] = .01
        with patch.object(imitate, "physical", return_value=worse):
            _, norm, _, rejected = imitate.gradient_trial(
                walk, actor, 2, before, lambda: (actor.swing_offsets[40] - .1).square().mean(), opt)
        self.assertGreater(norm, 0.)
        self.assertTrue(rejected)
        self.assertFalse(opt.state)
        self.assertEqual(opt.param_groups[0]["lr"], .005)
        torch.testing.assert_close(actor.swing_offsets, original)

    def test_zero_gradient_stops_before_saving_another_update(self):
        walk = FakeWalk()
        actor = nn.Module()
        actor.feedback = nn.Linear(1, 9)
        with torch.no_grad():
            actor.feedback.weight.zero_()
            actor.feedback.bias.fill_(1.)
        saved = dict(seed=713, update=0, stage=0, best=None)
        with tempfile.TemporaryDirectory() as tmp, patch.object(imitate, "physical", return_value=trial(.09)):
            args = SimpleNamespace(run=tmp, updates=5, lr=None)
            with self.assertRaisesRegex(FloatingPointError, "Zero walk gradient"):
                imitate.fit(SimpleNamespace(actor=actor), saved, walk, args)
            self.assertEqual(torch.load(Path(tmp) / "latest.pt", weights_only=True)["update"], 0)

    def test_falling_early_cannot_improve_ranking(self):
        self.assertGreater(imitate.rank(trial(.08)), imitate.rank(dict(trial(.01), fell=True, ticks=3)))

    def test_full_walk_trains_feedback_and_rolls_back_rejected_windows(self):
        walk = FakeWalk()
        actor = MarkerAgent().actor
        actor.enable_swing(torch.randn(240, 6, 3) * .1)
        actor.feedback.requires_grad_(False)
        head = actor.feedback[-1].requires_grad_(True)
        params = [actor.swing_offsets, *head.parameters()]
        opt = torch.optim.SGD(params, lr=.03)
        opt.param_groups[0]["base_lr"] = .03
        obs = torch.randn(100, N_OBS)
        obs[:, -18:] = 0.
        samples = [(x,) for x in obs]

        def windows(model, frames, starts, ticks):
            self.assertIs(frames, samples)
            self.assertGreater(int(starts.min()), 24)
            ids = starts[:, None] + torch.arange(ticks)
            self.assertLess(int(ids.max()), len(frames))
            action = model.feedback(obs[ids]) + model.swing_offsets[ids]
            return action[..., :9].reshape(len(starts), ticks, 3, 3)

        walk.windows = windows
        before = dict(trial(.11), ticks=100, steps=2, right_first=True, transfer=True, fell=True, progress=42.)
        better = dict(before, steps=3)
        original = [p.detach().clone() for p in params]

        def accept(walk, model, stage, *, samples):
            samples.extend([(x + 1,) for x in obs])
            return better

        with patch.object(imitate, "physical", side_effect=accept):
            _, _, norm, _, _, rejected = imitate.window_trial(walk, actor, 3, before, samples, 0, opt)
        self.assertFalse(rejected)
        self.assertGreater(norm, 0.)
        torch.testing.assert_close(samples[0][0], obs[0]+1)
        for p, initial in zip(params, original, strict=True):
            self.assertFalse(torch.equal(p, initial))
        retained = [p.detach().clone() for p in params]
        with patch.object(imitate, "physical", return_value=before):
            *_, rejected = imitate.window_trial(walk, actor, 3, better, samples, 1, opt)
        self.assertTrue(rejected)
        torch.testing.assert_close(samples[0][0], obs[0]+1)
        torch.testing.assert_close(params, retained)
        # The batched candidate itself never promotes the actor. Replay
        # the fitted offset separately, without the proposed neural step.
        example = torch.zeros_like(actor.swing_offsets)
        example[50, 5] = .1
        with patch.object(imitate, "physical", side_effect=[before, dict(better, steps=4), before]) as replay:
            *_, method, rejected = imitate.window_trial(walk, actor, 3, better, samples, 0, opt, torch.stack([example, -example]))
        self.assertFalse(rejected)
        self.assertEqual(method, "example")
        self.assertEqual(replay.call_count, 3)
        torch.testing.assert_close(params[1:], retained[1:])
        torch.testing.assert_close(params[0], retained[0] + example)

    def test_support_search_keeps_a_control_and_the_previous_prefix(self):
        from miranda_motor.walk_examples import WalkExamples
        samples = WalkExamples.__new__(WalkExamples)
        samples.seed = 713
        samples.env = SimpleNamespace(n=12)
        samples.joints = [3, 5, 6]
        offsets = torch.zeros(240, 93)
        changes = samples.changes(offsets, 32, torch.Generator().manual_seed(0))
        self.assertEqual(changes[0].count_nonzero(), 0)
        self.assertEqual(changes[:, :32].count_nonzero(), 0)
        self.assertGreater(changes[:, 40:60].count_nonzero(), 0)
        torch.testing.assert_close(changes, samples.changes(offsets, 32, torch.Generator().manual_seed(0)))
        self.assertFalse(torch.equal(changes, samples.changes(offsets, 32, torch.Generator().manual_seed(1))))

    def test_physical_gate_requires_load_right_first_and_full_clip_verdict(self):
        walk = FakeWalk()
        env = walk.env
        env.pelvis_site = 2
        walk.targets[24, 2, 0] += .04
        env.mass = torch.tensor([60.])
        env.state = dict(lateral=torch.tensor([.04]), forward=torch.tensor([.02]))
        env.load = torch.tensor([[[500.], [100.]]])
        env.observe = lambda: None
        env.positions = lambda: walk.targets[env.tick][None]
        env.task = SimpleNamespace(step_count=torch.zeros(1), _history={})
        def reset():
            env.tick = 0
            env.task.step_count.zero_()
        walk.reset = reset

        def check(stage, first=-1, count=6, passed=False):
            def step(action):
                env.tick += 1
                if env.tick >= 36:
                    env.task.step_count[0] = min(count, env.tick // 36)
                    env.task._history["last_support"] = [first]
                return None, torch.tensor(False), None, torch.tensor(passed)
            env.step = step
            return imitate.physical(walk, lambda obs: None, stage)["success"]

        self.assertTrue(check(0))
        self.assertTrue(check(1))
        self.assertFalse(check(1, first=1))
        self.assertFalse(check(2, count=1))
        self.assertTrue(check(2))
        self.assertFalse(check(3))
        self.assertTrue(check(3, passed=True))
        env.load[:] = 0.
        self.assertFalse(check(0))

    @unittest.skipUnless(os.getenv("MIRANDA_TEST_HOTFISH"), "requires Vulkan and a full Hotfish backward pass")
    def test_rigid_gradient_and_matching_start(self):
        device = imitate.direct.Device()
        try:
            from miranda_motor.hotfish_walk import markers
            env = imitate.MarkerSimulator(device, 1, "cpu", 713, 0.)
            walk = imitate.HotfishWalk(env, 713)
            torch.testing.assert_close(markers(env, walk.initial), env.positions()[0])
            ticks = imitate.STAGES[0][1]
            bias = MarkerAgent().actor.feedback[-1].bias.detach()[None].requires_grad_()

            def loss(action):
                pos = walk.rollout(lambda obs: action, ticks)
                return imitate.tracking(pos, walk.targets[1:ticks+1], env.sites.lookahead_sites)

            grad, = torch.autograd.grad(loss(bias), bias)
            self.assertGreater(float(grad.norm()), 1.e-6)
            with torch.no_grad():
                delta = .001 * grad / grad.norm()
                measured = (loss(bias + delta) - loss(bias - delta)) / .002
            torch.testing.assert_close(grad.norm(), measured, atol=2.e-7, rtol=.08)
        finally:
            device.wait_idle()


if __name__ == "__main__":
    unittest.main()
