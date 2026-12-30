"""Whole-body IK alignment, activation feedback, curriculum and physical replay."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
import torch
from torch.nn import functional as F

from miranda_motor.gait_training import Trainer, curriculum
from miranda_motor.ik import WalkPlan, WalkWorld
from miranda_motor.muscle import DT, INNER, Pairs
from miranda_motor.recurrent import GaitPolicy, MEMORY, gait_clock
from miranda_motor.rig import Rig
from miranda_motor.teacher import STEP_TICKS, yaw_momentum
from miranda_motor.walking_support import ground_support


class RecurrentWalkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rig = Rig()
        cls.plan = WalkPlan(cls.rig)

    def test_support_counter_swing_and_joint_clearance(self):
        m, rig = self.plan.motion, self.rig
        root = m.positions[:, 0] - rig.centers[0]
        q = m.angles
        lo, hi = np.asarray(rig.limits).T
        self.assertTrue(((lo + .05 < q) & (q < hi - .05)).all())
        self.assertLess(np.abs(m.rates).max(), 3.)
        correction, _, load = ground_support(rig, q, root, gap=.001)
        self.assertGreater(load.min(), 0.)
        np.testing.assert_allclose(correction, 0., atol=1.e-5)
        fixed = q.copy()
        shoulders = [rig.index("upperarm01" + side) for side in (".L", ".R")]
        fixed[:, shoulders] = q[0, shoulders]
        moving = yaw_momentum(rig, q, root)
        still = yaw_momentum(rig, fixed, root)
        self.assertLess(np.linalg.norm(moving), .1 * np.linalg.norm(still))
        self.assertLess(np.linalg.norm(np.gradient(moving, DT)), .1 * np.linalg.norm(np.gradient(still, DT)))
        clock = gait_clock(self.plan.ticks)
        torch.testing.assert_close(clock[0, 0], clock[2 * STEP_TICKS, 0], atol=1.e-6, rtol=0.)

    def test_solved_commands_and_frame_alignment(self):
        p = self.plan
        self.assertEqual(p.targets.shape, (240, 93))
        self.assertEqual(p.readings.shape, (240, 322))
        self.assertTrue(((p.targets >= 0.) & (p.targets <= 1.)).all())
        self.assertEqual(p.previous[0].abs().sum(), 0.)
        starts = torch.tensor([0, 43, 215])
        obs, previous, actions = p.window(starts, 25)
        torch.testing.assert_close(previous[1:], p.targets[starts[1:]-1])
        torch.testing.assert_close(actions[-1], p.targets[starts+24])
        torch.testing.assert_close(obs[0], p.readings[starts])
        with self.assertRaises(ValueError):
            p.window(starts+1, 25)
        pairs = Pairs(self.rig, p.ticks, "cpu")
        goal = pairs.lo + .015 + p.targets[:, :31] * (pairs.hi - pairs.lo - .03)
        reference = torch.lerp(p.reference, goal, pairs.filter)
        torch.testing.assert_close(reference, p.angles, rtol=0., atol=1.e-6)
        active = p.active
        for _ in range(INNER):
            active = torch.lerp(active, p.targets[:, 31:].reshape(-1, 31, 2), pairs.alpha)
        torch.testing.assert_close(active[:-1], p.active[1:], rtol=0., atol=1.e-6)

    def test_recurrent_paths_and_absolute_clock(self):
        policy = GaitPolicy(self.rig, self.plan.ticks)
        starts = torch.tensor([7, 67])
        x, previous, y = self.plan.window(starts, 4)
        seen = []
        handle = policy.register_forward_hook(lambda _, inputs, output: seen.append((inputs, output)))
        prediction = policy.unroll(x[0], starts, previous, 4, lambda action, t: x[t+1])
        handle.remove()
        self.assertEqual(prediction.shape, y.shape)
        self.assertIsNone(seen[0][0][3])
        self.assertEqual(seen[0][1][1].shape, (2, MEMORY))
        for i in range(1, 4):
            obs, tick, prev, mem = seen[i][0]
            torch.testing.assert_close(obs, x[i])
            torch.testing.assert_close(tick, starts+i)
            self.assertIs(prev, seen[i-1][1][0])
            self.assertIs(mem, seen[i-1][1][1])
        for grad in torch.autograd.grad(F.mse_loss(prediction[-1], y[-1]), seen[0][1]):
            self.assertTrue(grad.isfinite().all())
            self.assertGreater(grad.norm().item(), 0.)

    def test_progressive_mse_and_resume(self):
        self.assertEqual([s.length for s in curriculum(240)], [4, 12, 25, 48, 96, 240])
        env = SimpleNamespace(n=2, place=torch.device("cpu"), rig=self.rig)
        with TemporaryDirectory() as folder:
            t = Trainer(env, self.plan, folder, fit_steps=1, physical_steps=2)
            predictions = []
            h = t.policy.register_forward_hook(lambda _, x, y: predictions.append((x[1], y[0].detach())))
            value = t.step()
            h.remove()
            indices, predictions = map(torch.stack, zip(*predictions))
            self.assertEqual(value, F.mse_loss(predictions, self.plan.targets[indices]).item())
            t.save()
            u = Trainer(env, self.plan, Path(folder))
            self.assertEqual(u.stage.length, 12)
            self.assertEqual(u.update, 1)
            self.assertEqual(u.history, t.history)
            torch.testing.assert_close(t.policy.state_dict(), u.policy.state_dict())
            self.assertAlmostEqual(t.step(), u.step(), places=8)
            u.step()
            self.assertTrue(u.stage.physical)
            self.assertEqual(u.stage.length, 48)

    @unittest.skipUnless(os.environ.get("MIRANDA_TEST_HOTFISH"), "requires Vulkan")
    def test_physical_feedback_and_muscle_gradient(self):
        from hotfish import direct
        device = direct.Device()
        try:
            world = WalkWorld(device, 2, backend="cpu", noise=0.)
            starts = torch.tensor([0, 74])
            x = world.begin(self.plan, starts)
            torch.testing.assert_close(x, self.plan.readings[starts], atol=1.e-5, rtol=1.e-5)
            torch.testing.assert_close(world.teacher_command(self.plan, starts), self.plan.targets[starts],
                                       atol=1.e-5, rtol=1.e-5)
            a = self.plan.targets[starts].clone().requires_grad_()
            obs = world.advance(a)
            self.assertTrue(obs.isfinite().all())
            torch.testing.assert_close(obs[:, 9:40], world.joint[..., 0])
            torch.testing.assert_close(world.active, self.plan.active[starts+1], atol=1.e-6, rtol=0.)
            self.assertFalse(torch.allclose(obs, self.plan.readings[starts+1]))
            live = world.teacher_command(self.plan, starts + 1)
            self.assertFalse(live.requires_grad)
            self.assertTrue(((0. <= live) & (live <= 1.)).all())
            self.assertFalse(torch.allclose(live, self.plan.targets[starts + 1]))
            grad, = torch.autograd.grad(obs.sum(), a)
            self.assertGreater(grad[:, :31].norm().item(), 0.)
            self.assertGreater(grad[:, 31:].norm().item(), 0.)
        finally:
            device.wait_idle()

    @unittest.skipUnless(os.environ.get("MIRANDA_TEST_HOTFISH"), "requires Vulkan")
    def test_teacher_walk_in_free_simulation(self):
        from hotfish import direct
        from miranda_motor.gait_app import Replay

        device = direct.Device()
        try:
            world = WalkWorld(device, 1, noise=0.)
            plan = WalkPlan(world.rig, world.place)
            replay = Replay(world, plan, None)
            samples = []
            while True:
                done = replay.step()
                samples.append(world.joint[0, :, 0])
                if done:
                    break
            self.assertFalse(replay.fell)
            self.assertEqual(replay.tick, plan.ticks)
            self.assertGreaterEqual(world.task.step_count.item(), 5)
            self.assertGreater(replay.origin - world.poses[0, 0, 1].item(), .5)
            angles = torch.stack(samples)
            margin = torch.minimum(angles - world.pairs.lo, world.pairs.hi - angles)
            limbs = [i for i, (name, _, _) in enumerate(world.rig.joints) if name.endswith((".L", ".R"))]
            self.assertGreaterEqual(margin[:, limbs].amin().item(), 0.)
        finally:
            device.wait_idle()
