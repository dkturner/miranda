import os
import unittest
from math import cos, sin

import numpy as np
from hotfish import direct

from simple.model import DT, MUSCLE_COUNT, SUBSTEPS, build_model, compile_rollout


class SimpleWalkerTests(unittest.TestCase):
    def test_rest_pose_and_motor_count(self):
        model = build_model()
        self.assertEqual(model.action_count, 8)
        poses = model.rigid_rest_poses
        self.assertEqual(len(poses), 10)
        np.testing.assert_allclose(poses[0].position, [0, 0, 0])
        np.testing.assert_allclose(poses[-1].position, [0, 0, -1.5])
        hips = ((0.6, -1), (-0.6, -1), (0.6, 1), (-0.6, 1))
        for i, (x, y) in enumerate(hips):
            upper, lower = poses[1 + 2*i:3 + 2*i]
            np.testing.assert_allclose(upper.position, [x, y - 0.5*sin(0.75), -0.5*cos(0.75)])
            knee = np.array([x, y - sin(0.75), -cos(0.75)])
            shin = np.array([0, sin(0.15), -cos(0.15)]) * 0.625
            np.testing.assert_allclose(lower.position, knee + shin/2, atol=1e-6)

    @unittest.skipUnless(os.getenv("MIRANDA_TEST_HOTFISH"), "requires Vulkan")
    def test_motor_gradients_through_floor_contact(self):
        import torch

        device = direct.Device()
        try:
            model = build_model()
            poses = model.rigid_rest_poses
            pos = torch.tensor([p.position for p in poses])[:, None]
            quat = torch.tensor([p.orientation for p in poses])[:, None]
            initial = (pos, quat, torch.zeros_like(pos), torch.zeros_like(pos))
            rollout = compile_rollout(device, model).as_torch()
            steps = round(0.25 / DT) * SUBSTEPS
            commands = torch.full((steps, MUSCLE_COUNT, 1), 0.5, requires_grad=True)

            def loss(actions):
                _, (angles, *_) = rollout(initial, actions)
                return angles[-1].square().mean()

            grad, = torch.autograd.grad(loss(commands), commands)
            self.assertTrue(torch.isfinite(grad).all())
            self.assertTrue((grad.abs().amax(dim=0) > 1e-6).all())
            with torch.no_grad():
                delta = 0.003 * grad / grad.norm()
                measured = (loss(commands + delta) - loss(commands - delta)) / 0.006
                torch.testing.assert_close(grad.norm(), measured, rtol=0.02, atol=1e-5)
        finally:
            device.wait_idle()
