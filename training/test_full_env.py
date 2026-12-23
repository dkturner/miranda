"""Exercise the real Standing reset, score and muscle code without a GPU."""

import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch
from training.body import Body

from training.full_env import FreeStanding


def synthetic_body():
    bind = {"spine05": np.array([0.0, 0.0, 1.0]), "head": np.array([0.0, 0.0, 1.67])}
    limb = {
        "upperleg01": (0.1, 0, 0.93),
        "lowerleg01": (0.1, 0.05, 0.52),
        "foot": (0.1, 0, 0.075),
        "toe1-1": (0.1, -0.2, 0.02),
        "shoulder01": (0.1, 0, 1.57),
        "upperarm01": (0.25, 0, 1.54),
        "lowerarm01": (0.45, 0, 1.3),
        "finger3-1": (0.7, 0, 1.0),
        "wrist": (0.6, 0, 1.12),
    }
    for suffix, sign in ((".L", 1), (".R", -1)):
        for name, (x, y, z) in limb.items():
            bind[name + suffix] = np.array([sign * x, y, z])
    return Body(bind, braced=False)


class TestFreeStanding(unittest.TestCase):
    def setUp(self):
        body = synthetic_body()
        names = [h.name for h in body.hinges]
        layout = {
            "joints": names,
            "impedance": {
                "speed_scale": [1.0] * 46,
                "stretch_gain": [
                    0.0 if name.startswith("foot.") else 0.55 for name in names for _ in range(2)
                ],
                "torso_axis": (0.0, 0.0, 1.0),
                "station": (0.0, 0.0),
                "pelvis_height_m": 1.0,
                "joint_D": ["spine05", "upperleg01.L", "upperleg01.R"],
            },
        }
        # Supply static snapshots in place of the native Vulkan solver only.
        world = Mock()
        world.pose_tensor = torch.zeros(2, body.count, 7)
        world.pose_tensor[:, :, 6] = 1.0
        world.pose_tensor[:, 0, 2] = 1.0
        world.joint_tensor = torch.zeros(2, 23, 2)
        world.joint_tensor[:, 1, 0] = 0.03
        world.contact_force_tensor = torch.zeros(2, body.count, 3)
        body.model = Mock()
        body.model.compile.return_value = world
        for context in (
            patch("training.body.tensor"),
            patch.object(FreeStanding, "snapshot", lambda _, x: x),
            patch("training.control.Impedance", side_effect=AssertionError("unexpected teacher")),
        ):
            context.start()
            self.addCleanup(context.stop)
        self.env = FreeStanding(None, body, 2, layout)
        self.zeros = torch.zeros(2, 67)

    def test_cold_start_and_partial_reset(self):
        env = self.env
        self.assertFalse(env.reflexes)
        self.assertEqual(env.observe().shape, (2, 269))
        self.assertEqual(len(env.action_spec), 67)
        torch.testing.assert_close(env.stance.q_ref, env.joint[:, :, 0])
        self.assertTrue((env.activation == 0).all())
        raw = self.zeros.clone()
        raw[:, :21], raw[:, 21:44], raw[:, 44:] = 0.05, 0.15, 0.4
        env.act(raw, 0.0, None)
        self.assertTrue((env.activation > 0).all())
        self.assertTrue((env.muscle_diagnostics[:, :, 4] == 0).all())
        env.stance.velocity.fill_(0.123)
        before = env.observe().clone()
        env.reset(instances=[1])
        torch.testing.assert_close(env.observe()[0], before[0])
        self.assertTrue((env.activation[1] == 0).all())
        self.assertTrue((env.stance.velocity[1] == 0).all())
        self.assertTrue((env.stance.d[1] == 0).all())
        self.assertTrue((env.stance.c[1] == 0).all())
        self.assertEqual(env.lane_ticks.tolist(), [1, 0])
        self.assertEqual(env.world.step.call_count, 3)  # No hidden warm-up on reset.

    def test_direct_commands_and_sensor_only_feedback(self):
        env = self.env
        raw = self.zeros.clone()
        raw[:, :21] = 100.0
        raw[:, 21:44] = 1.0
        raw[1, 44:] = 0.25
        u = env.stance.tick(env, raw)
        torch.testing.assert_close(u[0], torch.zeros(46))
        torch.testing.assert_close(u[1, ::2], torch.full((23,), 0.5))
        torch.testing.assert_close(u[1, 1::2], torch.zeros(23))
        ids = env.stance.ref_indices
        torch.testing.assert_close(env.stance.q_ref[0, ids], env.stance.hi[ids] - 0.02)
        env.com_velocity.fill_(1.0)
        env.previous_com[:, :2] += 1.0
        torch.testing.assert_close(env.feedback_excitation(u), u)
        torch.testing.assert_close(env.stance.velocity, torch.full((2, 2), 0.18))

    def test_release_and_co_contraction(self):
        env = self.env
        raw = self.zeros.clone()
        # Both lanes at identical angles, with different common drive.
        raw[0, 44:] = 0.15
        raw[1, 44:] = 0.55
        u = env.stance.tick(env, raw)
        env.activation.copy_(u)
        torque = env.forces(u, 0.0)[-1][:, 0]
        torch.testing.assert_close(torque, torch.zeros_like(torque))
        env.joint[:, 0, 0] = 0.025
        torque = env.forces(u, 0.0)[-1][:, 0]
        self.assertLess(torque[1], torque[0])
        self.assertLess(torque[0], 0)
        env.activation.zero_()
        raw[:, 44:] = 0.0
        raw[:, :21] = 0.15
        u = env.stance.tick(env, raw)
        self.assertTrue((env.forces(u, 1 / 180)[3] == 0).all())


if __name__ == "__main__":
    unittest.main()
