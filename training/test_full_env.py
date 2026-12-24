"""Exercise the real Standing reset, score and muscle code without a GPU."""

import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch
from training.body import Body

from training.full_env import FreeStanding, WALK_SPEED
from training.body import DT
from training.full_eval import evaluate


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


class ZeroActor(torch.nn.Module):
    def forward(self, observations):
        return observations.new_zeros(len(observations), 67), observations[:, 0]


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

    def test_walking_tracks_pelvis_per_lane_and_signals_the_actor(self):
        env = self.env
        env.set_actions(["standing", "walking"])
        env.reset()
        self.assertEqual(env.observe().shape, (2, 269))
        torch.testing.assert_close(env.goal[:, :2], torch.eye(2))
        torch.testing.assert_close(env.goal[:, 5], torch.tensor([0., -WALK_SPEED]))
        env.lane_ticks[:] = 60
        torch.testing.assert_close(env.walk_target() - env.walk_origin, env.walk_velocity.expand(2, -1))
        error = env.stance.features(env)[1]
        torch.testing.assert_close(error[0], (env.previous_com[0, :2] - env.stance.station))
        torch.testing.assert_close(error[1], torch.tensor([0., WALK_SPEED]))
        idle, _ = env.task_reward(env.poses[:, 0, :3])
        env.poses[1, 0, :2] = env.walk_target()[1]
        env.velocity[1, :2] = env.walk_velocity
        moving, fall = env.task_reward(env.poses[:, 0, :3])
        self.assertFalse(fall.any())
        self.assertGreater(float(moving[1] - idle[1]), .4*DT)
        torch.testing.assert_close(idle[0], moving[0])
        self.assertEqual(float(env.stance.last_measures["error"][1]), 0.)
        env.reset(instances=[0])
        self.assertEqual(env.lane_ticks.tolist(), [0, 60])
        torch.testing.assert_close(env.walk_target()[1], env.walk_velocity + env.walk_origin[1])
        env.reset(instances=[1])
        torch.testing.assert_close(env.walk_target(), env.walk_origin)
        self.assertEqual(env.goal[1, 1].item(), 1.)

    def test_stationary_survivor_does_not_complete_a_walk(self):
        env = self.env
        env.set_actions(["walking"])
        out = evaluate(env, ZeroActor(), np.zeros((2, 2)), 4, 0., 3)
        self.assertEqual(out["survivors"], 2)
        self.assertEqual(out["walk_completions"], 0)
        self.assertAlmostEqual(out["walk_tracking_fraction"], 0., places=6)
        self.assertGreater(out["pelvis_tracking_error_m"], 0)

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

    def test_arm_release_with_noise_and_restoration(self):
        env = self.env
        raw = self.zeros.clone()
        raw[:, :21], raw[:, 21:44], raw[:, 44:] = 0.05, 0.15, 0.4
        arms = [i for i, h in enumerate(env.body.hinges)
                if h.name.split(".")[0] in ("shoulder01", "upperarm01", "lowerarm01")]
        self.assertEqual(len(arms), 6)
        muscles = [2*i + side for i in arms for side in (0, 1)]
        others = [i for i in range(46) if i not in muscles]

        def act(relax):
            rng = torch.Generator().manual_seed(302)
            return env.act(raw, 30., rng, relax_arms=relax)

        with patch.object(env, "step", side_effect=lambda excitation: excitation):
            normal = act(False)
            released = act(True)
            self.assertTrue((released[:, muscles] == 0).all())
            torch.testing.assert_close(released[:, others], normal[:, others])
            torch.testing.assert_close(env.stance.q_ref[:, arms], env.joint[:, arms, 0])
            self.assertTrue((env.stance.d[:, arms] == 0).all())
            self.assertTrue((env.stance.c[:, arms] == 0).all())
            torch.testing.assert_close(act(False), normal)
            self.assertTrue(normal[:, muscles].any())

        env.activation.fill_(0.4)
        act(True)
        self.assertTrue(((env.activation[:, muscles] > 0) & (env.activation[:, muscles] < 0.4)).all())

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
