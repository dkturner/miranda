import os
import unittest

import numpy as np
from hotfish import direct

from simple.ik import solve_gait, solve_rest
from simple.model import (
    _FLOOR, _FLOOR_POSITION, _LOWER, _MAX_FORCE, _MOMENT_ARM, _SEGMENT_MASS,
    _TORSO_MASS, _muscle_step,
)
from simple.sensors import GRAVITY, PADS


class RecoveryTests(unittest.TestCase):
    def test_static_balance(self):
        rest = solve_rest()
        pos, _, _, _ = rest.initial_state()
        mass = _TORSO_MASS + 8*_SEGMENT_MASS
        centre = pos[1:9, 0, 1].sum() * _SEGMENT_MASS / mass
        self.assertAlmostEqual(rest.offset, centre, places=6)
        commands, _ = _muscle_step(rest.activations, [(q, 0.) for q in rest.angles])
        torque = np.array(commands) * _MAX_FORCE * _MOMENT_ARM
        np.testing.assert_allclose(torque[::2], 0., atol=.001)
        self.assertTrue((torque[1::2] < 0).all())
        self.assertTrue(((rest.activations >= 0) & (rest.activations <= 1)).all())

    def test_displaced_starts(self):
        rest = solve_rest()
        lifts = [.25, 0., 0., 0.]
        for height, gaps in [(rest.height, lifts), (1.22, np.zeros(4))]:
            pos, quat, _, _ = rest.initial_state(height=height, lifts=gaps)
            x, _, _, w = quat[list(PADS), 0].T
            edge = pos[list(PADS), 0, 2] - _LOWER.size[2]/2 * (1-2*x*x) - _LOWER.size[1]*x*w
            np.testing.assert_allclose(edge - (_FLOOR_POSITION[2] + _FLOOR.size[2]/2), gaps, atol=1e-6)

    @unittest.skipUnless(os.getenv("MIRANDA_TEST_HOTFISH"), "requires Vulkan")
    def test_recover_and_hold(self):
        import torch
        from simple.recovery import RecoveryOptimizer

        rest = solve_rest()
        cases = [
            rest.initial_state(),
            rest.initial_state(lifts=(.25, 0., 0., 0.)),
            rest.initial_state(height=1.22),
            solve_gait().initial_state(52),
            rest.initial_state(speed=.55),
        ]
        initial = tuple(np.concatenate(field, axis=1) for field in zip(*cases, strict=True))
        device = direct.Device()
        try:
            solver = RecoveryOptimizer(device, len(cases), target=rest)
            plan = solver.solve(initial, iterations=10)
            actions = plan.activations
            self.assertEqual(actions.shape, (solver.ticks + solver.hold, len(cases), 16))
            self.assertTrue(((actions >= 0) & (actions <= 1)).all())
            hold = actions[-solver.hold:]
            torch.testing.assert_close(hold, actions.new_tensor(rest.activations).expand_as(hold))
            self.assertTrue((plan.loss <= plan.baseline_loss).all())
            self.assertTrue((plan.loss[1:] < plan.baseline_loss[1:]).all())
            self.assertTrue((plan.angle_rms < .05).all(), plan.angle_rms)
            self.assertTrue((plan.speed_rms < .15).all(), plan.speed_rms)
            self.assertTrue((plan.spin_rms < .2).all(), plan.spin_rms)
            self.assertTrue((plan.tilt_rms < .05).all(), plan.tilt_rms)
            weight = -GRAVITY[2] * (_TORSO_MASS + 8*_SEGMENT_MASS)
            self.assertTrue((plan.pad_loads > weight/8).all(), plan.pad_loads)
        finally:
            device.wait_idle()
