"""Verify the terrain-policy bridge with the cached release, without a graphics device."""
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from miranda_motor.muscle import DT, Pairs
from miranda_motor.rig import Rig
from myodyssey_adapter.controller import Controller

WEIGHTS = Path(__file__).resolve().parents[1] / "runs/myodyssey/myodyssey_policy.pt"


@unittest.skipUnless(WEIGHTS.is_file() and find_spec("myodyssey"), "optional Myodyssey weights and code")
class AdapterTests(unittest.TestCase):
    def test_live_feedback_terrain_and_reset(self):
        rig = Rig(terrain="steps")
        p = Pairs(rig, 1, "cpu")
        env = SimpleNamespace(rig=rig, n=1, j=p.width, pairs=p, dt=DT, place="cpu",
                              poses=torch.from_numpy(np.column_stack((rig.centers, rig.quats))).float()[None],
                              joint=torch.zeros(1, p.width, 2), vel=torch.zeros(1, len(rig.names), 3),
                              ang=torch.zeros(1, 3), task=SimpleNamespace(age=torch.zeros(1)))
        adapter = Controller(env, WEIGHTS, 2, 0.)
        inputs = []
        hook = adapter.net.register_forward_pre_hook(lambda _, args: inputs.append(args[0].clone()))
        try:
            at_rest = adapter.action()
            self.assertEqual(at_rest.shape, (1, 3 * p.width))
            self.assertTrue(torch.isfinite(at_rest).all())
            self.assertEqual(inputs[0].shape, (1, 844 + 121))
            grid = inputs[0][0, -121:]
            self.assertGreater(grid.max().item(), 0)
            self.assertEqual(grid.min().item(), 0)

            # A measured left knee perturbation at the same reference time
            # changes the policy input and consequently the muscle command.
            knee = rig.index("lowerleg01.L")
            env.joint[0, knee, 0] = 0.2
            changed = adapter.action()
            self.assertFalse(torch.allclose(at_rest[:, p.width:], changed[:, p.width:]))
            env.joint.zero_()
            torch.testing.assert_close(adapter.action(), at_rest)
        finally:
            hook.remove()
