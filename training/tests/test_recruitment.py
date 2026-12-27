"""Check inverse targets against the actual motor and activation filters."""
import unittest

import numpy as np
import torch

from miranda_motor.marker_clips import animation_pose
from miranda_motor.muscle import DT, INNER, Pairs, excitation, recruitment_command
from miranda_motor.recruitment import dynamics, walking_plan
from miranda_motor.rig import Rig
from miranda_motor.tasks import WALK


class RecruitmentTests(unittest.TestCase):
    def test_inverse_pair_commands_include_release_coactivation_and_unilateral_drive(self):
        desired = torch.tensor([[[0., 0.], [1., 1.], [.4, .4], [.8, .2], [0., 1.], [.7, 0.]]])
        raw = recruitment_command(torch.zeros(1, 6), desired)
        _, drive, tension = raw.chunk(3, 1)
        self.assertTrue(torch.isfinite(raw).all())
        torch.testing.assert_close(excitation(drive, tension), desired, atol=1.e-6, rtol=0)

    def test_reference_replays_from_rest_with_delayed_excitation_and_ground_balance(self):
        rig = Rig()
        q, root = animation_pose(rig, WALK, 0.)
        goal, active, desired, forces = walking_plan()
        self.assertEqual(len(desired), len(q)-1)
        self.assertTrue(np.allclose(active[0], 0.))
        self.assertGreaterEqual(forces[..., 2].min(), -1.e-6)
        self.assertTrue((np.linalg.norm(forces[..., :2], axis=2) <= .9 * forces[..., 2] + 1.e-5).all())
        wrench, torque, pivot, axis, subtree, _ = dynamics(rig, q, root)
        np.testing.assert_allclose(forces.sum(1), wrench[:-1, :3], atol=1.e-5)
        pairs = Pairs(rig, 1, "cpu")
        raw = recruitment_command(torch.Tensor(goal)/pairs.span, torch.Tensor(desired))
        angles = torch.Tensor(q)
        speed = torch.Tensor(np.gradient(q, DT, axis=0))
        delivered = []
        for tick, command in enumerate(raw):
            torch.testing.assert_close(pairs.active[0], torch.Tensor(active[tick]), atol=2.e-6, rtol=0.)
            pairs.set_target(command[None], 0.)
            torch.testing.assert_close(pairs.reference[0], angles[tick], atol=1.e-6, rtol=0.)
            joint = torch.stack((angles[tick], speed[tick]), -1)[None]
            delivered.append(torch.stack([pairs.forces(joint)[0] for _ in range(INNER)]).mean(0)[0])
        # During single support the entire ground wrench acts below this hip.
        hip = rig.index("hip_abduction.L")
        stance = np.arange(25, 35)
        np.testing.assert_allclose(subtree[hip] @ forces[stance], wrench[stance, :3], atol=1.e-5)
        moment = wrench[stance, 3:] - np.cross(pivot[stance, hip], wrench[stance, :3])
        required = torque[stance, hip] - (moment * axis[stance, hip]).sum(-1)
        actual = torch.stack(delivered).numpy()[stance, hip] * rig.caps[hip]
        np.testing.assert_allclose(actual, required, atol=.001)
