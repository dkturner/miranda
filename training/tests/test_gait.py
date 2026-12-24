"""Kinematic regression checks for the offline clips, independent of the solver."""

import unittest

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from miranda_motor.gait import gait_root, gait_targets, nominal_speed, stride_hz
from miranda_motor.rig import FLOOR, Rig
from miranda_motor.tasks import RUN, WALK, Tasks


def forward_kinematics(rig, q, root):
    """Compose every joint about its measured anchor and native world axis."""
    offsets = {0: root}
    turns = {0: Rotation.identity(len(q))}
    for j, (_, parent, child) in enumerate(rig.joints):
        anchor = rig.anchors[j]
        local = Rotation.from_rotvec(q[:, j, None] * rig.axes[j])
        turns[child] = turns[parent] * local
        offsets[child] = offsets[parent] + turns[parent].apply(anchor) - turns[child].apply(anchor)
    centers = np.stack([offsets[i] + turns[i].apply(rig.centers[i]) for i in range(rig.human)], 1)
    clearance = np.zeros((len(q), 2))
    for side, group in enumerate(rig.soles):
        lowest = []
        for i in group:
            axes = (turns[i] * Rotation.from_quat(rig.quats[i])).as_matrix()
            half_z = np.abs(axes[:, 2]) @ (0.5 * rig.sizes[i])
            lowest.append(centers[:, i, 2] - half_z - FLOOR)
        clearance[:, side] = np.min(lowest, axis=0)
    return centers, clearance


class GaitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rig = Rig()

    def test_rhythm_during_acceleration(self):
        ticks = torch.arange(85)
        d = np.linspace(0, 1, len(ticks))
        t = ticks.numpy() / 60
        tasks = Tasks(len(t), "cpu", 1 / 60, self.rig.height)
        for running in (False, True):
            tasks.reset(
                ticks, torch.full_like(ticks, RUN if running else WALK), torch.tensor(d).float()
            )
            tasks.age[:] = ticks
            cmd = tasks.command().numpy()
            theta = t * 2 * np.pi * stride_hz(nominal_speed(d, running))
            np.testing.assert_allclose(cmd[:, 9], np.sin(theta), atol=2e-6)
            np.testing.assert_allclose(cmd[:, 10], np.cos(theta), atol=2e-6)
            # Velocity is the derivative of reference forward displacement.
            eps = 1e-5
            speed = -(gait_root(t + eps, d, running) - gait_root(t - eps, d, running))[:, 1] / (
                2 * eps
            )
            np.testing.assert_allclose(cmd[:, 8], speed, atol=1e-6)

    def test_bind_limits_mirroring_and_arms(self):
        r = self.rig
        t = np.arange(0, 4.0, 1 / 120)
        lo, hi = np.asarray(r.limits).T
        for running in (False, True):
            for level in (0.0, 0.5, 1.0):
                d = np.full_like(t, level)
                q = gait_targets(r, t, d, running)
                self.assertEqual(q.shape, (len(t), len(r.joints)))
                np.testing.assert_allclose(q[0], 0.0, atol=1e-6)
                self.assertTrue(((q > lo) & (q < hi)).all())
                self.assertLess(np.max(np.abs(np.diff(q, axis=0))), 0.125)
                # Both sides swap roles exactly half a stride later in steady motion.
                period = 1.0 / stride_hz(nominal_speed(level, running))
                mirror = gait_targets(r, t + 0.5 * period, d, running)
                for bone in ("upperleg01", "lowerleg01", "foot", "hip_abduction", "upperarm01"):
                    np.testing.assert_allclose(
                        q[t > 2, r.index(bone + ".L")],
                        mirror[t > 2, r.index(bone + ".R")],
                        atol=1e-5,
                    )
                self.assertGreater(np.min(q[t > 2, r.index("shoulder01.L")]), 0.45)
                # Arm motion opposes the leg on the same side.
                p, _ = forward_kinematics(r, q, gait_root(t, d, running))
                rel = p[t > 2] - p[t > 2, :1]
                wrist, foot = [rel[:, r.names.index(name), 1] for name in ("wrist.L", "foot.L")]
                self.assertLess(np.corrcoef(wrist, foot)[0, 1], -0.7)

    def test_forward_kinematics_stance_and_flight(self):
        r = self.rig
        t = np.arange(0, 5, 1 / 120)
        for running in (False, True):
            for level in (0.0, 0.5, 1.0):
                d = np.full_like(t, level)
                p, gap = forward_kinematics(
                    r, gait_targets(r, t, d, running), gait_root(t, d, running)
                )
                # Full oriented sole boxes, including toes, clear the plane.
                self.assertGreater(gap.min(), -0.0001)
                contact = gap < 1e-5
                self.assertTrue(contact[0].all())
                for i, foot in enumerate(("foot.L", "foot.R")):
                    support = contact[1:, i] & contact[:-1, i]
                    movement = np.diff(p[:, r.names.index(foot)], axis=0)
                    self.assertLess(np.linalg.norm(movement[support], axis=1).max(), 0.0003)
                    self.assertGreater(gap[:, i].max(), 0.025)
                    self.assertGreater(np.sum(contact[1:, i] & ~contact[:-1, i]), 2)
                # Walking includes double support. Running includes measurable flight.
                if running:
                    self.assertGreater(np.mean(gap.min(1) > 0.008), 0.01)
                    self.assertFalse(contact[t > 1].all(1).any())
                else:
                    self.assertTrue(contact.any(1).all())
                    self.assertGreater(np.mean(contact.all(1)), 0.08)


if __name__ == "__main__":
    unittest.main()
