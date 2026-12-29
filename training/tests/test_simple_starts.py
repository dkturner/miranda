import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from simple.ik import solve_gait, solve_rest
from simple.model import (
    _FLOOR, _FLOOR_POSITION, _HIPS, _HIP_TO_KNEE, _KNEE_REST, _LOWER, _LOWER_CENTER, _UPPER_CENTER,
)
from simple.starts import StartRanges, sample_starts


class StartTests(unittest.TestCase):
    def test_repeatable_mix_and_coverage(self):
        mix = {"single": 2, "diagonal": 1, "moving": 1}
        a = sample_starts(32, seed=7, mix=mix)
        b = sample_starts(32, seed=7, mix=mix)
        for left, right in zip(a.state, b.state, strict=True):
            np.testing.assert_array_equal(left, right)
        np.testing.assert_array_equal(a.kind, b.kind)
        self.assertFalse(np.array_equal(a.state[0], sample_starts(32, seed=8, mix=mix).state[0]))
        single = a.lifts[a.kind == "single"] > 0
        np.testing.assert_array_equal(single.sum(0), [4, 4, 4, 4])
        np.testing.assert_array_equal(single.sum(1), 1)
        pair = a.lifts[a.kind == "diagonal"] > 0
        np.testing.assert_array_equal(pair.sum(0), [4, 4, 4, 4])
        np.testing.assert_array_equal(pair.sum(1), 2)
        np.testing.assert_array_equal(pair, pair[:, ::-1])
        vy = a.state[2][0, a.kind == "moving", 1]
        self.assertEqual((vy > 0).sum(), 4)
        self.assertEqual((vy < 0).sum(), 4)

    def test_connected_bodies_and_clearances(self):
        batch = sample_starts(120, seed=81)
        pos, quat, vel, spin = batch.state
        for field in batch.state:
            self.assertTrue(np.isfinite(field).all())
            self.assertEqual(field.dtype, np.float32)
            self.assertEqual(field.shape[:2], (10, 120))
        np.testing.assert_allclose(np.linalg.norm(quat, axis=-1), 1., atol=1e-6)
        np.testing.assert_allclose(pos[-1] - _FLOOR_POSITION, 0., atol=1e-6)
        np.testing.assert_array_equal(vel[-1], 0.)
        np.testing.assert_array_equal(spin[-1], 0.)

        # Check the assembled rigid poses independently of the IK targets.
        frames = Rotation.from_quat(quat.reshape(-1, 4)).as_matrix().reshape(10, 120, 3, 3)
        anchors = np.column_stack((_HIPS, np.zeros(4)))
        hips = pos[0] + np.einsum("bij,kj->kbi", frames[0], anchors)
        upper, lower = frames[1:9:2], frames[2:9:2]
        np.testing.assert_allclose(hips, pos[1:9:2] + _UPPER_CENTER*upper[..., 2], atol=1e-6)
        knees = hips - _HIP_TO_KNEE * upper[..., 2]
        np.testing.assert_allclose(knees, pos[2:9:2] + _LOWER_CENTER*lower[..., 2], atol=1e-6)
        floor = _FLOOR_POSITION[2] + _FLOOR.size[2]/2
        half = np.asarray(_LOWER.size)/2
        z = lower[..., 2, :]
        edge = pos[2:9:2, :, 2] - z[..., 2]*half[2] - abs(z[..., :2]) @ half[:2]
        np.testing.assert_allclose(edge.T - floor, batch.lifts, atol=1e-6)
        self.assertTrue((pos[2:9:2, :, 2] - abs(z) @ half >= floor - 1e-6).all())
        bend = np.arccos((upper[..., 2] * lower[..., 2]).sum(-1))
        rest = solve_rest()
        self.assertTrue((bend[:, batch.kind == "crouch"] > rest.angles[1] + _KNEE_REST).all())

    def test_ranges_and_gait_phases(self):
        ranges = StartRanges(lift=(.15, .15), shallow_drop=0., foot_shift=0., tilt=0.)
        batch = sample_starts(4, seed=3, mix={"single": 1}, ranges=ranges)
        np.testing.assert_allclose(batch.lifts.max(1), .15)
        gait = solve_gait()
        batch = sample_starts(8, seed=3, mix={"gait": 1}, gait=gait)
        np.testing.assert_array_equal(np.sort(batch.gait_tick) * 8 // len(gait.angles), np.arange(8))
        for i, tick in enumerate(batch.gait_tick):
            for field, reference in zip(batch.state, gait.initial_state(int(tick)), strict=True):
                np.testing.assert_array_equal(field[:, i], reference[:, 0])

    def test_invalid_settings(self):
        for mix in ({}, {"crouch": -1}, {"gait": np.nan}, {"typo": 1}):
            with self.assertRaises(ValueError):
                sample_starts(4, seed=1, mix=mix)
        with self.assertRaises(ValueError):
            StartRanges(lift=(.4, .1))
        with self.assertRaises(ValueError):
            sample_starts(1, seed=1, mix={"single": 1}, ranges=StartRanges(lift=(4., 4.)))
