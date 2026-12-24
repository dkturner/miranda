import unittest

import numpy as np
import torch

from miranda_motor.course import LEVELS, NAMES, MarkerCourse
from miranda_motor.marker_clips import Landmarks, animation
from miranda_motor.marker_policy import MarkerMotor, N_OBS
from miranda_motor.rig import Rig


class MarkerTracking(unittest.TestCase):
    def test_bind_and_trajectories(self):
        rig = Rig()
        sites = Landmarks(rig)
        self.assertEqual(len(set(sites.names)), 12)
        bind = sites.forward(rig, np.zeros((1, len(rig.joints))), np.zeros((1, 3)))
        np.testing.assert_allclose(bind[0], sites.bind)
        for skill, name in enumerate(NAMES):
            with self.subTest(name=name):
                clip = animation(rig, sites, skill, LEVELS[-1])
                self.assertEqual(clip.shape[1:], (12, 3))
                self.assertTrue(np.isfinite(clip).all())
                if name == "stairs":
                    for foot in ("foot.L", "foot.R"):
                        i = sites.names.index(foot)
                        self.assertGreater(clip[-1, i, 2] - clip[0, i, 2], .14)
                if name == "crouch":
                    heights = clip[:, sites.names.index("pelvis"), 2]
                    self.assertGreater(heights[0] - heights.min(), .3)
                    self.assertAlmostEqual(heights[0], heights[-1], places=5)
                if name == "look":
                    self.assertGreater(np.ptp(clip[:, sites.names.index("nose"), 0]), .05)

    def test_mixed_course_and_action_shape(self):
        rng = np.random.default_rng(21)
        course = MarkerCourse()
        skills, levels = course.sample(64, rng)
        np.testing.assert_array_equal(np.bincount(skills), np.full(8, 8))
        self.assertTrue(np.all(levels == 0))
        with torch.no_grad():
            self.assertEqual(MarkerMotor()(torch.zeros(2, N_OBS)).shape, (2, 93))
