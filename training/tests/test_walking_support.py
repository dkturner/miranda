import unittest

import numpy as np

from miranda_motor.gait import gait_root, gait_targets
from miranda_motor.marker_clips import Landmarks, animation_pose
from miranda_motor.muscle import DT
from miranda_motor.rig import Rig
from miranda_motor.tasks import WALK
from miranda_motor.walking_support import ground_support, walking_clock


class WalkingSupportTests(unittest.TestCase):
    def test_pressure_point_stays_in_sole_support_while_feet_keep_their_path(self):
        rig = Rig()
        sites = Landmarks(rig)
        feet = [sites.names.index("foot" + side) for side in (".L", ".R")]
        for level in (0., .5, 1.):
            with self.subTest(level=level):
                q, root = animation_pose(rig, WALK, level)
                t = np.arange(len(q)) * DT
                clock = walking_clock(t, level)
                d = np.full_like(t, level)
                original = gait_root(clock, d, False)
                reference = gait_targets(rig, clock, d, False)
                error, _, load = ground_support(rig, q, root)
                # Exclude the three endpoint samples with one-sided derivatives.
                self.assertLess(np.linalg.norm(error[3:-3], axis=1).max(), .01)
                self.assertGreater(load.min(), 0.)
                np.testing.assert_allclose(root[[0, 1, -1]], original[[0, 1, -1]], atol=1e-9)
                if level == 0:
                    self.assertAlmostEqual(-root[round(1/DT), 1], .1875, delta=.005)
                expected_feet = sites.forward(rig, reference, original)[:, feet]
                actual_feet = sites.forward(rig, q, root)[:, feet]
                self.assertLess(np.linalg.norm(actual_feet - expected_feet, axis=-1).max(), .025)


if __name__ == "__main__":
    unittest.main()
