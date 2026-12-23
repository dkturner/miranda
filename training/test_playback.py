from queue import Queue
from types import SimpleNamespace
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from .body import DT
from .playback import PosePlayback, ReplayStream, interpolate_poses


class ReplayTests(unittest.TestCase):
    def test_short_arc_across_quaternion_sign_change(self):
        poses = np.zeros((2,1,7))
        poses[:,0,0] = [0.,2.]
        poses[:,0,3:] = Rotation.from_euler("z", [[170.],[-170.]], degrees=True).as_quat()
        poses[1,0,3:] *= -1
        middle = interpolate_poses(*poses, .5)[0]
        self.assertAlmostEqual(middle[0],1.)
        self.assertAlmostEqual(np.linalg.norm(middle[3:]),1.)
        np.testing.assert_allclose(Rotation.from_quat(middle[3:]).apply([1.,0.,0.]), [-1.,0.,0.], atol=1e-10)

    def test_wall_time_after_missed_draw_and_buffer_underrun(self):
        def pose(tick):
            return np.array([[tick,0.,0.,0.,0.,0.,1.]])
        player = PosePlayback()
        player.poses.append(pose(0))
        self.assertEqual(player.sample(5.)[1],0.)
        player.poses.extend(pose(t) for t in range(1,61))
        start = 8.
        player.sample(start)
        for frame in (.5, 1.5, 38.25):
            sample, elapsed = player.sample(start+frame*DT)
            self.assertAlmostEqual(sample[0,0],frame)
            self.assertAlmostEqual(elapsed,frame*DT)
        self.assertEqual(player.sample(start+1.5)[1],1.)
        self.assertIsNone(player.origin)
        player.poses.extend(pose(t) for t in range(61,121))
        self.assertEqual(player.sample(12.)[1],1.)
        self.assertAlmostEqual(player.sample(12.25)[0][0,0],75.)
        player.finished = True
        self.assertEqual(player.sample(15.)[1],2.)

    def test_half_second_lookahead_for_start_and_refill(self):
        stream = ReplayStream.__new__(ReplayStream)
        player = stream.playback = PosePlayback()
        stream.prefix = []
        stream.messages = Queue()
        stream.worker = SimpleNamespace(exitcode=None)
        pose = np.array([[0.,0.,0.,0.,0.,0.,1.]])

        # A slow producer takes three wall seconds to generate the first half second.
        stream.messages.put([pose])
        stream.frame(0.)
        for tick in range(2,31,2):
            stream.messages.put([pose,pose])
            stream.frame(tick/10)
            if tick < 30:
                self.assertIsNone(player.origin)
        self.assertEqual(player.origin, 3.)
        self.assertEqual(stream.frame(4.)[1], .5)
        self.assertIsNone(player.origin)

        stream.messages.put([pose]*29)
        stream.frame(5.)
        self.assertIsNone(player.origin)
        stream.messages.put([pose])
        self.assertEqual(stream.frame(6.)[1], .5)
        self.assertIsNotNone(player.origin)

        for _ in range(50):
            stream.messages.put([pose,pose])
        stream.frame(6.1)
        stream.frame(6.1)
        self.assertLessEqual(len(player.poses), 32)
        self.assertEqual(len(stream.prefix), 31)
        self.assertFalse(stream.messages.empty())

    def test_rewind_rejoins_unread_frames_and_finished_clip_drains(self):
        stream = ReplayStream.__new__(ReplayStream)
        player = stream.playback = PosePlayback()
        stream.prefix = [np.array([[i,0.,0.,0.,0.,0.,1.]]) for i in range(5)]
        player.tick = 3
        player.poses.extend(stream.prefix[3:])
        player.finished = True
        self.assertTrue(stream.rewind())
        self.assertEqual(player.sample(10.)[1],0.)
        self.assertAlmostEqual(player.sample(10. + 1.5*DT)[0][0,0],1.5)
        self.assertAlmostEqual(player.sample(11.)[1],4*DT)
        player.tick = 6
        self.assertFalse(stream.rewind())
