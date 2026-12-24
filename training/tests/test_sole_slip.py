import unittest
from itertools import product

import torch

from miranda_motor.world import rotate, sole_slip


class SoleSlip(unittest.TestCase):
    def setUp(self):
        self.corners = torch.tensor(list(product((-1., 1.), repeat=3))) * torch.tensor([.05, .09, .04])
        self.load = torch.tensor([[[170.]]])
        self.dt = 1. / 60

    def pose(self, pitch):
        half = torch.tensor(pitch / 2)
        return torch.tensor([0., 0., .1, half.sin(), 0., 0., half.cos()]).reshape(1, 1, 1, 7)

    def test_roll_on_fixed_edge_has_zero_slip(self):
        a, b = self.pose(.12), self.pose(.20)
        pivot = torch.tensor([0., -.09, -.04]).expand(1, 1, 1, 3)
        b[..., :3] += rotate(a[..., 3:], pivot) - rotate(b[..., 3:], pivot)
        self.assertGreater((b[..., :2] - a[..., :2]).norm() / self.dt, .05)
        slip = sole_slip(a, b, self.corners, self.load, self.load, self.dt)
        self.assertAlmostEqual(float(slip), 0., places=5)

    def test_sliding_contact_and_airborne_approach(self):
        a = self.pose(0.)
        b = a.clone()
        b[..., 0] += .006
        b[..., 1] += .008
        slip = sole_slip(a, b, self.corners, self.load, self.load, self.dt)
        self.assertAlmostEqual(float(slip), .01 / self.dt, places=5)
        no_contact = torch.zeros_like(self.load)
        self.assertEqual(float(sole_slip(a, b, self.corners, no_contact, self.load, self.dt)), 0.)
