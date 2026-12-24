import unittest

import torch

from types import SimpleNamespace
from miranda_motor.walk_practice import (
    FallEffort, LandingLoads, fore_support_gap, practice_batch, ready_to_take_over, transfer_utility,
)


class PracticeTests(unittest.TestCase):
    def test_fall_projects_measured_effort_over_only_the_remaining_time(self):
        from miranda_motor.walk_metrics import effort_cost_rate
        env = SimpleNamespace(n=3, origin=torch.zeros(3,3), task=SimpleNamespace(age=torch.zeros(3,dtype=torch.long)))
        meter = FallEffort(env)
        # A learner takes over the second lane late. The third is rehearsal.
        active = torch.tensor([True, False, False])
        none = torch.zeros(3,dtype=torch.bool)
        dt = .25
        rate = effort_cost_rate(torch.tensor([1000.,9000.,9000.]), torch.zeros(3), .2)
        tail = meter.update(rate, active, none, torch.tensor([3,1,3])*dt)
        torch.testing.assert_close(tail, torch.zeros(3))
        active = torch.tensor([True,True,False])
        rate = effort_cost_rate(torch.tensor([2000.,1000.,9000.]), torch.tensor([1.,0.,0.]), .2)
        tail = meter.update(rate, active, active, torch.tensor([2,0,2])*dt)
        # After a 0.2 points/s tick and a 0.85 points/s fall tick, two of
        # four ticks are unplayed. The two measured ticks were charged once.
        expected = (.2 + .85) / 2
        torch.testing.assert_close(tail, torch.tensor([expected*2*dt,0.,0.]))
        self.assertAlmostEqual(float(tail[0])+(.2+.85)*dt, expected*4*dt)
        self.assertEqual(meter.samples.tolist(), [2,1,0])

    def test_invalid_tick_and_lane_reset_do_not_corrupt_fall_estimate(self):
        env = SimpleNamespace(n=2, origin=torch.zeros(2,3), task=SimpleNamespace(age=torch.zeros(2,dtype=torch.long)))
        meter = FallEffort(env)
        active = torch.ones(2,dtype=torch.bool)
        secs = torch.ones(2)
        meter.update(torch.tensor([.5,2.]), active, ~active, secs)
        meter.reset([1])
        tail = meter.update(torch.tensor([float("nan"),float("inf")]), active, active, secs)
        torch.testing.assert_close(tail, torch.tensor([.5,0.]))
        self.assertEqual(meter.samples.tolist(), [1,0])

    def test_prefix_actions_and_returns_do_not_reach_optimizer(self):
        # Lane zero takes over at tick 1, terminates at 2 and resets into a
        # costly teacher prefix. Lane one stays on policy through the cutoff.
        mask = torch.tensor([[0, 1], [1, 1], [1, 1], [0, 1]]).bool()
        done = torch.tensor([[0, 0], [0, 0], [1, 0], [0, 0]]).bool()
        reward = torch.tensor([[100., 1.], [2., 1.], [4., 1.], [100., 1.]])
        value = torch.zeros_like(reward)
        ids = torch.arange(8.).reshape(4, 2, 1)
        rows = [(ids[t], ids[t], value[t], value[t], reward[t], done[t], mask[t], ids[t], ids[t])
                for t in range(4)]
        batch = practice_batch(rows, torch.tensor([90., 5.]))
        self.assertEqual(batch[0].flatten().tolist(), [1., 2., 3., 4., 5., 7.])
        self.assertAlmostEqual(float(batch[4][1]), 2. + .997*.975*4, places=5)
        self.assertAlmostEqual(float(batch[4][3]), 4., places=5)
        self.assertAlmostEqual(float(batch[4][-1]), 1. + .997*5., places=5)

    def test_transfer_occurs_only_on_correct_loaded_swing(self):
        target = torch.tensor([1, 2, 2, 1, 0])
        count = torch.tensor([0, 1, 1, 0, 0])
        left = torch.tensor([[.05, 0.]]).repeat(5, 1)
        high = torch.tensor([[.02, 0.]]).repeat(5, 1)
        loaded = torch.ones_like(high)
        loaded[3] = 0
        side = torch.tensor([0, -1, 1, 0, 0])
        self.assertEqual(ready_to_take_over(target, count, left, high, loaded, side, 1/60).tolist(),
                         [True, True, False, False, False])

    def test_catching_and_braking_are_measured_from_loaded_sole(self):
        soles = torch.zeros(1, 2, 1, 7)
        soles[..., 6] = 1
        soles[:, 1, :, 1] = -.6
        half = torch.tensor([.1, .1, .1]).expand(2, 1, 3)
        loads = torch.tensor([[[500.], [0.]]])
        gap = fore_support_gap(soles, half, loads, torch.tensor([-.4]))
        torch.testing.assert_close(gap, torch.tensor([.3]))
        loads[:, 1] = 250
        torch.testing.assert_close(fore_support_gap(soles, half, loads, torch.tensor([-.4])), torch.zeros(1))
        loads.zero_()
        self.assertTrue(torch.isfinite(fore_support_gap(soles, half, loads, torch.tensor([-.4]))).all())

        speed = torch.tensor([.3, 1.3, .3])
        rate, bonus = transfer_utility(speed, torch.full_like(speed, .3), torch.tensor([0., .3, 0.]),
                                       torch.ones(3, dtype=torch.bool), torch.tensor([3, 4, 2]))
        self.assertGreater(float(rate[0]), float(rate[1]))
        self.assertGreater(float(bonus[0]), float(bonus[1]))
        self.assertLess(float(bonus[2]), float(bonus[0]))

    def test_landing_credit_requires_sustained_new_foot_loading(self):
        env = SimpleNamespace(dt=1/60, mass=torch.tensor([60.]),
                              task=SimpleNamespace(skill=torch.tensor([2])))
        landings = LandingLoads(env)
        landings.reset([0])
        for tick in range(7):
            start = torch.tensor([tick == 0])
            # Initial impact unweights immediately; the other leg supports her.
            load = torch.tensor([[250., 300.]]) if tick == 0 or tick >= 3 else torch.tensor([[0., 500.]])
            paid = landings.update(start, torch.tensor([1]), load)
            self.assertEqual(bool(paid[0]), tick == 5)
        landings.reset([0])
        self.assertFalse(bool(landings.side[0]))

