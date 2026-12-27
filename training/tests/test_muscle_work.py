import unittest
from types import SimpleNamespace

import torch

from miranda_motor.muscle import DT, Pairs
from miranda_motor.ppo import reward


class MuscleEnergyTests(unittest.TestCase):
    def setUp(self):
        rig = SimpleNamespace(joints=[("hinge", 0, 1)], caps=[100.], limits=[(-2., 2.)], neutral=[0.])
        self.pairs = Pairs(rig, 1, "cpu")

    def test_opposing_pulls_cost_work_in_both_directions_and_holding_cost_at_rest(self):
        q = torch.zeros(1, 1)
        active = torch.full((1, 1, 2), .5)
        cmd, holding_watts, pull = self.pairs.contraction(q, active, q, q)
        torch.testing.assert_close(cmd, q)
        torch.testing.assert_close(holding_watts, torch.tensor([[40.]]))
        for direction in (-1, 1):
            work = self.pairs.active_work(pull, torch.full_like(q, direction*.1))
            torch.testing.assert_close(work, torch.tensor([[10.]]))
        torch.testing.assert_close(self.pairs.active_work(pull, q), q)

    def test_passive_restoring_torque_is_free_with_released_muscles(self):
        q = torch.tensor([[1.8]])
        cmd, hold, pull = self.pairs.contraction(q, torch.zeros(1, 1, 2), q, torch.zeros_like(q))
        self.assertLess(cmd.item(), 0.)
        torch.testing.assert_close(hold, torch.zeros_like(q))
        torch.testing.assert_close(self.pairs.active_work(pull, torch.full_like(q, .1)), torch.zeros_like(q))

    def test_terminal_fall_keeps_valid_spent_joules(self):
        env = SimpleNamespace(last_energy=torch.tensor([80., 80., float("nan")]),
                              bad=torch.tensor([False, False, True]))
        r = reward(env, torch.ones(3), torch.tensor([False, True, True]), torch.zeros(3), .5)
        torch.testing.assert_close(r, torch.tensor([DT-.04, -1.04, -1.]))

    def test_shared_energy_price_only_applies_to_settled_lanes(self):
        env = SimpleNamespace(last_energy=torch.full((3,), 80.),
                              last_settled_energy=torch.tensor([0., 80., 0.]),
                              bad=torch.zeros(3, dtype=torch.bool))
        trial = env, torch.ones(3), torch.tensor([False, False, True]), torch.zeros(3), .5
        torch.testing.assert_close(reward(*trial), torch.tensor([DT, DT-.04, -1.]))
        torch.testing.assert_close(reward(*trial, walk_objective=True), torch.tensor([DT-.04, DT-.04, -1.04]))
