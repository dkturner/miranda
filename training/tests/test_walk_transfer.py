from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from miranda_motor.walk_transfer import qualified, distill_walk_transfer, _trial, transfer_segments


class Actor(nn.Module):
    def __init__(self):
        super().__init__()
        self.feedback = nn.Linear(2, 6)

    def forward(self, x):
        return self.feedback(x)


class Lanes:
    n, place, dt, noise = 8, "cpu", .25, .005
    origin = torch.zeros(8, 3)

    def enable_walk_motion(self):
        pass

    def seed(self, seed):
        pass

    def reset(self, ids, skill, level):
        self.tick = 0
        self.task = SimpleNamespace(step_count=torch.zeros(self.n), _history={"last_support":torch.ones(self.n)})
        self.rig = SimpleNamespace(height=1.)
        self.lanes = torch.arange(self.n)
        self.bad = torch.zeros(self.n, dtype=torch.bool)
        self.last_energy = torch.zeros(self.n)
        self.last_upper_body_excess = torch.zeros(self.n)
        self.clip_ids = self.lanes.clone()

    def observe(self):
        return torch.stack((self.lanes.float(), torch.full((self.n,), float(self.tick))), 1)

    def target_forward(self):
        return torch.full((self.n,), .30 * self.tick * self.dt)

    def step(self, raw):
        self.tick += 1
        x = self.target_forward()
        # Lane 1 always makes four contacts but falls at the final tick.
        # Lane 2 never alternates; lane 3 overshoots at twice the requested speed.
        x[3] *= 2
        if self.tick == 16:
            x[1] = float("nan")
        self.state = dict(forward=x, up=torch.ones(self.n), height=torch.ones(self.n))
        self.task.step_count[:] = self.tick//4
        self.task.step_count[2] = 1
        return None, (self.lanes == 1) & (self.tick == 16), None, None


class TransferTests(unittest.TestCase):
    def test_no_pre_fall_examples_leak_through_full_clip_filter(self):
        env = Lanes()
        ctrl = SimpleNamespace(horizon=16, action=lambda t, p: torch.zeros(8, 6))
        # No foot carries the local load in this fixture.
        with patch("miranda_motor.walk_transfer._support_state", return_value=(torch.zeros(8,2),torch.zeros(8,2))):
            metrics, (x, y, stand) = _trial(env, ctrl, np.zeros((8,1,1)), 16, 1, None, True)
        np.testing.assert_array_equal(metrics[:,5], [1,0,0,0,1,1,1,1])
        self.assertTrue(np.isfinite(metrics).all())
        self.assertEqual(len(x), 5*16)
        self.assertEqual(set(x[:,0].tolist()), {0.,4.,5.,6.,7.})
        self.assertEqual(len(x), len(y))
        self.assertEqual(len(x), len(stand))
        torch.testing.assert_close(env.clip_ids,env.lanes)

    def test_teacher_effort_uses_lived_time_and_applies_the_chosen_weight(self):
        class EffortLanes(Lanes):
            def step(self, raw):
                _, failed, done, ok = super().step(raw)
                power = torch.full((self.n,), 1500.)
                power[1] = 1000. if self.tick == 1 else 3000. if self.tick == 2 else float("nan")
                failed[1] = self.tick >= 2
                self.last_energy = power * self.dt
                self.last_upper_body_excess.fill_(.4)
                return None, failed, done, ok

        env = EffortLanes()
        ctrl = SimpleNamespace(horizon=8, action=lambda t,p: torch.zeros(8,6))
        args = (env, ctrl, np.zeros((8,1,1)), 8, 1, None)
        with patch("miranda_motor.walk_transfer._support_state", return_value=(torch.zeros(8,2),torch.zeros(8,2))):
            cheap, _ = _trial(*args, energy=.05)
            costly, _ = _trial(*args, energy=.25)
        self.assertAlmostEqual(float(costly[1,9]), 2000.)
        self.assertAlmostEqual(float(costly[1,10]), .4)
        self.assertAlmostEqual(float(costly[1,11]), .25 * 2. + .45 * .4, places=6)
        np.testing.assert_allclose(cheap[:,0] - costly[:,0], .20 * costly[:,9]/1000., atol=1.e-6)

    def test_only_valid_local_interval_labels_the_student(self):
        dt = .05
        h = torch.zeros(40,7,11)
        h[:,:,0] = 1.
        h[16:,:,1] = 3.
        h[:,:,2] = -1.  # right landing
        h[:,:,3] = h[:,:,4] = torch.arange(40)[:,None]*dt*.3
        h[:,:,5:7] = 1.
        h[:,:,8] = .80
        h[20:,1,0] = 0.  # fall during hold
        h[:,2,8] = 0.    # left foot alone is loaded
        h[:,2,7] = .8
        h[20,3,10] = .25 # COM runs ahead
        h[:,4,3] *= 2.0  # bad pace
        h[22:,5,5] = .79 # loss of upright height
        h[:,6,1] = 0.    # no third strike
        counts, mask, proximity = transfer_segments(h,dt)
        self.assertEqual(counts.tolist(),[1.,0.,0.,0.,0.,0.,0.])
        self.assertEqual(mask[:,0].nonzero().flatten().tolist(),list(range(10,25)))
        self.assertFalse(mask[:,1:].any())
        self.assertLess(proximity[4], proximity[0])
        self.assertEqual(float(proximity[1]), 0.)

    def test_oscillating_or_wrong_speed_rejected(self):
        z = torch.tensor([0., .3, .3])
        out = qualified(torch.ones(3,dtype=torch.bool), torch.full((3,),4), z, z, z,
                        torch.full((3,),.3), torch.tensor([0.,.8,.2]))
        self.assertEqual(out.tolist(), [False,False,True])

    def test_supplied_plan_keeps_its_successful_examples_on_matched_replay(self):
        prior, challenger = np.zeros((1,1)), np.ones((1,1))
        controller = SimpleNamespace(horizon=16, knots=1, scale=[1.], joints=[0])
        select = np.zeros((8,12))
        failed = np.zeros_like(select)
        accepted = np.zeros_like(select)
        accepted[:,8] = 1.
        rows = (torch.ones(2,2), torch.ones(2,6), torch.zeros(2,2))
        with (patch("miranda_motor.walk_transfer._Transfer", return_value=controller),
              patch("miranda_motor.walk_transfer._search", return_value=(challenger[None],[])),
              patch("miranda_motor.walk_transfer._trial", side_effect=[(select,None),(failed,None),
                                                                       (accepted,rows)]+[(failed,None)]*3) as trial):
            candidate, report = distill_walk_transfer(Actor(), Lanes(), generations=1, updates=1,
                                                      initial_plan=prior)
        self.assertIsNotNone(candidate)
        self.assertTrue(report["kept_prior_plan"])
        self.assertEqual(report["demonstration_source"], "transfer")
        self.assertEqual(report["demonstration_frames"], len(rows[0]))
        self.assertEqual(trial.call_args_list[1].args[4],trial.call_args_list[2].args[4])
        np.testing.assert_array_equal(report["teacher_plan"],prior)

    def test_no_qualified_trials_preserve_original(self):
        env, actor = Lanes(), Actor()
        old = {k:v.detach().clone() for k,v in actor.state_dict().items()}
        with (patch("miranda_motor.walk_transfer._Transfer", return_value=SimpleNamespace(horizon=16)),
              patch("miranda_motor.walk_transfer._search", return_value=(np.zeros((2,1,1)),[])),
              patch("miranda_motor.walk_transfer._trial", return_value=(np.zeros((8,12)),None))):
            result, info = distill_walk_transfer(actor, env, generations=1)
        self.assertIsNone(result)
        self.assertEqual(info["successes"], 0)
        for k,v in actor.state_dict().items():
            torch.testing.assert_close(v, old[k])
