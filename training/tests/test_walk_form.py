import math
import unittest

import numpy as np
import torch
from scipy.spatial.transform import Rotation
from torch import nn

from miranda_motor.marker_clips import Landmarks, animation_pose
from miranda_motor.rig import Rig
from miranda_motor.tasks import WALK
from miranda_motor.walk_imitation import portable_inputs, prepare_inputs
from miranda_motor.walk_metrics import WalkingForm, contact_slip, form_reward, preserves_form
from miranda_motor.walk_starts import StrideStarts
from miranda_motor.walk_practice import foot_placement, forward_capture_gap, lateral_capture_gap


class FormTests(unittest.TestCase):
    def test_straight_walk_requires_controlled_trial_and_averages_live_support(self):
        n = 4
        form = WalkingForm(torch.zeros(n))
        live = torch.ones(n, dtype=torch.bool)
        load = torch.tensor([[500., 0.]]).expand(n, -1)
        state = dict(contact=load > 6., yaw=torch.tensor([0., .7, 0., 0.]),
                     lateral=torch.tensor([0., 0., .2, 0.]), speed=torch.ones(n),
                     slip=torch.tensor([[.15, 5.]]).expand(n, -1))
        form.step(state, load, live)
        state["foot_forward"] = torch.zeros(n, 2)
        for i in range(4):
            side = torch.full((n,), (-1.)**i)
            state["foot_forward"][:, 0] = .1 * side
            form.landing(state, torch.full((n,), i+1.), side, .4*i, live)
        expected = form.results(torch.tensor([True, True, True, False]))
        self.assertEqual(expected["straight_walk"].tolist(), [1., 0., 0., 0.])
        torch.testing.assert_close(expected["stance_slip_m_s"], torch.full((n,), .15))
        self.assertAlmostEqual(expected["heading_rms_deg"][1].item(), math.degrees(.7), places=4)
        rewards = form_reward(state, contact_slip(state, load))
        self.assertGreater(rewards[0], rewards[1])
        self.assertGreater(rewards[0], rewards[2])
        state["yaw"].fill_(float("nan"))
        form.step(state, load, ~live)
        torch.testing.assert_close(expected["heading_rms_deg"], form.results(live)["heading_rms_deg"])

    def test_paced_placements_require_both_mean_speed_and_windowed_pace(self):
        form = WalkingForm(torch.zeros(4))
        form.planted = torch.tensor([3., 3., 3., 1.])
        speed = torch.tensor([.30, -.03, .30, .30])
        requested = torch.full_like(speed, .30)
        windowed = torch.tensor([.20, .33, .51, .18])
        result = form.results(torch.zeros(4, dtype=torch.bool), (speed, requested, windowed))
        self.assertEqual(result["paced_two_advancing"].tolist(), [1, 0, 0, 0])
        self.assertEqual(result["paced_three_advancing"].tolist(), [1, 0, 0, 0])

    def test_reject_large_turn_despite_extra_footfalls(self):
        baseline = dict(heading_rms_deg=38., lateral_rms_m=.14, stance_slip_m_s=.18, straight_walk=0.)
        self.assertFalse(preserves_form({**baseline, "heading_rms_deg":75.}, baseline))
        self.assertTrue(preserves_form({**baseline, "heading_rms_deg":32.}, baseline))
        baseline.update(requested_speed_m_s=.30, post_ramp_speed_m_s=.38, seconds=2.1)
        self.assertFalse(preserves_form({**baseline, "post_ramp_speed_m_s":-.21}, baseline))
        self.assertFalse(preserves_form({**baseline, "seconds":1.44, "two_advancing":1.}, baseline))

    def test_forward_catch_anticipates_overspeed_before_pelvis_passes_the_toe(self):
        poses = torch.zeros(2,2,1,7)
        poses[...,6] = 1.
        half = torch.tensor([.05,.10,.02])
        loads = torch.full((2,2,1),200.)
        current = torch.zeros(2,3)
        previous = current.clone()
        previous[:,1] = torch.tensor([.003,.013])
        gap = forward_capture_gap(poses,half,loads,previous,current,.01,torch.full((2,),.981),
                                  torch.full((2,),.3))
        torch.testing.assert_close(gap, torch.tensor([0., .1**.5 - .1]))

    def test_lateral_capture_includes_velocity_and_only_loaded_soles(self):
        poses = torch.zeros(1,2,1,7)
        poses[...,6] = 1.
        poses[:,1,:,0] = .30
        halves = torch.tensor([.05,.08,.02])
        load = torch.tensor([[[200.],[0.]]])
        current = torch.tensor([[0.,0.,1.]])
        before = torch.tensor([[-.01,0.,1.]])
        height = torch.tensor([.981])
        rest = lateral_capture_gap(poses, halves, load, current, current, .01, height)
        moving = lateral_capture_gap(poses, halves, load, before, current, .01, height)
        torch.testing.assert_close(rest, torch.zeros(1))
        torch.testing.assert_close(moving, torch.tensor([.1**.5-.05]))
        load[:,1] = 250
        torch.testing.assert_close(lateral_capture_gap(poses, halves, load, before, current, .01, height),
                                   torch.zeros(1))

    def test_foot_must_pass_and_respond_to_the_swing_target(self):
        state = dict(foot_forward=torch.tensor([[.1, .0], [.0, .1], [.1, .0]]),
                     up=torch.ones(3), yaw=torch.zeros(3))
        targets = torch.tensor([[.1, 0.]]).expand(3,-1)
        travel = torch.tensor([[.05, 0.]]).expand(3,-1)
        loads = torch.tensor([[0., 400.], [0., 400.], [400., 0.]])
        rate, landing = foot_placement(state, targets, travel, loads, torch.ones(3), torch.ones(3))
        self.assertGreater(landing[0], 0)
        self.assertEqual(float(landing[1]), 0.)
        self.assertGreater(rate[0], rate[1])
        self.assertEqual(float(rate[2]), 0.)

    def test_conditioned_network_folds_into_portable_actor(self):
        torch.manual_seed(4)
        actor = nn.Module()
        actor.feedback = nn.Sequential(nn.Linear(5, 8), nn.SiLU(), nn.Linear(8, 3))
        x = torch.randn(32, 5) * torch.tensor([.002, .2, 1., 2., 4.]) + .1
        before = actor.feedback(x).detach()
        offset, scale = prepare_inputs(actor, x)
        torch.testing.assert_close(actor.feedback((x-offset)/scale), before)
        with torch.no_grad():
            actor.feedback[0].weight.mul_(1.4)
        restored = portable_inputs(actor, offset, scale)
        torch.testing.assert_close(restored.feedback(x), actor.feedback((x-offset)/scale))

    def test_stride_starts_reproduce_authored_poses_and_momenta(self):
        rig = Rig()
        sites = Landmarks(rig)
        starts = StrideStarts(rig)
        ticks = np.array([40, 71, 108, 140])
        pos, quat, vel, spin = starts.states(ticks)
        orientation = Rotation.from_quat(quat.reshape(-1, 4)).as_matrix().reshape(*quat.shape[:2], 3, 3)
        actual = pos[:, sites.bodies] + (orientation[:, sites.bodies] @ np.asarray(sites.local)[..., None])[..., 0]
        expected = sites.forward(rig, *animation_pose(rig, WALK, 0.))[ticks]
        np.testing.assert_allclose(actual, expected, atol=1.e-6)
        self.assertTrue(np.isfinite(spin).all())
        np.testing.assert_allclose(vel[:, 0, 1], -.30, atol=.045)
        self.assertGreater(np.linalg.norm(spin, axis=-1).max(), .5)
