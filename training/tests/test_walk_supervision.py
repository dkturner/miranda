import unittest
from types import SimpleNamespace

import torch
from torch import nn

from miranda_motor.walk_supervision import _fit_readout, _groups, _healthy, _select


class GaitSupervisionTests(unittest.TestCase):
    def test_best_window_preserves_paired_survival_travel_and_landings(self):
        ref = torch.tensor([2.] * 5)
        physical = torch.tensor([True,True,True,True,False])
        distance = torch.tensor([.15] * 5)
        strikes = torch.tensor([1.,1.,1.,1.,0.])
        base = ref, physical, distance, strikes, None
        challenger = (torch.tensor([1.,1.,1.,1.99,1.2]), torch.tensor([True,False,True,True,True]),
                      torch.tensor([.14,.16,.03,.13,0.]), torch.tensor([1.,1.,0.,2.,0.]), None)
        alt = (torch.tensor([1.2,1.,1.,1.99,1.4]),torch.ones(5,dtype=torch.bool),distance,
               torch.tensor([1.,2.,0.,1.,0.]),None)
        torch.testing.assert_close(_select(base,[challenger,alt]),torch.tensor([0,1,-1,-1,0]))

    def test_tilt_or_isolated_force_spike_cannot_supply_a_label(self):
        torso = torch.tensor([.96,.91,.55,.98,.95])
        pelvis = torch.tensor([.92,.46,.88,.95,.97])
        loaded = torch.tensor([8,11,10,1,12])
        complete = torch.tensor([True,True,True,True,False])
        self.assertEqual(_healthy(complete, torch.minimum(torso,pelvis), loaded, 12).tolist(),
                         [True,False,False,False,False])

    def test_multiple_gait_phases_and_takeovers_are_reproducible(self):
        env = SimpleNamespace(n=32)
        start,prefix = _groups(env,172)
        self.assertTrue((start[0::2] == 0).all())
        self.assertGreater(int(start.max()),150)
        self.assertGreater(len(set(prefix[0::2])),4)
        self.assertTrue((start==_groups(env,172)[0]).all())

    def test_fit_is_portable_and_does_not_move_the_standing_prediction(self):
        class Prior(nn.Module):
            def __init__(self):
                super().__init__()
                self.tuning = torch.zeros(16)
                self.tuning[0] = .7
                self.groups = torch.tensor([0,1])
                self.anchor_weight = torch.zeros(2,3)
                self.anchor_bias = torch.zeros(2)
            def features(self,x):
                return None, x[:,0] > 0, x[:,0]*0
            def correction(self,x,h):
                return -1.7 * (h @ self.anchor_weight.T + self.anchor_bias) * (x[:,:1]>0)
        class Actor(nn.Module):
            def __init__(self):
                super().__init__()
                self.prior = Prior()
                self.feedback = nn.Sequential(nn.Linear(3,2))
            def features(self,x):
                return x
            def forward(self,x):
                return self.feedback(x)+self.prior.correction(x,x)
        torch.manual_seed(29)
        actor = Actor()
        def examples(n):
            x=torch.randn(n,3)
            y=actor(x).detach()
            y[:,0]+=.06 * (x[:,0] > 0) * x[:,1]
            return x,y
        train,val=examples(57),examples(23)
        old=actor(val[0]).detach()
        (ch,w,b), report=_fit_readout(actor,train,val,70,lambda:False)
        actor.prior.anchor_weight[ch] -= w
        actor.prior.anchor_bias[ch] -= b
        new=actor(val[0]).detach()
        self.assertLess(report['heldout_action_rmse_after'], report['heldout_action_rmse_before'])
        torch.testing.assert_close(new[val[0][:,0]<=0],old[val[0][:,0]<=0],atol=0,rtol=0)
        torch.testing.assert_close(new[:,1],old[:,1],atol=0,rtol=0)
        self.assertAlmostEqual(float((new[:,0]-val[1][:,0]).square().mean().sqrt()),
                               report['heldout_action_rmse_after'],places=6)
        # Guard states outside the gait correction are provided lane-wise.
        # A shifted held-out feature distribution exercises the drift cap.
        actor.prior.anchor_weight.zero_()
        actor.prior.anchor_bias.zero_()
        held_anchor = torch.tensor([[1.,30.,0.]]).expand(10,-1)
        (ch,w,b), bounded = _fit_readout(actor, train, val, 70, lambda:False,
                                        anchors=(train[0],held_anchor))
        self.assertLess(bounded["trust_scale"],1.)
        for f in (.10, .55):
            pred = actor(val[0]).detach().clone()
            x = val[0]
            pred[:,ch] += 1.7*(x[:,:1]>0) * f*(x @ w.T+b)
            expected = float((pred[:,ch]-val[1][:,ch]).square().mean().sqrt())
            self.assertAlmostEqual(expected,bounded["heldout_action_rmse_by_fraction"][str(f)],places=6)
        actor.prior.anchor_weight[ch] -= w
        actor.prior.anchor_bias[ch] -= b
        drift = (actor(held_anchor)-actor.feedback(held_anchor))[:,ch].abs().max()
        self.assertLessEqual(float(drift.detach()),.025001)
        self.assertAlmostEqual(float((actor(val[0])[:,0]-val[1][:,0]).detach().square().mean().sqrt()),
                               bounded["heldout_action_rmse_after"],places=6)
