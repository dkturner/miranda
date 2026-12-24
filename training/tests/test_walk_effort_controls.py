import unittest

import torch
from miranda_motor.walk_prior import WalkPrior
from miranda_motor.marker_policy import MarkerMotor, N_OBS


class WalkingEffortControls(unittest.TestCase):
    def test_damping_and_release_are_gait_specific_and_checkpoint_portable(self):
        actor = MarkerMotor()
        groups = torch.zeros(31, dtype=torch.long)
        groups[0], groups[1] = 5, 4
        motion = torch.randn(48,6,3)*.04
        width = 48+31+6+8*2
        prior = WalkPrior(motion, torch.zeros(width,93), torch.zeros(16), groups.repeat(3),
                          torch.arange(12).reshape(6,2),torch.arange(6).reshape(2,3),
                          torch.zeros_like(actor.feedback[-1].weight),torch.zeros(93))
        actor.prior = prior
        x = torch.zeros(3,N_OBS)
        x[:,2] = -1.
        x[:2,-18:] = motion[[4,7]].flatten(1)
        x[:,40:43] = torch.tensor([.2,-.3,.4])
        hidden = torch.zeros(3,1024)
        base = prior.correction(x,hidden)
        params = prior.search_parameters()
        params[-6:] = torch.tensor([.1,.2,.3,.1,.2,.1])
        batch = params.expand(3,-1).clone()
        batch[1,-6:] = 0
        delta = prior.correction(x,hidden,batch) - base
        torch.testing.assert_close(delta[0,31:34], torch.tensor([-.2,.6,-1.2]))
        torch.testing.assert_close(delta[0,62:65],torch.tensor([-.19,-.28,-.1]))
        torch.testing.assert_close(delta[1:], torch.zeros_like(delta[1:]), atol=0, rtol=0)
        prior.set_search_parameters(params)
        copy = MarkerMotor()
        copy.load_state_dict(actor.state_dict())
        torch.testing.assert_close(prior.correction(x,hidden),copy.prior.correction(x,hidden))
        for legacy in (params[:-6],params[:16]):
            torch.testing.assert_close(copy.prior.correction(x, hidden, legacy.expand(3,-1)), base, rtol=0, atol=0)
            prior.set_search_parameters(legacy)
            self.assertIsNone(prior.effort_controls)
            torch.testing.assert_close(prior.correction(x,hidden),base,atol=0,rtol=0)
