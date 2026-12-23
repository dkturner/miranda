"""Algebraic and simulator regression tests for standing impedance control."""
import unittest

import torch
from hotfish import direct

from .body import Body, Standing, DT, perturb_excitation
from .control import ACTION_NAMES, LEGACY_ACTION_COUNT, decision_target, voluntary_command, improves_recovery
from .ppo import Policy
from .rig import load_landmarks
from .settings import PPOSettings


class ImpedanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.device = direct.Device(graphics=True)
        cls.body = Body(load_landmarks(cls.device),braced=True)
        cls.env = Standing(cls.device,cls.body,len(ACTION_NAMES))
        cls.config = PPOSettings(members=1,stance=True)

    def setUp(self):
        self.env.reset()

    def test_single_channels_slew_placement_and_decay(self):
        e,s = self.env,self.env.stance
        target = decision_target(e,torch.eye(len(ACTION_NAMES))*100)
        initial = e.observe().clone()
        before = s.preload.reshape(-1,2)
        for _ in range(120):
            previous = s.filtered.clone()
            u = voluntary_command(e,target)
            self.assertTrue(((s.filtered-previous).abs() <= s.limit+1e-7).all())
        torch.testing.assert_close(s.filtered,target,atol=2e-6,rtol=0)
        changes = u.reshape(e.batch,-1,2)-before
        for channel in range(len(ACTION_NAMES)):
            if channel<10:
                self.assertEqual(s.q_ref[channel].count_nonzero(),1)
                self.assertAlmostEqual(float(s.q_ref[channel,s.I[channel]]),.02,places=5)
                torch.testing.assert_close(changes[channel],torch.zeros_like(before))
            elif channel >= LEGACY_ACTION_COUNT:
                joint = s.shoulders[channel-LEGACY_ACTION_COUNT]
                self.assertEqual(s.q_ref[channel].count_nonzero(),1)
                self.assertAlmostEqual(float(s.q_ref[channel,joint]), .8, places=5)
                torch.testing.assert_close(changes[channel],torch.zeros_like(before))
            else:
                joint = s.D[channel-10] if channel<22 else s.I[channel-22]
                delta = changes[channel,joint]
                expected = [.02,-.02] if channel<22 else [.15,.15]
                torch.testing.assert_close(delta,torch.tensor(expected),atol=1e-6,rtol=0)
                self.assertEqual(changes[channel].count_nonzero(),2)
        saved = s.filtered.clone()
        policy = Policy(e,self.config)
        self.assertEqual(policy.layout["version"],8)
        self.assertEqual(policy.actor(e.observe()).shape,(e.batch,len(ACTION_NAMES)))
        self.assertEqual(e.observe().shape,(e.batch,284))
        self.assertEqual(len(policy.layout["muscles"]),46)
        self.assertEqual(policy.actor(initial).abs().max(),0.)
        self.assertEqual(policy.log_std.max(),-2.5)
        policy.value(e.observe())
        torch.testing.assert_close(saved,s.filtered,rtol=0,atol=0)
        voluntary_command(e,torch.zeros_like(target))
        self.assertTrue((s.filtered.diag()<saved.diag()).all())
        self.assertTrue((s.filtered.diag()>0).all())

    def test_opposite_shoulder_commands_move_each_hinge(self):
        env = self.env
        # Two identically initialized lanes per shoulder axis, plus a neutral reference lane.
        targets = torch.zeros(env.batch, len(ACTION_NAMES))
        for i in range(len(env.stance.shoulders)):
            targets[2*i, LEGACY_ACTION_COUNT+i] = -3.
            targets[2*i+1, LEGACY_ACTION_COUNT+i] = 3.
        target = decision_target(env, targets)
        for _ in range(30):
            _, fell = env.step(voluntary_command(env, target))
            self.assertFalse(fell.any())
        for i, joint in enumerate(env.stance.shoulders):
            negative, neutral, positive = env.joint[[2*i, -1, 2*i+1], joint, 0]
            self.assertLess(negative, neutral-.08)
            self.assertGreater(positive, neutral+.08)

    def test_bounds_and_subset_reset(self):
        e,s = self.env,self.env.stance
        g = torch.Generator().manual_seed(1527)
        for _ in range(100):
            target = decision_target(e,torch.randn(e.batch,len(ACTION_NAMES),generator=g)*20)
            u = voluntary_command(e,target).unflatten(1,(-1,2))
            for sign in (-.5,.5):
                final = u + sign * s.reserve[:,None]*torch.tensor([1.,-1.])
                self.assertGreaterEqual(float(final.min()),-1e-6)
                self.assertLessEqual(float(final.max()),1.000001)
        saved = [a[3].clone() for a in (s.filtered,s.q_ref,s.hold,s.velocity,e.tension,e.activation)]
        e.reset((.025,-.03),instances=[1])
        for a,old in zip((s.filtered,s.q_ref,s.hold,s.velocity,e.tension,e.activation),saved):
            torch.testing.assert_close(a[3],old,rtol=0,atol=0)
        torch.testing.assert_close(e.activation[1],s.preload,rtol=0,atol=0)
        self.assertEqual(s.filtered[1].abs().max(),0)
        self.assertGreater(e.spin[1].abs().max(),.05)
        _,_,_,active,passive,_ = e.forces(e.activation,0.)
        torch.testing.assert_close(e.tension[1],(active+passive)[1])

    def test_knee_stiffness_recruitment_and_reference(self):
        e,s=self.env,self.env.stance
        k = e.body.muscle_names.index("lowerleg01.L:positive")//2
        e.joint.zero_()
        for common in (0.,.25,.5,.75):
            e.activation.fill_(common)
            e.joint[0,k,0],e.joint[1,k,0]=-.001,.001
            tau=e.forces(e.activation,0.)[-1]
            self.assertAlmostEqual(float((tau[0,k]-tau[1,k])/.002),1540*common,delta=.1)
            self.assertAlmostEqual(float(tau[2,k]),0.,places=5)
        e.joint.zero_()
        e.activation.fill_(.5)
        s.q_ref[:,k]=.01
        s.hold=-(s.q_ref-e.neutral)@e.geometry.S
        self.assertAlmostEqual(float(e.forces(e.activation,0.)[-1][0,k]),7.674,places=2)
        e.joint[:,k,0]=.01
        self.assertAlmostEqual(float(e.forces(e.activation,0.)[-1][0,k]),0.,places=5)
        e.joint.zero_()
        s.hold[:]=s.x_nom
        costs=[]
        for c in (.25,.75):
            e.activation[:,2*k]=c+.02
            e.activation[:,2*k+1]=c-.02
            _,_,_,active,passive,torque=e.forces(e.activation,0.)
            self.assertAlmostEqual(float(torque[0,k]),5.6,places=4)
            pull=active+passive
            costs.append(e.holding_cost.power(pull[:,::2],pull[:,1::2],e.holding_cost.gravity_load(e.poses)))
        self.assertTrue((costs[1]>costs[0]).all())

    def test_loaded_policy_and_subset_continuation(self):
        e = Standing(self.device,self.body,2)
        control = Standing(self.device,self.body,2)
        tilt = [(.01,.02),(-.01,-.02)]
        e.reset(tilt)
        control.reset(tilt)
        for tick in range(6):
            if tick==3:
                e.reset((.02,-.02),instances=[0])
            for world in (e,control):
                target=decision_target(world,torch.ones(2,len(ACTION_NAMES)))
                world.step(voluntary_command(world,target))
            for a,b in ((e.joint,control.joint),(e.stance.filtered,control.stance.filtered),(e.tension,control.tension)):
                torch.testing.assert_close(a[1],b[1],atol=1e-5,rtol=0)
        p=Policy(e,self.config)
        raw=p.actor(e.observe())+.05
        logp=p.log_probability(p.actor(e.observe()),raw)
        torch.testing.assert_close((p.log_probability(p.actor(e.observe()),raw)-logp).exp(),torch.ones(2))

    def test_promotion_requires_quiet_and_recovery(self):
        baseline=dict(quiet_survivors=4,quiet_seconds=8.,push_survivors=3,recovered=2,median_s=1.)
        def improves(**changes):
            return improves_recovery({"recovery":dict(baseline,**changes)},{"recovery":baseline})
        self.assertFalse(improves())
        self.assertFalse(improves(quiet_seconds=7.,recovered=3))
        self.assertTrue(improves(recovered=3))
        self.assertTrue(improves(median_s=.8))
