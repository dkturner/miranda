import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np
import torch
from hotfish import direct

from .body import Body, DT, Standing, perturb_excitation
from .collection import Collector
from . import learn
from .learn import save
from .ppo import Policy, gae, update
from .rig import load_landmarks
from .settings import PPOSettings


class UnequalWorld:
    """Lane 0 survives; lane 1 falls on tick two of every decision."""
    batch, place = 2, torch.device("cpu")
    body = SimpleNamespace(actions=2, joints=[])
    def __init__(self):
        self.age = torch.zeros(2, dtype=torch.long)
        self.valid = torch.ones(2, dtype=torch.bool)
        self.work_j = torch.full((2,), 100.)
        self.hold_j = torch.zeros(2)
        self.commands = []

    def reset(self, tilt, *, instances=None):
        self.age[slice(None) if instances is None else instances] = 0

    def observe(self):
        return self.age.float().unsqueeze(1).clone()

    def step(self, u):
        self.commands.append(u.clone())
        self.age += 1
        return torch.ones(2), torch.tensor([False, self.age[1]>=2])


class CollectionTests(unittest.TestCase):
    def test_rotating_scenarios_preserve_fixed_noise_stream(self):
        fixed = torch.Generator().manual_seed(713)
        combined = torch.Generator().manual_seed(713)
        extra = torch.Generator().manual_seed(714)
        for _ in range(4):
            reference = perturb_excitation(torch.full((2,46),.5),1.,fixed)
            measured = perturb_excitation(torch.full((8,46),.5),1.,combined,paired=True,extra_noise=(2,extra))
            torch.testing.assert_close(measured[:2],reference,rtol=0,atol=0)
            torch.testing.assert_close(measured[:4],measured[4:],rtol=0,atol=0)

    def test_bootstrap_and_trace_boundaries(self):
        r = torch.ones(2,2)
        v = torch.tensor([[0.,0.], [100.,100.]])
        final = torch.tensor([[float("nan"),5.],[5.,5.]])
        bootstrap = torch.tensor([[False,True],[True,True]])
        adv = gae(r, v, final, bootstrap, torch.zeros_like(bootstrap), gamma=.9)
        torch.testing.assert_close(adv+v, torch.tensor([[1.,5.5],[5.5,5.5]]))

    def test_equal_samples_fall_mask_and_carried_state(self):
        env = UnequalWorld()
        policy = Policy(env, PPOSettings(members=1,block_steps=8))
        collector = Collector(env, None)
        rng, gen = np.random.default_rng(7), torch.Generator().manual_seed(7)
        episode,batch = collector.collect(policy,gen,rng,1.,0.,lambda: True)
        self.assertEqual(episode.muscle_report["samples"], 16)
        self.assertEqual(episode.muscle_report["resets"],8)
        torch.testing.assert_close(episode.work_j, torch.tensor([3200.,1600.]))
        # Four live ticks versus one reward-bearing tick followed by the fall.
        torch.testing.assert_close(episode.reward,torch.tensor([32.,8.]))
        torch.testing.assert_close(batch[3].reshape(8,2)[:,1],torch.full((8,),1.-2.-DT))
        torch.testing.assert_close(batch[0][::2,0],torch.arange(0,32,4).float())
        torch.testing.assert_close(batch[0][1::2,0],torch.zeros(8))
        for i in range(0,32,4):
            for u in env.commands[i+1:i+4]:
                torch.testing.assert_close(u,env.commands[i])
        _,second = collector.collect(policy,gen,rng,0.,0.,lambda: True)
        self.assertEqual(second[0][0].item(),32.)

    def test_collector_timeout_uses_pre_reset_value(self):
        env = UnequalWorld()
        net = Policy(env,PPOSettings(members=1,block_steps=2))
        def value(x):
            return torch.where(x[:,0] == 0, 100., 5.)
        net.value = value
        _, batch = Collector(env,None,horizon=1).collect(net,torch.Generator(),np.random.default_rng(1),
                                                         0.,0.,lambda:True)
        torch.testing.assert_close(batch[3].reshape(2,2)[:,0],torch.full((2,),4.+.99*5.))

    def test_selective_hotfish_reset_preserves_survivor_and_history(self):
        device = direct.Device(graphics=True)
        body = Body(load_landmarks(device))
        two = Standing(device,body,2)
        ref = Standing(device,body,1)
        tilts = [(.012,.015),(-.01,-.008)]
        two.reset(tilts)
        ref.reset(tilts[1])
        action = torch.full_like(two.activation,.28)
        for _ in range(5):
            two.step(action)
            ref.step(action[1:])
        before = two.observe()[1].clone()
        two.reset([(-.02,.01)],instances=[0])
        torch.testing.assert_close(two.observe()[1],before,rtol=0,atol=0)
        self.assertEqual(two.lane_ticks.tolist(),[0,5])
        reset_ref = Standing(device,body,1)
        reset_ref.reset((-.02,.01))
        torch.testing.assert_close(two.observe()[0],reset_ref.observe()[0],atol=1e-6,rtol=0)
        for _ in range(3):
            two.step(action)
            ref.step(action[1:])
            reset_ref.step(action[:1])
        for lane, expected in ((0,reset_ref),(1,ref)):
            torch.testing.assert_close(two.observe()[lane],expected.observe()[0],atol=2e-4,rtol=2e-4)
            torch.testing.assert_close(two.support_load[lane],expected.support_load[0],atol=.03,rtol=.001)

    def test_pause_within_block_preserves_progress(self):
        env = UnequalWorld()
        config = PPOSettings(members=1,block_steps=8)
        net = Policy(env,config)
        collector = Collector(env,None)
        paused, resume = threading.Event(), threading.Event()
        def ready():
            if len(env.commands)==7:
                paused.set()
                return resume.wait(10)
            return True
        with ThreadPoolExecutor(1) as executor:
            future=executor.submit(collector.collect,net,torch.Generator(),np.random.default_rng(9),0.,0.,ready)
            try:
                self.assertTrue(paused.wait(10))
                self.assertEqual(len(env.commands),7)
            finally:
                resume.set()
            self.assertEqual(len(future.result()[1][0]),16)
        self.assertEqual(len(env.commands),32)

    def test_single_learner_crosses_selection_interval_and_changes_action(self):
        class Fixture(UnequalWorld):
            max_reward_per_second = 1.
            def __init__(self, device, body, batch, place, *, compile_control=True):
                self.batch, self.body, self.place = batch,body,place
                self.age = torch.zeros(batch,dtype=torch.long)
                self.valid = torch.ones(batch,dtype=torch.bool)
                self.work_j = self.hold_j = torch.zeros(batch)
            def step(self, action):
                self.age += 1
                return torch.full((self.batch,),DT), self.age >= 3
        config=PPOSettings(members=1,block_steps=2)
        with TemporaryDirectory() as directory, patch.object(learn.direct,"Device"), \
                patch.object(learn,"Body",return_value=UnequalWorld.body), \
                patch.dict(learn.TARGETS,standing=Fixture,crouch=Fixture), \
                patch.object(learn,"evolve",side_effect=AssertionError("Single learner evolved")):
            path=Path(directory)/"cohort.pt"
            learn.train({},path,2,7,40,threading.Event(),backend="cpu",task=("standing","crouch"),config=config)
            learn.train({},path,2,7,1,threading.Event(),backend="cpu",task="standing")
            state=torch.load(path,weights_only=True)
            self.assertEqual((state["generation"],state["champion_id"],state["members"][0]["updates"]),(41,1,41))
            self.assertEqual(len(state["evaluations"]),1)
            self.assertIsNone(state["protected_id"])
            self.assertEqual(state["selection_leans"],learn.selection_leans(41,7))
            self.assertNotEqual(state["selection_leans"],learn.selection_leans(0,7))
            self.assertEqual(state["selection_leans"][:2],learn.EVALUATION_LEANS)

    def test_restart_boundary_and_frozen_normalizer(self):
        config = PPOSettings(members=1,block_steps=8,decision_hz=30)
        torch.manual_seed(42)
        net = Policy(UnequalWorld(),config)
        optimizer = torch.optim.Adam(net.parameters())
        def run(model,opt,gen,rng):
            env = UnequalWorld()
            batch = Collector(env,None).collect(model,gen,rng,.5,.01,lambda:True)[1]
            update(model,opt,batch,gen,lambda:True)
        rng, gen = np.random.default_rng(9), torch.Generator().manual_seed(9)
        run(net, optimizer, gen, rng)
        with TemporaryDirectory() as directory:
            path = Path(directory)/"boundary.pt"
            save(path, dict(model=net.state_dict(), optimizer=optimizer.state_dict(), torch_rng=gen.get_state(),
                            tilts=rng.bit_generator.state))
            state=torch.load(path, weights_only=True)
        restored = Policy(UnequalWorld(),config)
        restored.load_state_dict(state["model"])
        opt = torch.optim.Adam(restored.parameters())
        opt.load_state_dict(state["optimizer"])
        other = torch.Generator().set_state(state["torch_rng"])
        other_rng = np.random.default_rng()
        other_rng.bit_generator.state = state["tilts"]
        run(net,optimizer,gen,rng)
        run(restored,opt,other,other_rng)
        for key,v in net.state_dict().items():
            torch.testing.assert_close(v,restored.state_dict()[key],rtol=0,atol=0)
        snapshot = deepcopy(net.actor.state_dict())
        net.actor.eval()(torch.ones(2,1)*100)
        for key,v in snapshot.items():
            torch.testing.assert_close(v,net.actor.state_dict()[key],rtol=0,atol=0)
