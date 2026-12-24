import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from miranda_motor import ppo
from miranda_motor.policy import Agent, Motor, network
from miranda_motor.rig import HOME, Rig
from miranda_motor.runner import load


class HeadNeckTests(unittest.TestCase):
    def test_split_preserves_neutral_balance(self):
        old = json.loads((HOME / "miranda.json").read_text())["rig_geometry"]
        rig = Rig(with_hands=False)
        chest, neck, head = (rig.names.index(n) for n in ("torso", "neck01", "head"))
        for name, parent, child in (("neck01", chest, neck), ("head", neck, head)):
            j = rig.index(name)
            self.assertEqual(rig.joints[j], (name, parent, child))
            np.testing.assert_allclose(rig.anchors[j], rig.bind[name])
        up = Rotation.from_quat(rig.quats[chest]).apply([0, 0, 1])
        self.assertAlmostEqual((rig.bind["neck01"] - rig.centers[chest]) @ up, rig.sizes[chest][2]/2)
        old_xyz = old["centers"] + Rotation.from_quat(old["orientations"]).apply(old["local_com"])
        xyz = rig.centers + Rotation.from_quat(rig.quats).apply(rig.com)
        self.assertAlmostEqual(sum(rig.masses), sum(old["mass_kg"]))
        np.testing.assert_allclose(np.asarray(rig.masses) @ xyz, np.asarray(old["mass_kg"]) @ old_xyz)
        self.assertTrue((np.asarray(rig.inertias) > 0).all())

    def test_v1_resume_preserves_outputs_and_adam(self):
        rig = Rig()
        keep = torch.tensor([name not in ("neck01", "head") for name, _, _ in rig.joints])
        for adapter in (False, True):
            with self.subTest(adapter=adapter), tempfile.TemporaryDirectory() as tmp:
                old = Agent()
                old.actor = Motor(314, 87)
                old.critic = network(314, 1)
                if adapter:
                    old.actor.transfer()
                with torch.no_grad():
                    for p in old.parameters():
                        p.uniform_(-0.1, 0.1)
                opt = ppo.optimizer(old, 1e-5)
                for group in opt.param_groups:
                    for p in group["params"]:
                        p.grad = torch.randn_like(p)
                opt.step()
                path = Path(tmp) / "latest.pt"
                torch.save(dict(schema="miranda-motor-1", actor=old.actor.state_dict(),
                                critic=old.critic.state_dict(), optimizer=opt.state_dict(),
                                course=dict(mode="adapter" if adapter else "base")), path)
                new = Agent()
                data = load(path, new)
                new.critic.load_state_dict(data["critic"])
                obs = torch.randn(6, 330)
                obs[:, -8] = torch.arange(6) % 2
                prefix, q, dq, ref, pairs, previous, tail = obs.split([33,31,31,31,62,93,49], 1)
                old_obs = torch.cat((prefix, q[:, keep], dq[:, keep], ref[:, keep],
                                     pairs[:, keep.repeat_interleave(2)], previous[:, keep.repeat(3)],
                                     tail), dim=1)
                migrated = new.actor(obs)
                torch.testing.assert_close(migrated[:, keep.repeat(3)], old.actor(old_obs))
                self.assertEqual(migrated[:, ~keep.repeat(3)].count_nonzero(), 0)
                torch.testing.assert_close(new.value(obs), old.value(old_obs))
                if adapter:
                    new.actor.transfer()
                restored = ppo.optimizer(new, 1e-5)
                restored.load_state_dict(data["optimizer"])
                for key in ("exp_avg", "exp_avg_sq"):
                    moments = restored.state[new.actor.adapter[-1].weight][key]
                    torch.testing.assert_close(moments[keep.repeat(3)], opt.state[old.actor.adapter[-1].weight][key])
                    self.assertEqual(moments[~keep.repeat(3)].count_nonzero(), 0)
                for group in restored.param_groups:
                    for p in group["params"]:
                        p.grad = torch.randn_like(p)
                restored.step()
