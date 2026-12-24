"""Closed-loop Myodyssey inference. Hotfish owns all Miranda body dynamics."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

WEIGHTS = "myodyssey_policy.pt"
REPO = "BioDynamicsLab-NJIT/myodyssey-fullbody"
REVISION = "2136834339dc9410bb33d1f81a24e4e0afddfe4b"


def weights_path(path):
    if path is not None:
        return Path(path)
    local = Path(__file__).resolve().parents[1] / "runs" / "myodyssey" / WEIGHTS
    if local.is_file():
        return local
    from huggingface_hub import hf_hub_download
    return Path(hf_hub_download(REPO, WEIGHTS, revision=REVISION))


class ModelView:
    """Present joint types as Python ints for MuJoCo enum membership on NumPy 2."""
    def __init__(self, model):
        self.model = model
        self.jnt_type = model.jnt_type.tolist()

    def __getattr__(self, key):
        return getattr(self.model, key)


class Controller:
    def __init__(self, env, path, skill, level):
        from myodyssey.body import Kinematics, MuscleGeometry, Muscles
        from myodyssey.body.model import TRACKED_BODIES, body_spec
        from myodyssey.config import from_dict
        from myodyssey.env.terrain import Heightmap, PARK_HALF, PARK_Z
        from myodyssey.learning.networks import Policy
        from myodyssey.learning.task import OBSERVED_BODIES, TaskConfig

        from .reference import ReferenceTask
        from .retarget import Retarget

        if env.n != 1:
            raise ValueError("Myodyssey preview runs one Miranda at a time")
        ck = torch.load(path, map_location="cpu", weights_only=True)
        if ck.get("format") != "myodyssey-policy-1" or not ck["config"]["model"]["heightmap"]:
            raise ValueError("Expected the terrain-capable myodyssey_policy.pt release")
        settings = ck["config"]["model"]
        model = body_spec().compile()
        kin = Kinematics(ModelView(model), "cpu", keep_bodies=set(TRACKED_BODIES + OBSERVED_BODIES))
        self.mapping = mapping = Retarget(kin, model, env.rig)
        self.muscles = Muscles(model, "cpu")
        geometry = ck["geometry"]
        self.geometry = MuscleGeometry(kin, self.muscles.n, geometry["pairs"])
        self.geometry.load_state_dict(geometry["state_dict"])
        boxes = []
        for center, size in env.rig.terrain:
            # Root XY is relative to Miranda's bind pelvis, height relative to the floor.
            p = torch.tensor(np.asarray(center) - self.origin_xyz(env), dtype=torch.float32)
            pos = mapping.vector(p) * mapping.scale
            half = np.asarray(size) * mapping.scale / 2
            boxes.append([*pos.tolist(), half[1], half[0], half[2], 0, 0])
        if not boxes:
            boxes = [[0, 0, PARK_Z, PARK_HALF, PARK_HALF, PARK_HALF, 0, 0]]
        terrain = Heightmap(torch.tensor([boxes], dtype=torch.float32), settings["heightmap_scale"])
        self.task = ReferenceTask(kin, self.muscles, self.geometry,
                                  SimpleNamespace(body_names=TRACKED_BODIES), 0.01,
                                  from_dict(TaskConfig, ck["config"]["task"]), terrain)
        self.task.prepare(env, mapping, skill, level)
        self.net = Policy(self.task.obs_dim, self.muscles.n, tuple(settings["policy_hidden"]),
                          settings["initial_excitation"], extra_inputs=terrain.dim).eval()
        self.net.load_state_dict(ck["policy"])
        self.initial = settings["initial_excitation"]
        self.torque_scale = sum(env.rig.masses[:env.rig.human]) / model.body_mass.sum() / mapping.scale
        self.low = kin.q_low[kin.independent_cols]
        self.high = kin.q_high[kin.independent_cols]
        self.muscles.physics_dt = env.dt / 8
        self.env = env
        self.origin = torch.tensor(self.origin_xyz(env), dtype=torch.float32)
        self.clip = torch.zeros(env.n, dtype=torch.long)
        self.offset = torch.zeros(env.n, 3)

    @staticmethod
    def origin_xyz(env):
        xyz = env.rig.centers[0].copy()
        xyz[2] -= env.rig.height
        return xyz

    @torch.inference_mode()
    def action(self):
        from myodyssey.body.rotations import quat_mul, rotate_inverse

        env, m = self.env, self.mapping
        ticks = env.task.age.cpu()
        if ticks.item() == 0:
            self.prev = torch.full((1, self.muscles.n), self.initial)
            self.active = self.prev.clone()
        pos = env.poses[:, 0].cpu()
        quat = pos[:, [6, 3, 4, 5]]
        joint = env.joint.cpu()
        state = dict(root_pos=m.vector(pos[:, :3] - self.origin) * m.scale,
                     root_quat=quat_mul(m.base.expand_as(quat), quat),
                     root_lin_vel=m.vector(env.vel[:, 0].cpu()) * m.scale,
                     root_ang_vel=rotate_inverse(quat, env.ang.cpu()),
                     q=m.angles(joint[..., 0]).clamp(self.low, self.high),
                     qd=joint[..., 1] @ m.matrix.T, act=self.active)
        fk = self.task.forward_kinematics(state)
        obs = self.task.observation(state, fk, self.clip, ticks * env.dt, self.offset, self.prev)
        excitation = (self.net(obs) + 1) * 0.5
        self.prev = excitation
        self.active = self.muscles.activation_substeps(self.active, excitation, 8)[-1]

        # Virtual work: q_source = J q_miranda + bind, so tau_miranda = J.T tau_source.
        # Preserve opposing pulls where possible within each pair's torque capacity.
        B = self.geometry.torque_matrix(self.muscles, state["q"], state["qd"])
        torque = (B @ m.matrix) * excitation[:, :, None] * self.torque_scale
        pair = env.pairs
        pos_pull = torque.clamp_min(0).sum(1) / pair.capacity.cpu()
        neg_pull = (-torque).clamp_min(0).sum(1) / pair.capacity.cpu()
        peak = torch.maximum(pos_pull, neg_pull).clamp_min(1)
        positive, negative = pos_pull / peak, neg_pull / peak
        common = (positive + negative) * 0.5
        room = 2 * torch.minimum(common, 1 - common)
        drive = torch.atanh(((positive - negative) / room.clamp_min(1e-6)).clamp(-0.999, 0.999))
        raw = torch.cat((joint[..., 0] / pair.span.cpu(), drive, 2 * common - 1), dim=1)
        return raw.to(env.place)
