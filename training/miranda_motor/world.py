"""Batched Hotfish solver and independent episode resets."""

import math
from itertools import product

import numpy as np
import torch
from hotfish import physics as ph
from hotfish import tensor

from . import hands
from .muscle import DT, INNER, SUBSTEPS, Pairs
from .rig import FLOOR, Rig
from .tasks import GRASP, Tasks
from .transfer import REACH, Reach


def compute_device(device, requested):
    if requested != "cpu" and torch.cuda.is_available():
        idx = device.cuda_sharing.device_index
        if idx is not None:
            return torch.device("cuda", idx)
    if requested == "cuda":
        raise RuntimeError("No shared CUDA device for the selected Vulkan adapter")
    return torch.device("cpu")


def rotate(q, v):
    t = 2 * torch.linalg.cross(q[..., :3].expand_as(v), v)
    return v + q[..., 3:] * t + torch.linalg.cross(q[..., :3].expand_as(v), t)


def vertical(q):
    x, y, z, w = q.unbind(-1)
    return torch.stack((2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)), dim=-1)


def sole_slip(before, after, corners, previous_load, load, dt):
    """Tangential speed of sole material that stayed in contact with the ground.

    Net force is available per slab. Approximate its contact patch by the
    corners within 2 mm of its lowest point in both poses. Comparing the same
    material points distinguishes rolling on a fixed edge from sliding.
    """
    def offsets(poses):
        points = corners.expand(*poses.shape[:-1], 8, 3)
        return rotate(poses[..., None, 3:], points)

    old, new = offsets(before), offsets(after)
    def near_floor(offset):
        z = offset[..., 2]
        return z <= z.amin(-1, keepdim=True) + .002

    patch = near_floor(old) & near_floor(new)
    travel = (after[..., None, :2] - before[..., None, :2]) + new[..., :2] - old[..., :2]
    speed = (travel.norm(dim=-1) * patch).sum(-1) / (dt * patch.sum(-1).clamp_min(1))
    # On a fresh touchdown, travel during the preceding airborne interval
    # cannot measure sliding. Only weight slabs loaded at both sample times.
    weight = torch.minimum(previous_load, load) * patch.any(-1)
    return (speed * weight).sum(-1) / weight.sum(-1).clamp_min(1e-6)


class Simulator:
    dt = DT

    def __init__(self, device, n, backend="auto", seed=1, noise=0.005, terrain="flat", marker_stairs=False):
        self.device = device
        self.n = n
        self.place = compute_device(device, backend)
        self.shared = self.place.type == "cuda"
        self.seed(seed)
        self.noise = noise
        self.rig = r = Rig(terrain=terrain, marker_stairs=marker_stairs)
        # Leave room for load-induced settling above the support. The free
        # object's bottom remains exactly flush with the physical tabletop.
        r.support[0][2] -= 0.015
        r.centers[r.object_id][2] -= 0.015
        self.j = len(r.joints)
        self.solver = r.build().compile(device, batch_size=n, cuda_shared=self.shared)
        if self.shared:
            if hasattr(self.solver, "reserve_max_contacts"):
                self.solver.reserve_max_contacts()
            else:
                self.solver.reserve_contacts(8 * math.comb(len(r.names) + 2 + len(r.terrain), 2))
        self.cmd = tensor.Tensor(
            device, (n, self.j), host_visible=not self.shared, cuda_shared=self.shared
        )
        self.pairs = Pairs(r, n, self.place)
        self.extension = Reach(n, self.place, r)
        self.task = Tasks(n, self.place, DT, r.height)
        T = lambda x: torch.as_tensor(np.asarray(x), device=self.place, dtype=torch.float32)
        self.mass = T(r.masses[: r.human])
        self.com = T(r.com[: r.human])
        self.half = T(r.sizes) * 0.5
        self.feet = torch.as_tensor(r.soles, device=self.place)
        signs = T(list(product((-1., 1.), repeat=3)))
        self.sole_corners = self.half[self.feet][:, :, None] * signs
        self.slip = self.mass.new_zeros((n, 2))
        self.leg = torch.as_tensor(
            [r.index("lowerleg01." + s) for s in ("L", "R")], device=self.place
        )
        self.nonfoot = torch.as_tensor(
            sorted(set(range(r.human)) - set(r.soles.flatten())), device=self.place
        )
        self.arm = torch.as_tensor(
            [
                i
                for i, (name, *_) in enumerate(r.joints)
                if name.startswith(("upperarm", "shoulder", "lowerarm", "wrist", "finger"))
            ],
            device=self.place,
        )
        self.origin = T(np.zeros((n, 3)))
        self.obj_start = torch.zeros_like(self.origin)
        self.vel = T(np.zeros((n, len(r.names), 3)))
        self.ang = T(np.zeros((n, 3)))
        self.actions = 3 * self.j
        self.restart()
        self.inputs = self.observe().shape[1]

    def seed(self, seed):
        self.rng = np.random.default_rng(seed)
        self.noise_rng = torch.Generator(device=self.place).manual_seed(int(seed) + 1)

    def _copy(self, storage):
        if self.shared:
            stream = torch.cuda.current_stream(self.place)
            with storage.external_access(stream=stream.cuda_stream) as ptr:
                return torch.from_dlpack(ptr).clone()
        v = storage.view
        raw = v.buffer.get_data(v.offset, v.byte_size)
        return torch.from_numpy(np.frombuffer(raw, dtype=np.float32).copy().reshape(v.shape))

    def _read(self):
        w = self.solver
        p = self._copy(w.pose_tensor)[:, : len(self.rig.names)]
        f = self._copy(w.contact_force_tensor)[:, : len(self.rig.names)]
        j = self._copy(w.joint_tensor)[:, : self.j]
        q = p[..., 3:]
        self.bad = (
            ~torch.isfinite(p).all((1, 2))
            | ~torch.isfinite(f).all((1, 2))
            | ~torch.isfinite(j).all((1, 2))
            | (q.square().sum(-1) < 0.5).any(1)
            | (j[..., 1].abs() > 500).any(1)
        )
        self.poses = p.nan_to_num()
        self.force = f.nan_to_num()
        self.joint = j.nan_to_num()

    def _physics(self, cmd):
        w = self.solver
        if self.shared:
            stream = torch.cuda.current_stream(self.place)
            with self.cmd.external_access(stream=stream.cuda_stream) as ptr:
                torch.from_dlpack(ptr).copy_(cmd)
            w.submit(DT / INNER, substeps=SUBSTEPS, commands=self.cmd.view)
        else:
            self.cmd.view.buffer.set_data(0, cmd.contiguous().numpy())
            w.step(DT / INNER, substeps=SUBSTEPS, commands=self.cmd.view)
        self._read()

    def restart(self):
        self.reset(np.arange(self.n), np.zeros(self.n, dtype=int), np.zeros(self.n))

    @torch.no_grad()
    def reset(self, indices, skills, levels, *, spawn_x=None, body_start=None):
        ids = np.array(indices, dtype=int)
        if not len(ids):
            return
        skills = np.asarray(skills, dtype=int)
        levels = np.asarray(levels, dtype=float)
        if (
            ids.shape != skills.shape
            or ids.shape != levels.shape
            or len(np.unique(ids)) != len(ids)
            or ids.min() < 0
            or ids.max() >= self.n
            or skills.min() < 0
            or skills.max() > REACH
            or not np.isfinite(levels).all()
            or levels.min() < 0
            or levels.max() > 1
        ):
            raise ValueError("Invalid lane reset")
        r = self.rig
        self.solver.reset(ids.tolist())
        scale = np.where(skills == GRASP, 0.0, 0.002 + 0.022 * levels)
        lean = self.rng.uniform(-1.0, 1.0, (len(ids), 2)) * scale[:, None]
        loc = hands.spawn(r, levels, self.rng)
        roots = []
        vels = []
        omegas = []
        for k, lane in enumerate(ids):
            pos, quat, vel, omega = r.start(lean[k, 0], lean[k, 1] * 2.0)
            origin = pos[0].copy()
            if body_start is not None:
                for field, values in zip((pos, quat, vel, omega), body_start, strict=True):
                    field[:r.human] = values[k]
                origin = np.asarray(r.centers[0]).copy()
            if spawn_x is not None:
                pos[:r.human, 0] += spawn_x[k]
                origin[0] += spawn_x[k]
            target = skills[k] == GRASP
            if not target:
                loc[k] = (5.0, 2.0, FLOOR + r.sizes[r.object_id][2] * 0.5)
            pos[r.object_id] = loc[k]
            table = r.support[0] if target else (10.0, 3.0, -3.0)
            self.solver.set_kinematic_pose(r.table_id, ph.Pose(table), instance=int(lane))
            for i, h in enumerate(r.handles):
                self.solver.set_rigid_state(
                    h, ph.Pose(pos[i], quat[i]), vel[i], omega[i], instance=int(lane)
                )
            roots.append(origin)
            vels.append(vel)
            omegas.append(omega[0])
        idx = torch.as_tensor(ids, device=self.place)
        self.task.reset(
            idx,
            torch.as_tensor(np.where(skills == REACH, 0, skills), device=self.place),
            torch.as_tensor(levels, device=self.place, dtype=torch.float32),
        )
        for store, data in (
            (self.origin, roots),
            (self.obj_start, loc),
            (self.vel, vels),
            (self.ang, omegas),
        ):
            store[idx] = torch.as_tensor(np.array(data), device=self.place, dtype=torch.float32)
        prior_force = getattr(self, "force", None)
        self._read()
        if prior_force is not None:
            self.force = prior_force
        self.extension.reset(idx, skills, levels, self.poses, self.rng)
        self.force[idx] = 0.0
        self.slip[idx] = 0.
        self.pairs.reset(idx, self.joint[idx, :, 0])
        self._sensors()

    def _sensors(self, previous_feet=None):
        r = self.rig
        p = self.poses
        pos = p[:, :, :3]
        xyz = pos[:, 0]
        body = p[:, : r.human]
        com = body[:, :, :3] + rotate(body[:, :, 3:], self.com.expand(self.n, -1, -1))
        self.com_relative = (com * self.mass[None, :, None]).sum(1) / self.mass.sum() - xyz
        up = vertical(p[:, :, 3:])
        self.up = up[:, :2]
        bottom = pos[:, :, 2] - (up.abs() * self.half).sum(2)
        gap = bottom - FLOOR
        for center, size in r.terrain:
            above = ((pos[:, :, 0] - center[0]).abs() <= size[0] / 2) & (
                (pos[:, :, 1] - center[1]).abs() <= size[1] / 2)
            ground_gap = bottom - (center[2] + size[2] / 2)
            gap = torch.where(above, torch.minimum(gap, ground_gap), gap)
        foot_gap = gap[:, self.feet]
        load = torch.where(foot_gap < 0.018, self.force[:, self.feet, 2].clamp_min(0.0), 0.0)
        if previous_feet is not None:
            self.slip = sole_slip(previous_feet, p[:, self.feet], self.sole_corners,
                                  self.load, load, self.dt)
        self.load = load
        contact = load.sum(2) > 6.0
        self.foot = pos[:, self.feet].mean(2)
        q = p[:, 0, 3:]
        yaw = torch.atan2(
            2 * (q[:, 3] * q[:, 2] + q[:, 0] * q[:, 1]),
            1 - 2 * (q[:, 1].square() + q[:, 2].square()),
        )
        nonfoot = ((gap[:, self.nonfoot] < 0.012) & (self.force[:, self.nonfoot, 2] > 3.0)).any(1)
        other = hands.sense(r, p, self.force, self.obj_start)
        self.object_obs = other.pop("features")
        self.state = dict(
            height=xyz[:, 2] - FLOOR,
            up=up[:, 1, 2],
            pelvis_up=up[:, 0, 2],
            forward=self.origin[:, 1] - xyz[:, 1],
            lateral=xyz[:, 0] - self.origin[:, 0],
            speed=-self.vel[:, 0, 1],
            side_speed=self.vel[:, 0, 0],
            yaw=yaw,
            contact=contact,
            clearance=foot_gap.amin(2),
            foot_forward=-self.foot[:, :, 1],
            slip=self.slip,
            knee=self.joint[:, self.leg, 0],
            ground_hit=nonfoot,
            invalid=self.bad,
            object_speed=self.vel[:, r.object_id].norm(dim=1),
            **other,
        )

    def observe(self):
        s = self.state
        grasp = (self.task.skill == GRASP)[:, None]
        p = self.pairs
        xy = torch.stack((s["lateral"], s["forward"]), 1)
        # Station error is meaningful only during stationary tasks.
        xy[:, 1] *= (self.task.skill != 2) & (self.task.skill != 3)
        return (
            torch.cat(
                (
                    self.task.command(),
                    self.up.flatten(1),
                    s["yaw"].sin()[:, None],
                    s["yaw"].cos()[:, None],
                    self.vel[:, 0],
                    self.ang * 0.2,
                    (s["height"] - self.rig.height)[:, None] * 3,
                    xy * 3,
                    self.com_relative * 3,
                    self.joint[:, :, 0],
                    self.joint[:, :, 1] * 0.1,
                    p.reference,
                    p.active.flatten(1),
                    p.last,
                    (self.foot - self.poses[:, :1, :3]).flatten(1),
                    self.vel[:, self.feet].mean(2).flatten(1),
                    (self.load / 400.0).flatten(1),
                    s["clearance"] * 4,
                    s["contact"].float(),
                    self.object_obs * grasp,
                    self.vel[:, self.rig.object_id] * grasp,
                    self.extension.observe(self.poses),
                ),
                1,
            )
            .nan_to_num()
            .clamp(-6, 6)
        )

    @torch.no_grad()
    def advance_physics(self, raw):
        """Apply muscle commands for one control interval and refresh physical sensors."""
        p = self.pairs
        noise = torch.randn(p.exc.shape, generator=self.noise_rng, device=self.place) * self.noise
        p.set_target(raw, noise)
        before = self.poses
        torque = torch.zeros_like(p.reference)
        cost = 0.0
        work = 0.0
        bad = self.bad.clone()
        loads = 0.0
        for _ in range(INNER):
            cmd, power = p.forces(self.joint)
            torque += cmd * (p.capacity / INNER)
            old = self.joint[:, :, 0]
            self._physics(cmd)
            loads = loads + self.force
            bad |= self.bad
            cost = cost + power * (DT / INNER)
            work = work + p.active_work(p.pull, self.joint[:, :, 0] - old)
        self.force = loads / INNER
        self.bad = bad
        self.vel = (self.poses[:, :, :3] - before[:, :, :3]) / DT
        a, b = before[:, 0, 3:], self.poses[:, 0, 3:]
        v = b[:, :3] * a[:, 3:] - a[:, :3] * b[:, 3:] + torch.linalg.cross(a[:, :3], b[:, :3])
        self.ang = v * (2.0 / DT) * torch.sign((a * b).sum(1, keepdim=True))
        self._sensors(before[:, self.feet])
        self.last_torque = torque
        self.last_holding_energy = cost.sum(1).nan_to_num()
        self.last_work_energy = work.sum(1).nan_to_num()
        self.last_energy = (self.last_holding_energy + self.last_work_energy).nan_to_num()
        self.last_arm = cost[:, self.arm].sum(1).nan_to_num()
        self.last_arm_energy = (self.last_arm + work[:, self.arm].sum(1)).nan_to_num()

    @torch.no_grad()
    def step(self, raw):
        self.advance_physics(raw)
        rate, fail, timeout, ok = self.task.step(self.state)
        return self.extension.step(self.poses, rate, fail, timeout, ok, DT)
