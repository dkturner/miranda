"""Cartesian tracking on the live Hotfish simulation, independent of the actor."""
import numpy as np
import torch

from .course import LEVELS, NAMES
from .marker_clips import Landmarks, animation, STAIRS, LOOK, STAIR_X
from .tasks import STAND, WALK, GRASP
from .transfer import REACH
from .world import Simulator, rotate


def marker_observation(gravity, velocity, omega, angles, rates, reference, active, pull, forces, errors):
    """Body-frame inputs shared by the differentiable warm-up and the live actor."""
    return torch.cat((gravity, velocity, omega * .2, angles, rates * .1, reference,
                      active.flatten(1), pull.flatten(1), forces.flatten(1) / 400.,
                      errors.flatten(1)), 1).nan_to_num().clamp(-10, 10)


class MarkerSimulator(Simulator):
    def __init__(self, *args, **kwargs):
        self.trial_ticks = None
        super().__init__(*args, marker_stairs=True, **kwargs)

    def restart(self):
        self.sites = Landmarks(self.rig)
        self.site_ids = torch.tensor(self.sites.bodies, device=self.place)
        self.offsets = torch.tensor(self.sites.local, dtype=torch.float32, device=self.place)
        clips = [animation(self.rig, self.sites, s, d) for s in range(len(NAMES)) for d in LEVELS]
        lengths = np.array([len(clip)-1 for clip in clips])
        padded = np.stack([np.pad(c, ((0, lengths.max()+1-len(c)),(0,0),(0,0)), mode="edge") for c in clips])
        self.clips = torch.as_tensor(padded, device=self.place)
        self.lengths = torch.as_tensor(lengths, device=self.place)
        self.command_skill = torch.zeros_like(self.task.skill)
        self.clip_ids = torch.zeros_like(self.task.skill)
        self.clip_shift = self.origin.clone()
        self.hand_shift = self.origin.clone()
        self.error_sum = self.origin[:, 0].clone()
        self.pinch_hold = self.error_sum.clone()
        self.widths = self.origin.new_tensor([.07,.07,.10,.10,.07,.07,.10,.10,.09,.09,.08,.035])
        super().restart()

    def reset(self, indices, skills, levels):
        if not len(indices):
            return
        skills, levels = np.asarray(skills, dtype=int), np.asarray(levels)
        if np.any((skills < 0) | (skills >= len(NAMES))) or not np.isin(levels, LEVELS).all():
            raise ValueError("Unknown marker animation or difficulty")
        physical = np.where(skills == STAIRS, WALK, np.where(np.isin(skills, [LOOK, REACH]), STAND, skills))
        dx = np.where(skills == STAIRS, STAIR_X, 0.)
        super().reset(indices, physical, levels, spawn_x=dx)
        ids = torch.as_tensor(indices, device=self.place)
        self.command_skill[ids] = torch.as_tensor(skills, device=self.place)
        which = torch.as_tensor(skills*len(LEVELS) + np.searchsorted(LEVELS, levels), device=self.place)
        self.clip_ids[ids] = which
        horizon = self.lengths[which]
        self.task.horizon[ids] = horizon if self.trial_ticks is None else horizon.clamp_max(self.trial_ticks)
        self.clip_shift[ids] = 0.
        self.clip_shift[ids, 0] = self.origin.new_tensor(dx)
        # Align the nominal grasp trajectory to the box actually spawned for this episode.
        nominal = self.origin.new_tensor(self.rig.centers[self.rig.object_id]).expand(len(ids), -1).clone()
        nominal[:, 1] -= .0535*self.task.difficulty[ids]
        self.hand_shift[ids] = (self.obj_start[ids] - nominal) * (self.command_skill[ids] == GRASP)[:, None]
        self.error_sum[ids] = self.pinch_hold[ids] = 0.

    def targets(self, tick):
        tick = torch.minimum(tick, self.task.horizon)
        xyz = self.clips[self.clip_ids, tick] + self.clip_shift[:, None]
        blend = (tick * self.dt / .5).clamp(0, 1)
        xyz[:, self.sites.names.index("hand.L")] += self.hand_shift * (blend.square()*(3-2*blend))[:, None]
        return xyz

    def positions(self):
        sites = self.poses[:, self.site_ids]
        return sites[..., :3] + rotate(sites[..., 3:], self.offsets.expand(self.n, -1, -1))

    def observe(self):
        p = self.pairs
        root = self.poses[:, 0, 3:]
        inv = torch.cat((-root[:, :3], root[:, 3:]), 1)
        def local(vectors):
            return rotate(inv[:, None], vectors)
        floating = torch.stack((self.origin.new_tensor([0., 0., -1.]).expand(self.n, -1),
                                self.vel[:, 0], self.ang), 1)
        return marker_observation(*local(floating).unbind(1), *self.joint.unbind(-1),
                                  p.reference, p.active, p.pull,
                                  local(self.force[:, :self.rig.human, :3]),
                                  local(self.targets(self.task.age + 1) - self.positions()))

    @torch.no_grad()
    def step(self, raw):
        self.advance_physics(raw)
        self.task.age += 1
        failed = self.task.failed(self.state)
        dist = (self.targets(self.task.age) - self.positions()).norm(dim=-1)
        self.error_sum += dist.mean(1)
        match = torch.exp(-(dist / self.widths).square())
        rate = .70*match.mean(1) + .30*match.amin(1)
        # A hand centre alone cannot distinguish a closed grasp from an open hand.
        # Verify contact and actual object lift in physics for the grasp clips.
        grasp = self.command_skill == GRASP
        held = self.state["pinch"] & ((self.task.difficulty == 0) |
                                     (self.state["lift"] >= .06+.08*self.task.difficulty))
        self.pinch_hold = (self.pinch_hold+self.dt) * held
        rate = torch.where(grasp, .75*rate + .15*self.state["pinch"].float() + .1*held.float(), rate)
        done = self.task.age >= self.task.horizon
        ok = done & ~failed & (self.error_sum/self.task.age < .08) & (dist.amax(1)<.12)
        full_grasp = grasp & (self.task.horizon == self.lengths[self.clip_ids])
        return rate, failed, done, ok & (~full_grasp | (self.pinch_hold >= .12))
