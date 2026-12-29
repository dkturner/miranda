"""Cartesian tracking on the live Hotfish simulation, independent of the actor."""
import numpy as np
import torch

from .course import LEVELS, NAMES
from .marker_clips import Landmarks, animation, animation_pose, grip_apertures, target_motion, LOOKAHEAD_TICKS, STAIRS, LOOK, STAIR_X
from .marker_clips import SETTLE_TICKS, settled_ticks
from .tasks import STAND, WALK, RUN, GRASP
from .marker_reward import locomotion_rate, momentum_rate, tracking_rate
from .walking_support import link_frames
from .transfer import REACH
from .world import Simulator, rotate


def marker_observation(gravity, velocity, omega, angles, rates, reference, active, pull, forces, errors, aperture_errors, lookahead):
    """Body-frame inputs shared by the differentiable warm-up and the live actor."""
    return torch.cat((gravity, velocity, omega * .2, angles, rates * .1, reference,
                      active.flatten(1), pull.flatten(1), forces.flatten(1) / 400.,
                      errors.flatten(1), aperture_errors, lookahead.flatten(1)), 1).nan_to_num().clamp(-10, 10)


class MarkerSimulator(Simulator):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, marker_stairs=True, **kwargs)

    def restart(self):
        self.walk_motion = None
        self.sites = Landmarks(self.rig)
        self.pelvis_site = self.sites.names.index("pelvis")
        self.grasp_sites = [self.sites.names.index(name) for name in ("hand.L", "thumb_tip.L", "finger_tip.L")]
        self.foot_sites = [self.sites.names.index("foot" + side) for side in (".L", ".R")]
        self.site_ids = torch.tensor(self.sites.bodies, device=self.place)
        self.offsets = torch.tensor(self.sites.local, dtype=torch.float32, device=self.place)
        clips = [animation(self.rig, self.sites, s, d) for s in range(len(NAMES)) for d in LEVELS]
        lengths = np.array([len(clip)-1 for clip in clips])
        padded = np.stack([np.pad(c, ((0, lengths.max()+1-len(c)),(0,0),(0,0)), mode="edge") for c in clips])
        self.clips = torch.as_tensor(padded, device=self.place)
        self.lengths = torch.as_tensor(lengths, device=self.place)
        self.target_velocity = self.clips.new_zeros((*self.clips.shape[:2], 2))
        mass = np.asarray(self.rig.masses[:self.rig.human])
        for skill in (WALK, RUN):
            for index, level in enumerate(LEVELS):
                clip = skill * len(LEVELS) + index
                origins, rotation = link_frames(self.rig, *animation_pose(self.rig, skill, level))
                centers = origins + (rotation @ np.asarray(self.rig.com[:self.rig.human])[..., None])[..., 0]
                center = np.average(centers[:, :, :2], weights=mass, axis=1)
                velocity = np.diff(center, axis=0) / self.dt
                self.target_velocity[clip, 1:len(center)] = self.clips.new_tensor(velocity)
        self.impulse_ticks = round(.2 / self.dt)
        self.velocity_history = self.clips.new_zeros((self.impulse_ticks, self.n, 2))
        self.velocity_slot = 0
        self.impulse_start = torch.zeros_like(self.task.age)
        self.lookahead_ticks = self.lengths.new_tensor((1, *LOOKAHEAD_TICKS))
        self.settle_offsets = torch.arange(SETTLE_TICKS + 1, device=self.place)
        self.lookahead_clips = self.clips[:, :, self.sites.lookahead_sites, :]
        self.command_skill = torch.zeros_like(self.task.skill)
        self.clip_ids = torch.zeros_like(self.task.skill)
        self.clip_shift = self.origin.clone()
        self.hand_shift = self.origin.clone()
        self.error_sum = self.origin[:, 0].clone()
        self.pinch_hold = self.error_sum.clone()
        self.widths = self.origin.new_tensor([.07,.07,.10,.10,.07,.07,.10,.10,.09,.09,.08,.035,
                                            .045,.045,.045,.045,.035,.035,.035,.035])
        super().restart()

    def reset(self, indices, skills, levels, *, stride_frames=None, same_start=False):
        if not len(indices):
            return
        skills, levels = np.asarray(skills, dtype=int), np.asarray(levels)
        if np.any((skills < 0) | (skills >= len(NAMES))) or not np.isin(levels, LEVELS).all():
            raise ValueError("Unknown marker animation or difficulty")
        physical = np.where(skills == STAIRS, WALK, np.where(np.isin(skills, [LOOK, REACH]), STAND, skills))
        dx = np.where(skills == STAIRS, STAIR_X, 0.)
        body_start = None
        if stride_frames is not None:
            from .walk_starts import StrideStarts
            frames = np.asarray(stride_frames)
            if (frames.shape != skills.shape or frames.dtype.kind not in "iu" or
                    np.any(skills != WALK) or np.any(levels != 0)):
                raise ValueError("Stride starts require one integer frame per level-zero walking lane")
            if not hasattr(self, "stride_starts"):
                self.stride_starts = StrideStarts(self.rig)
            if np.any(frames <= 0) or np.any(frames >= len(self.stride_starts.angles)-1):
                raise ValueError("Stride start frame outside the interior of the walking clip")
            body_start = self.stride_starts.states(frames)
        super().reset(indices, physical, levels, spawn_x=dx, body_start=body_start, same_start=same_start)
        ids = torch.as_tensor(indices, device=self.place)
        self.command_skill[ids] = torch.as_tensor(skills, device=self.place)
        which = torch.as_tensor(skills*len(LEVELS) + np.searchsorted(LEVELS, levels), device=self.place)
        self.clip_ids[ids] = which
        self.task.horizon[ids] = self.lengths[which]
        if stride_frames is not None:
            self.task.age[ids] = torch.as_tensor(frames, device=self.place)
            angles = self.joint.new_tensor(self.stride_starts.angles[frames])
            rates = self.joint.new_tensor(self.stride_starts.rates[frames])
            self.joint[ids] = torch.stack((angles, rates), -1)
            self.pairs.reset(ids, angles)
            # Begin with balanced co-contraction. The first force and contact
            # readings come from Hotfish after the policy advances the world.
            self.pairs.active[ids] = .5
            self.pairs.exc[ids] = .5
            _, _, pull = self.pairs.contraction(angles, self.pairs.active[ids], angles, rates)
            self.pairs.pull[ids] = pull
        self.impulse_start[ids] = self.task.age[ids]
        self.velocity_history[:, ids] = (self.vel[ids, :self.rig.human, :2] *
                                         self.mass[None, :, None]).sum(1) / self.mass.sum()
        self.clip_shift[ids] = 0.
        self.clip_shift[ids, 0] = self.origin.new_tensor(dx)
        # Align the nominal grasp trajectory to the box actually spawned for this episode.
        nominal = self.origin.new_tensor(self.rig.centers[self.rig.object_id]).expand(len(ids), -1).clone()
        nominal[:, 1] -= .0535*self.task.difficulty[ids]
        self.hand_shift[ids] = (self.obj_start[ids] - nominal) * (self.command_skill[ids] == GRASP)[:, None]
        self.error_sum[ids] = self.pinch_hold[ids] = 0.

    def targets(self, tick):
        return self.target_frames(tick[:, None])[:, 0]

    def target_frames(self, ticks):
        """Requested markers at one or more ticks per lane, including object offsets."""
        tick = torch.minimum(ticks, self.task.horizon[:, None])
        xyz = self.clips[self.clip_ids[:, None], tick] + self.clip_shift[:, None, None]
        blend = (tick * self.dt / .5).clamp(0, 1)
        offset = self.hand_shift[:, None] * (blend.square()*(3-2*blend))[..., None]
        xyz[:, :, self.grasp_sites] += offset[:, :, None]
        return xyz

    def upcoming_motion(self):
        """World-space target travel, with each lane holding its last frame at the deadline."""
        ticks = torch.minimum(self.task.age[:, None] + self.lookahead_ticks, self.task.horizon[:, None])
        return target_motion(self.lookahead_clips[self.clip_ids[:, None], ticks])

    def target_forward(self):
        """Authored forward pelvis displacement, in metres from clip start."""
        return (self.clips[self.clip_ids, 0, self.pelvis_site, 1] -
                self.clips[self.clip_ids, self.task.age, self.pelvis_site, 1])

    def positions(self):
        sites = self.poses[:, self.site_ids]
        return sites[..., :3] + rotate(sites[..., 3:], self.offsets.expand(self.n, -1, -1))

    def observe(self):
        p = self.pairs
        root = self.poses[:, 0, 3:]
        goal = self.targets(self.task.age + 1)
        measured = self.positions()
        inv = torch.cat((-root[:, :3], root[:, 3:]), 1)
        def local(vectors):
            return rotate(inv[:, None], vectors)
        floating = torch.stack((self.origin.new_tensor([0., 0., -1.]).expand(self.n, -1),
                                self.vel[:, 0], self.ang), 1)
        return marker_observation(*local(floating).unbind(1), *self.joint.unbind(-1),
                                  p.reference, p.active, p.pull,
                                  local(self.force[:, :self.rig.human, :3]),
                                  local(goal - measured), grip_apertures(goal) - grip_apertures(measured),
                                  local(self.upcoming_motion()))

    def enable_walk_motion(self):
        if self.walk_motion is None:
            from .walk_effort import UpperBodyMotion
            self.walk_motion = UpperBodyMotion(self)

    @torch.no_grad()
    def step(self, raw):
        before = self.poses
        before_com = before[:, 0, :2] + self.com_relative[:, :2]
        self.advance_physics(raw)
        self.task.age += 1
        velocity = (self.poses[:, 0, :2] + self.com_relative[:, :2] - before_com) / self.dt
        previous = self.velocity_history[self.velocity_slot]
        age = torch.minimum(self.task.age, self.task.horizon)
        start = torch.maximum(age - self.impulse_ticks, self.impulse_start)
        target_velocity = self.target_velocity[self.clip_ids, age]
        change = target_velocity - self.target_velocity[self.clip_ids, start]
        transfer = momentum_rate(velocity, target_velocity, velocity - previous, change, self.state)
        previous.copy_(velocity)
        self.velocity_slot = (self.velocity_slot + 1) % self.impulse_ticks
        failed = self.task.failed(self.state)
        frames = self.target_frames(self.task.age[:, None] - 1 + self.settle_offsets)
        self.last_settled_energy = torch.where(settled_ticks(frames)[:, 0], self.last_energy, 0.)
        target, actual = frames[:, 1], self.positions()
        if self.walk_motion is not None:
            self.last_upper_body_excess = self.walk_motion.measure(before, actual, self.clip_ids, self.task.age)
        dist = (target - actual).norm(dim=-1)
        self.error_sum += dist.mean(1)
        rate = tracking_rate(dist, self.widths)
        gait = (self.command_skill == WALK) | (self.command_skill == RUN)
        strike, _ = self.task.update_foot_contacts(self.state)
        gait_rate = locomotion_rate(rate, actual, target, self.pelvis_site, self.foot_sites,
                                    self.state, strike, self.dt)
        rate = torch.where(gait, gait_rate + transfer, rate)
        # A hand centre alone cannot distinguish a closed grasp from an open hand.
        # Verify contact and actual object lift in physics for the grasp clips.
        grasp = self.command_skill == GRASP
        held = self.state["pinch"] & ((self.task.difficulty == 0) |
                                     (self.state["lift"] >= .06+.08*self.task.difficulty))
        self.pinch_hold = (self.pinch_hold+self.dt) * held
        gap_error = (grip_apertures(target)[:, 0] - grip_apertures(actual)[:, 0]).abs()
        aperture_score = .01 / (.01 + gap_error)
        rate = torch.where(grasp, .65*rate + .1*aperture_score + .15*self.state["pinch"].float()
                           + .1*held.float(), rate)
        done = self.task.age >= self.task.horizon
        ok = done & ~failed & (self.error_sum/self.task.age < .08) & (dist.amax(1)<.12)
        ok = ok & (~gait | (self.task.step_count >= 2))
        return rate, failed, done, ok & (~grasp | (self.pinch_hold >= .12))
