"""Contact-timed training teacher using a mirrored physical stepping sequence."""
from pathlib import Path

import numpy as np
import torch

from .world import rotate
from .walk_swing_catch import SwingCatch


class CyclicStepTeacher:
    """Play the fitted launch, exchanging the legs after an eligible strike.

    The stored waveform is the framewise median of muscle commands and joint
    measurements from 15 physical launches with a forward right-foot placement.
    Per-lane phase and contact feedback extend the sequence after that placement.
    The teacher can supply local examples even on trials which eventually fall.
    """
    ticks = 240

    def __init__(self, env, profile="advancing"):
        self.env = env
        if profile not in ("advancing", "transfer", "recovery", "mixed"):
            raise ValueError(f"Unknown walking teacher profile {profile!r}")
        with np.load(Path(__file__).with_suffix(".npz"), allow_pickle=False) as data:
            command = env.origin.new_tensor(data["commands"])
            angle = env.origin.new_tensor(data["angle"])
            rate = env.origin.new_tensor(data["rate"])
            self.tempo, self.earliest, self.latest, self.restart = data["phase"].tolist()
            self.angle_gain, self.rate_gain = data["joint_feedback"].tolist()
            self.yaw_gain, self.turn_gain = data["yaw"].tolist()
            self.swing_hip, self.stance_ankle = data["forward"].tolist()
            self.swing_abduction, self.stance_roll = data["lateral"].tolist()
            # The advancing profile produced more distinct forward placements.
            # The transfer profile supplied more examples of a settled stance.
            selection = np.zeros(env.n, dtype=np.int64)
            if profile == "transfer":
                selection[:] = 1
            elif profile == "mixed":
                selection[3::8] = 1
            recovering = np.full(env.n, profile == "recovery", dtype=bool)
            if profile == "mixed":
                recovering[7::8] = True
            self.recovery_lanes = torch.as_tensor(recovering, device=env.place)
            recovery_gains = data["sagittal_catch"].tolist() if np.any(recovering) else None

            def gains(name):
                return env.origin.new_tensor(data[name][selection]).split(1, dim=1)

            self.cadence_bias, self.speed_tempo, self.side_tempo = (g[:, 0] for g in gains("tempo_feedback"))
            self.forward_time, self.side_time = gains("capture_time")
            self.hip_placement = gains("swing_placement")
            self.roll_placement = gains("loaded_roll")
            self.ankle_placement = gains("loaded_pitch")
            self.pitch_hip, self.roll_hip, self.extend_knee, spine = gains("posture")
            self.bend_spine = spine[:, 0]

        names = [joint[0] for joint in env.rig.joints]
        partner = []
        for name in names:
            suffix = ".R" if name.endswith(".L") else ".L"
            opposite = name[:-2] + suffix if name.endswith((".L", ".R")) else name
            partner.append(names.index(opposite) if opposite in names else names.index(name))
        sign = env.origin.new_tensor([-1. if k in ("spine_roll", "spine_twist", "head") else 1. for k in names])
        reference, drive, activation = command.chunk(3, dim=-1)
        mirrored = torch.cat((reference[:, partner] * sign, drive[:, partner] * sign, activation[:, partner]), 1)
        self.commands = torch.stack((command, mirrored))
        self.angle = torch.stack((angle, angle[:, partner] * sign))
        self.rate = torch.stack((rate, rate[:, partner] * sign))
        def both(name):
            return [env.rig.index(name + side) for side in (".L", ".R")]
        self.hips, self.ankles = both("upperleg01"), both("foot")
        self.rotation, self.abduction, self.roll = both("hip_rotation"), both("hip_abduction"), both("ankle_roll")
        self.knees = both("lowerleg01")
        self.spine = env.rig.index("spine05")
        self.catch = SwingCatch(env, self, recovery_gains) if recovery_gains is not None else None
        self.up = env.origin.new_tensor([0., 0., 1.]).expand(env.n, -1)
        self.catch_start = env.task.age.new_full((env.n,), self.ticks + 1)
        self.side = env.origin.new_tensor([1., -1.])
        self.phase = env.origin.new_zeros(env.n)
        self.mirror = torch.zeros(env.n, device=env.place, dtype=torch.bool)
        self.previous_count = torch.zeros_like(env.task.step_count)

    @torch.no_grad()
    def action(self, tick):
        """Call once per physical tick; a zero resets the phase of its own lane."""
        env = self.env
        tick = torch.as_tensor(tick, device=env.place).expand(env.n)
        fresh = tick == 0
        self.catch_start = torch.where(fresh, self.ticks + 1, self.catch_start)
        first = (env.task.step_count >= 1) & (tick >= 33) & (self.catch_start > self.ticks)
        self.catch_start = torch.where(first, tick, self.catch_start)
        blend = ((tick - self.catch_start).clamp(0, 16) / 16.).to(env.origin)
        lateral_velocity = env.vel[:, 0, 0]
        forward_error = env.state["speed"] - .30
        change = self.cadence_bias + self.speed_tempo * forward_error + self.side_tempo * lateral_velocity.abs()
        phase = self.phase + blend * change.clamp(-.45, .85) + self.tempo
        strike = env.task.step_count > self.previous_count
        switch = (phase >= self.latest) | ((phase >= self.earliest) & strike)
        self.mirror = torch.where(fresh, False, self.mirror ^ switch)
        self.phase = torch.where(fresh, 0., torch.where(switch, self.restart, phase))
        self.previous_count = env.task.step_count.clone()
        index = self.phase.round().long().clamp(0, self.commands.shape[1]-1)
        side = self.mirror.long()
        command = self.commands[side, index]
        drive = command[:, env.j:2*env.j]
        drive += (self.angle_gain * (self.angle[side, index] - env.joint[:, :, 0])
                  + self.rate_gain * (self.rate[side, index] - env.joint[:, :, 1]))
        load = env.load.sum(2)
        stance = load / load.sum(1, keepdim=True).clamp_min(1.)
        swing = 1. - stance
        speed = env.state["speed"][:, None] - .30
        lateral = env.state["side_speed"][:, None]
        yaw = self.yaw_gain * env.state["yaw"][:, None] + self.turn_gain * env.ang[:, 2:3]
        drive[:, self.rotation] += stance * self.side * yaw
        drive[:, self.hips] += swing * speed * self.swing_hip
        drive[:, self.ankles] += stance * speed * self.stance_ankle
        drive[:, self.abduction] += self.side * self.swing_abduction * lateral * swing
        drive[:, self.roll] += self.side * self.stance_roll * lateral * stance
        # Move the swing sole toward the extrapolated centre of mass. The
        # loaded leg damps lateral drift and supplies the braking moment.
        centre = env.poses[:, 0, :3] + env.com_relative
        fore = centre[:, 1:2] + self.forward_time * env.vel[:, 0, 1:2] - .06 - env.foot[:, :, 1]
        cross = centre[:, :1] + self.side_time * lateral_velocity[:, None] + self.side * .11 - env.foot[:, :, 0]
        fore, cross = fore.clamp(-.6, .6), cross.clamp(-.6, .6) * self.side
        weight = blend[:, None]
        fg, fv, lg, lv = self.hip_placement
        drive[:, self.hips] += (swing * (fg * fore + fv * speed)) * weight
        drive[:, self.abduction] += (swing * (lg * cross + lv * lateral_velocity[:, None] * self.side)) * weight
        rg, rv = self.roll_placement
        drive[:, self.roll] += (stance * self.side * (rg * env.state["lateral"][:, None] + rv * lateral_velocity[:, None])) * weight
        bg, bv = self.ankle_placement
        drive[:, self.ankles] += (stance * (bg * speed + bv * (centre[:, 1:2] - env.foot[:, :, 1]))) * weight
        up = rotate(env.poses[:, 0, 3:], self.up)
        drive[:, self.hips] += (stance * self.pitch_hip * up[:, 1:2]) * weight
        drive[:, self.abduction] += (stance * self.roll_hip * up[:, :1] * self.side) * weight
        drive[:, self.knees] += (self.extend_knee * stance * (env.rig.height - env.state["height"])[:, None]) * weight
        drive[:, self.spine] += blend * self.bend_spine * up[:, 1]
        if self.catch is not None:
            self.catch.apply(env, self, tick, self.recovery_lanes, command, stance, centre, up)
        return command
