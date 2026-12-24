"""Muscle teacher for the first right-foot placement of the level-zero walk."""
import json
from pathlib import Path

import torch

from .course import LEVELS
from .tasks import WALK
from .walk_launch import _WalkingTeacher
from .world import rotate


class FirstStepTeacher:
    """Training-only feedback for a 0.55 s launch from a normal physical reset.

    The two smooth curves were fitted in Hotfish. They add bilateral muscle
    differential commands to the nominal gait, with feedback on joint rates,
    load-bearing support, pelvis yaw, torso tilt and clearance. No rigid-body
    trajectory or support force is applied to the simulated character.
    """
    ticks = 33

    def __init__(self, env):
        self.env = env
        self.nominal = _WalkingTeacher(env)
        self.clip = env.clips[WALK * len(LEVELS)]
        self.ref_speed = -torch.diff(self.clip[:, env.pelvis_site, 1]) / env.dt
        self.rate = torch.gradient(self.nominal.angles, spacing=env.dt, dim=0)[0]
        self.up = env.origin.new_tensor([0., 0., 1.]).expand(env.n, -1)
        with Path(__file__).with_suffix(".json").open(encoding="utf-8") as source:
            plan = json.load(source)
        self.gains = plan["gains"]
        self.spine = env.rig.index("spine05")
        self.rotation = [env.rig.index("hip_rotation" + s) for s in (".L", ".R")]
        self.support = env.origin.new_full((env.n, 2), .5)
        self.yaw_rate = env.origin.new_zeros(env.n)
        self.curves = []
        for name in ("nominal", "launch"):
            ids = [env.j + env.rig.index(joint + side) for side in (".L", ".R")
                   for joint in plan[name + "_joint_order"]]
            self.curves.append((plan[name + "_interval"], ids, env.origin.new_tensor(plan[name])))

    @torch.no_grad()
    def action(self, tick):
        if isinstance(tick, int) and not 0 <= tick < self.ticks:
            raise ValueError("The first-step teacher covers only the 33 ticks from rest")
        env, nominal, g = self.env, self.nominal, self.gains
        tick = torch.as_tensor(tick, dtype=torch.long, device=env.place).expand(env.n)
        command = nominal(tick)
        for index, (interval, ids, knots) in enumerate(self.curves):
            row = torch.div(tick, interval, rounding_mode="floor")
            u = (tick.remainder(interval) / interval)[:, None]
            correction = torch.lerp(knots[row], knots[row + 1], u * u * (3 - 2*u))
            command[:, ids] += correction * (g["nominal_mix"] if index == 0 else 1.)

        loads = env.load.sum(2)
        support = loads / loads.sum(1, keepdim=True).clamp_min(1.)
        fresh = tick == 0
        self.support = torch.where(fresh[:, None], .5, self.support)
        self.yaw_rate = torch.where(fresh, 0., self.yaw_rate)
        self.support = .72 * self.support + .28 * support
        self.yaw_rate = .75 * self.yaw_rate + .25 * env.ang[:, 2]
        swing = 1. - self.support
        side = nominal.side
        velocity_error = (self.rate[tick] - env.joint[:, :, 1]).clamp(-20., 20.)
        drive = command[:, env.j:2 * env.j]
        yaw = g["yaw"] * env.state["yaw"].clamp(-1.6, 1.6) + g["yaw_velocity"] * self.yaw_rate
        drive[:, self.rotation] += self.support * yaw.clamp(-1.7, 1.7)[:, None] * side
        drive[:, self.rotation] += g["hip_rotation_damping"] * velocity_error[:, self.rotation]
        drive[:, self.spine] += g["spine_damping"] * velocity_error[:, self.spine]
        legs = (nominal.hip, nominal.knee, nominal.ankle, nominal.abduct, nominal.roll)
        for ids, damping in zip(legs, g["leg_damping"], strict=True):
            drive[:, ids] += damping * velocity_error[:, ids]

        height_error = (self.clip[tick+1][:, env.foot_sites, 2] - env.foot[:, :, 2]).clamp(-.35, .25)
        speed_error = env.vel[:, 0, 1:2] + self.ref_speed[tick, None]
        torso = rotate(env.poses[:, 1, 3:], self.up)
        drive[:, nominal.knee] += g["knee_clearance"] * height_error * swing
        drive[:, nominal.hip] += g["swing_hip_speed"] * speed_error * swing
        drive[:, nominal.ankle] += g["stance_ankle_speed"] * speed_error * self.support
        drive[:, nominal.hip] += g["stance_hip_pitch"] * torso[:, 1:2] * self.support
        drive[:, nominal.abduct] += g["stance_hip_roll"] * torso[:, :1] * side * self.support
        drive[:, self.spine] += g["spine_pitch"] * torso[:, 1]
        return command
