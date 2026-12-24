"""Sagittal swing-foot placement and loaded-leg braking for recovery demonstrations."""
import math

import numpy as np
import torch

from .world import rotate


class SwingCatch:
    """Aim the swing ankle ahead of the COM using the rig's two leg segment lengths."""
    def __init__(self, env, gait, gains):
        (self.start_tick, self.lateral_time, self.lead, self.anticipation, self.clearance,
         self.hip_gain, self.hip_damping, self.knee_gain, self.knee_damping,
         self.reference_gain, self.level_ankle, self.stance_tilt, self.stance_speed,
         self.brake_speed, self.brake_position, self.straighten_spine) = gains
        anchors = np.asarray(env.rig.anchors)
        hip, knee, ankle = anchors[gait.hips], anchors[gait.knees], anchors[gait.ankles]
        thigh, shin = (knee - hip)[:, 1:], (ankle - knee)[:, 1:]
        self.thigh, self.shin = (env.origin.new_tensor(np.linalg.norm(seg, axis=1)) for seg in (thigh, shin))
        self.thigh_rest, self.shin_rest = (env.origin.new_tensor(np.arctan2(seg[:, 0], -seg[:, 1])) for seg in (thigh, shin))
        self.hip_offset = env.origin.new_tensor(hip - env.rig.centers[0])
        self.ankle_z = env.origin.new_tensor(ankle[:, 2])

    def apply(self, env, gait, tick, enabled, command, stance, centre, up):
        blend = ((tick - self.start_tick) / 14).clamp(0., 1.) * enabled
        moving = torch.stack((gait.mirror, ~gait.mirror), dim=1)
        swing = moving * (.8 + .2 * (1. - stance)) * blend[:, None]
        progress = (gait.phase / gait.earliest).clamp(0., 1.)
        arc = torch.sin(math.pi * progress).square()
        speed = env.state["speed"]
        x = centre[:, :1] + .12 * gait.side + self.lateral_time * env.vel[:, 0, :1]
        y = centre[:, 1:2] - self.lead - self.anticipation * speed[:, None]
        z = self.ankle_z + self.clearance * arc[:, None]
        target = torch.stack((x, y.expand(-1, 2), z), dim=2)
        root = env.poses[:, 0]
        inverse = torch.cat((-root[:, 3:6], root[:, 6:]), dim=1)
        leg = rotate(inverse[:, None], target - root[:, None, :3]) - self.hip_offset
        y, down = leg[:, :, 1], (-leg[:, :, 2]).clamp(.4, 1.4)
        bend = ((y.square() + down.square() - self.thigh.square() - self.shin.square()) /
                (2 * self.thigh * self.shin)).clamp(-.995, .995).acos()
        thigh = torch.atan2(y, down) - torch.atan2(self.shin * bend.sin(), self.thigh + self.shin * bend.cos())
        goals = ((gait.hips, thigh - self.thigh_rest, self.hip_gain, self.hip_damping),
                 (gait.knees, bend - self.shin_rest + self.thigh_rest, self.knee_gain, self.knee_damping))
        reference, drive, _ = command.split(env.j, dim=1)
        for joints, angle, gain, damping in goals:
            q, rate = env.joint[:, joints].unbind(-1)
            reference[:, joints] += swing * self.reference_gain * (angle / env.pairs.span[joints] - reference[:, joints])
            drive[:, joints] += swing * (gain * (angle - q) - damping * rate)
        pitch = -torch.atan2(up[:, 1:2], up[:, 2:3])
        level = -pitch - env.joint[:, gait.hips, 0] - env.joint[:, gait.knees, 0]
        drive[:, gait.ankles] += swing * self.level_ankle * (level - env.joint[:, gait.ankles, 0])
        support = blend[:, None] * stance
        speed_error = speed[:, None] - .30
        drive[:, gait.hips] += support * (self.stance_tilt * pitch + self.stance_speed * speed_error)
        drive[:, gait.ankles] += support * (self.brake_speed * speed_error + self.brake_position * (centre[:, 1:2] - env.foot[:, :, 1]))
        drive[:, gait.spine] += blend * self.straighten_spine * pitch[:, 0]
