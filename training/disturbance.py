"""Timed planar impulses applied only as test or training disturbances."""
import numpy as np
from hotfish import physics


def push(env, instances, impulses):
    """Apply a world-frame impulse (N s) at the pelvis COM without changing its pose."""
    handle = env.body.handles[0]
    poses = env.poses[instances, 0].cpu().numpy()
    for lane, pose, impulse in zip(instances, poses, impulses, strict=True):
        velocity = env.world.rigid_velocity(handle, int(lane))
        raw = np.frombuffer(velocity.buffer.get_data(velocity.offset, velocity.byte_size), np.float32)
        linear = raw[:3].copy()
        linear[:2] += impulse / env.body.masses[0]
        env.world.set_rigid_state(handle, physics.Pose(pose[:3], pose[3:]), linear, raw[4:7], instance=int(lane))


class PushSchedule:
    def __init__(self, batch):
        self.clock = np.zeros(batch, dtype=np.int64)
        self.tick = np.zeros_like(self.clock)
        self.impulse = np.zeros((batch, 2))
        self.enabled = True
        self.repeat = True

    def reset(self, lanes, tilts):
        # Equal reset disturbances give equal timed challenges in paired trials.
        pitch, lateral = tilts.T
        self.clock[lanes] = 0
        self.tick[lanes] = 60 + np.rint(60*np.clip(abs(pitch)/.035, 0, 1))
        axis = np.abs(pitch) > np.abs(lateral)
        sign = np.where(axis, np.sign(lateral), np.sign(pitch))
        strength = 8. * np.clip(np.hypot(pitch,lateral)/.035,0,1)
        self.impulse[lanes] = np.stack((~axis,axis),axis=1)*((strength*sign)[:,None])

    def step(self, env):
        if self.enabled:
            due = np.flatnonzero(self.clock == self.tick)
            if len(due):
                push(env, due, self.impulse[due])
                self.tick[due] += 360 if self.repeat else 10**9
                # Rotate subsequent pushes through both axes and both signs.
                lateral, forward = self.impulse[due].T.copy()
                self.impulse[due] = np.stack((-forward, lateral), axis=1)
        self.clock += 1
