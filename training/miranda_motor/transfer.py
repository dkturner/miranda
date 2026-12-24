"""A sixth task that reuses standing and adds a stationary left-palm target."""

import math

import numpy as np
import torch
from scipy.spatial.transform import Rotation

REACH = 5
FEATURES = 8
HOLD_S = 0.25
RADIUS_M = 0.04


class Reach:
    """One stationary world-space goal per active lane, with no actuator access."""

    def __init__(self, n, device, rig):
        self.palm = rig.names.index("wrist.L")
        self.root = rig.names.index("pelvis")
        self.active = torch.zeros(n, device=device, dtype=torch.bool)
        self.target = torch.zeros((n, 3), device=device)
        self.distance = torch.zeros(n, device=device)
        self.hold = torch.zeros_like(self.distance)
        self.ticks = torch.zeros(n, device=device, dtype=torch.long)
        # Use Miranda's arm lengths to sample points inside the reachable workspace.
        elbow = rig.bind["lowerarm01.L"]
        self.upper = elbow - rig.bind["upperarm01.L"]
        self.lower = rig.centers[self.palm] - elbow

    def _sample(self, difficulty, rng):
        # Forward kinematics only generates points at reset. Discard the angles.
        # On this rig the common shoulder pivot rotates about Y then X, elbow X.
        a, b, c = rng.random((3, len(difficulty)))
        side = (2 * a - 1) * (0.10 + 0.30 * difficulty)
        forward = -(0.13 + 0.09 * b + difficulty * (0.06 + 0.28 * b))
        bend = -(0.03 + 0.05 * c + 0.35 * difficulty * c)
        upper = Rotation.from_euler("YX", np.stack((side, forward), 1))
        forearm = Rotation.from_euler("X", bend[:, None]).apply(self.lower)
        return upper.apply(self.upper + forearm) - (self.upper + self.lower)

    def reset(self, idx, skills, levels, poses, rng):
        """Replace only selected lanes. Base-task resets consume no extra RNG."""
        active = np.asarray(skills) == REACH
        offsets = np.zeros((len(active), 3), dtype=np.float32)
        if active.any():
            offsets[active] = self._sample(np.asarray(levels)[active], rng)
        device = self.target.device
        enabled = torch.from_numpy(active).to(device, non_blocking=True)
        delta = torch.from_numpy(offsets).to(device, non_blocking=True)
        self.active[idx] = enabled
        self.target[idx] = torch.where(enabled[:, None], poses[idx, self.palm, :3] + delta, 0.0)
        self.distance[idx] = delta.norm(dim=1)
        self.ticks[idx] = 0
        self.hold[idx] = 0

    def observe(self, poses):
        """Flag, goal minus palm and pelvis (metres), and hold fraction."""
        obs = torch.cat(
            (
                self.active[:, None].float(),
                self.target - poses[:, self.palm, :3],
                self.target - poses[:, self.root, :3],
                (self.hold[:, None] / HOLD_S).clamp_max(1.0),
            ),
            dim=1,
        )
        return torch.where(self.active[:, None], obs.nan_to_num(), 0.0)

    def step(self, poses, rate, fail, timeout, ok, dt):
        """Combine the standing test and final uninterrupted reach hold."""
        error = (self.target - poses[:, self.palm, :3]).norm(dim=1)
        fail = fail | (self.active & ~torch.isfinite(error))
        self.distance = torch.where(self.active, error.nan_to_num(nan=1.0, posinf=1.0), 0.0)
        inside = self.active & ~fail & (self.distance <= RADIUS_M)
        self.ticks = torch.where(inside, self.ticks + 1, 0)
        self.hold = self.ticks * dt
        held = self.ticks >= math.ceil(HOLD_S / dt)
        # The broad term rewards approaching a distant goal. Precise control
        # pays only in combination with a good standing score.
        approach = 1 / (1 + (self.distance / 0.18).square())
        precision = torch.exp(-(self.distance / RADIUS_M).square())
        reach = rate * (0.45 + 0.30 * approach + 0.18 * precision + 0.07 * held.float())
        rate = torch.where(self.active, torch.where(fail, 0.0, reach), rate)
        ok = ok & (~self.active | (timeout & ~fail & held))
        return rate, fail, timeout, ok

    def metrics(self):
        return {"reach_error_m": self.distance, "reach_hold_s": self.hold}
