"""Solve Miranda's walk and seed arbitrary contiguous windows of it in Hotfish."""

import numpy as np
import torch

from .muscle import DT, INNER, Pairs
from .recurrent import sensors
from .recruitment import recruitment
from .tasks import WALK
from .teacher import BalanceTeacher, teacher_pose
from .walk_starts import StrideStarts
from .world import Simulator


class WalkPlan:
    """One finite walk. Row t is sensed before applying the command for t."""

    def __init__(self, rig, device="cpu"):
        self.motion = StrideStarts(rig, pose=teacher_pose(rig))
        m = self.motion
        root = m.positions[:, 0] - rig.centers[0]
        goal, _, excitation, force = recruitment(rig, m.angles, root)
        self.ticks = len(goal)
        self.joints = len(rig.joints)
        pairs = Pairs(rig, self.ticks, device)

        def tensor(x):
            return torch.as_tensor(x, dtype=torch.float32, device=device)

        # Bound each equilibrium goal by its own physical range. Supervise the
        # two excitations directly, without an ill-conditioned inverse tanh.
        lo, hi = pairs.lo + .015, pairs.hi - .015
        command = torch.cat(((tensor(goal) - lo) / (hi - lo),
                             tensor(excitation).flatten(1)), dim=1).clamp(0., 1.)
        self.force = torch.zeros_like(tensor(force))
        self.force[1:] = tensor(force[:-1])
        teacher = self.teacher = BalanceTeacher(rig, m, pairs, command, self.force)
        self.angles, self.rates = teacher.angle, teacher.speed
        self.targets = teacher.command(torch.arange(self.ticks, device=device), self.angles, self.rates,
                                       teacher.position, teacher.velocity, tensor(m.quats[:-1, 0]),
                                       tensor(m.spin[:-1, 0]), teacher.feet)
        self.previous = torch.zeros_like(self.targets)
        self.previous[1:] = self.targets[:-1]
        self.reference = torch.cat((self.angles[:1], self.angles[:-1]))
        # Recreate the activation history after co-contraction and clearance
        # corrections, so a segment can start anywhere in the walk.
        drive = self.targets[:, self.joints:].reshape(self.ticks, self.joints, 2)
        self.active = torch.zeros_like(drive)
        alpha = 1. - (1. - pairs.alpha)**INNER
        for i in range(self.ticks - 1):
            self.active[i + 1] = torch.lerp(self.active[i], drive[i], alpha)
        _, _, self.pull = pairs.contraction(self.reference, self.active, self.reference,
                                             torch.cat((self.rates[:1], self.rates[:-1])))
        self.readings = sensors(tensor(m.quats[:-1, 0]), tensor(m.vel[:-1, 0]),
                                tensor(m.spin[:-1, 0]), self.angles, self.rates, self.force,
                                self.reference, self.active, self.pull)
        if not torch.isfinite(self.readings).all() or not torch.isfinite(self.targets).all():
            raise ValueError("Non-finite IK walk")

    def window(self, starts, length):
        if length < 1 or starts.min() < 0 or starts.max() + length > self.ticks:
            raise ValueError("Window outside the solved walk")
        indices = starts + torch.arange(length, device=starts.device)[:, None]
        return self.readings[indices], self.previous[starts], self.targets[indices]


class WalkWorld(Simulator):
    """Noise-free AVBD lanes. Each reset restores the IK motion and muscle history."""

    @torch.no_grad()
    def teacher_command(self, plan, tick):
        return plan.teacher.command(tick, *self.joint.unbind(-1), self.poses[:, 0, :3],
                                    self.vel[:, 0], self.poses[:, 0, 3:], self.ang,
                                    self.poses[:, self.feet, :3].mean(2))

    def begin(self, plan, starts, velocity_offset=None):
        frames = starts.cpu().numpy()
        body = plan.motion.states(frames)
        if velocity_offset is not None:
            body[2][:, :, :2] += velocity_offset[:, None].numpy()
        self.reset(np.arange(self.n), np.full(self.n, WALK), np.zeros(self.n),
                   body_start=body)
        self.joint = torch.stack((plan.angles[starts], plan.rates[starts]), -1)
        self.reference = plan.reference[starts]
        self.active = plan.active[starts]
        return sensors(self.poses[:, 0, 3:], self.vel[:, 0], self.ang,
                       *self.joint.unbind(-1), plan.force[starts], self.reference,
                       self.active, plan.pull[starts])

    def advance(self, command, _tick=None):
        """Apply one 60 Hz control interval. Keep the muscle filter in the graph.

        The AVBD solver returns measured poses, joint speeds and contact forces.
        Its discrete contact decisions are outside the autograd graph.
        """
        p = self.pairs
        goal, drive = command.split((self.j, 2 * self.j), dim=1)
        goal = p.lo + .015 + goal * (p.hi - p.lo - .03)
        change = (goal - self.reference) * p.filter
        self.reference = self.reference + change.clamp(-p.rate * DT, p.rate * DT)
        before = self.poses
        force = 0.
        invalid = self.bad.clone()
        for _ in range(INNER):
            self.active = torch.lerp(self.active, drive.view(self.n, self.j, 2), p.alpha)
            torque, _, pull = p.contraction(self.reference, self.active, *self.joint.unbind(-1))
            self._physics(torque.detach())
            invalid |= self.bad
            force = force + self.force
        self.bad = invalid
        self.force = force / INNER
        self._update_motion(before)
        return sensors(self.poses[:, 0, 3:], self.vel[:, 0], self.ang,
                       *self.joint.unbind(-1), self.force[:, :self.rig.human],
                       self.reference, self.active, pull)

    def fallen(self):
        """Use the physical walking cutoffs in the live preview."""
        self._sensors()
        return self.task.failed(self.state)
