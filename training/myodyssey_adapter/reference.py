"""Sample Miranda's bootstrap motion in MyoFullBody coordinates at physical times."""

import numpy as np
import torch
from myodyssey.learning.task import TrackingTask

if __package__ == "myodyssey_adapter":
    from miranda_motor.clips import labels
    from miranda_motor.gait import gait_root, _smooth
    from miranda_motor.tasks import CROUCH, WALK, RUN
else:
    from ..miranda_motor.clips import labels
    from ..miranda_motor.gait import gait_root, _smooth
    from ..miranda_motor.tasks import CROUCH, WALK, RUN


class ReferenceTask(TrackingTask):
    def prepare(self, env, mapping, skill, level):
        phase, commands = labels(env.rig, skill, level)
        angles = commands[:, :env.j].float() * env.pairs.span.cpu()
        q = mapping.angles(angles)
        t = np.arange(len(q)) * env.dt
        delta = np.zeros((len(t), 3))
        if skill in (WALK, RUN):
            delta = gait_root(t, np.full_like(t, level), skill == RUN)
        elif skill == CROUCH:
            p = phase.numpy()
            delta[:, 2] = -(0.08 + 0.28 * level) * _smooth((p - 0.08)/0.28) * _smooth((0.88-p)/0.24)
        root = mapping.vector(torch.from_numpy(delta).float()) * mapping.scale
        root[:, 2] += mapping.height
        self.joint_reference = self.kinematics.expand(q)
        self.positions = self.kinematics.forward(root, mapping.base.expand(len(q), -1),
                                                  self.joint_reference)["xpos"][:, self.tracked]
        self.frame_dt = env.dt

    def sample(self, table, t):
        x = (t / self.frame_dt).clamp(0, len(table) - 1)
        i = x.long()
        w = (x - i).view(-1, *([1] * (table.ndim - 1)))
        return table[i].lerp(table[(i + 1).clamp_max(len(table) - 1)], w)

    def reference(self, clip, t, offset):
        q = self.sample(self.joint_reference, t)
        horizon = self.config.velocity_horizon
        return dict(pos=self.sample(self.positions, t) + offset[:, None], joint_pos=q,
                    joint_vel=(self.sample(self.joint_reference, t + horizon) - q) / horizon)
