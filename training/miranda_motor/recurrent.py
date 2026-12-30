"""Miranda's recurrent gait policy and the conversion to physical muscle drives."""

import torch
from torch import nn

from .teacher import STEP_TICKS
from .world import rotate

if __package__ == "miranda_motor":
    from simple.nn import ResidualSwish, SwiGLU
else:
    from ..simple.nn import ResidualSwish, SwiGLU


MEMORY = 32
HARMONICS = (1, 2, 3, 4, 5, 6, 7, 8, 9, 16, 32)


def gait_clock(ticks):
    """Phase of the teacher's stride, plus progress through its launch and stop."""
    time = torch.arange(ticks)
    phase = time / (2 * STEP_TICKS)
    angles = 2 * torch.pi * phase[:, None] * torch.tensor(HARMONICS)
    # Distinguish the initial stance and the final weight transfer
    # from the same phase of an interior stride.
    progress = torch.pi * time[:, None] / ticks * torch.tensor([1, 2, 4, 8])
    angles = torch.cat((angles, progress), dim=1)
    return torch.cat((angles.sin(), angles.cos()), dim=1)


def sensors(orientation, velocity, spin, angles, rates, forces, reference, active, pull):
    """One row per lane, in pelvis coordinates, from the last completed tick."""
    inv = torch.cat((-orientation[:, :3], orientation[:, 3:]), dim=1)
    gravity = torch.zeros_like(velocity)
    gravity[:, 2] = -1.
    return torch.cat((
        rotate(inv, gravity), rotate(inv, velocity), rotate(inv, spin) * .2,
        angles, rates * .1, reference, active.flatten(1), pull.flatten(1),
        rotate(inv[:, None], forces).flatten(1) / 400.,
    ), dim=1).clamp(-5., 5.)


class GaitPolicy(nn.Module):
    """The only recurrent inputs are the last command and the policy's own memory."""

    def __init__(self, rig, ticks):
        super().__init__()
        joints = len(rig.joints)
        self.readings = 9 + 7 * joints + 3 * rig.human
        self.commands = 3 * joints
        self.register_buffer("clock", gait_clock(ticks))
        inputs = self.readings + self.commands + MEMORY + self.clock.shape[1]
        self.network = nn.Sequential(
            nn.Linear(inputs, 1024), nn.SiLU(),
            nn.Linear(1024, 1536), nn.SiLU(),
            SwiGLU(1536), ResidualSwish(1536),
            nn.Linear(1536, 512), nn.SiLU(),
            nn.Linear(512, self.commands + MEMORY),
        )
        self.update_logits = nn.Parameter(torch.linspace(-3., -1., MEMORY))
        # The minimum-excitation solution has many fully released muscles.
        with torch.no_grad():
            self.network[-1].bias[joints:self.commands].fill_(-3.)
        for layer in (self.network[0], self.network[2], self.network[4].project, self.network[6]):
            nn.init.kaiming_normal_(layer.weight)

    def forward(self, reading, tick, previous, memory=None):
        if memory is None:
            memory = reading.new_zeros((len(reading), MEMORY))
        clock = self.clock[tick].expand(len(reading), -1)
        # Keep transient contact spikes from overwhelming the phase cues.
        x = torch.cat((reading * .25, previous, memory, clock), dim=1)
        command, feedback = self.network(x).split((self.commands, MEMORY), dim=1)
        return command.sigmoid(), torch.lerp(memory, feedback.tanh(), self.update_logits.sigmoid())

    def unroll(self, reading, starts, previous, length, advance, stop=None):
        """Unroll shared weights, with no teacher actions after initialization."""
        memory = None
        predictions = []
        for t in range(length):
            if stop is not None and stop.is_set():
                return None
            previous, memory = self(reading, starts + t, previous, memory)
            predictions.append(previous)
            if t + 1 < length:
                reading = advance(previous, t)
        return torch.stack(predictions)
