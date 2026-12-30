"""Recurrent muscle policy for the simple walker."""

import torch
from torch import Tensor, nn

from .model import (
    MUSCLE_COUNT, SUBSTEPS, WalkerSimulation, _MAX_FORCE, _SEGMENT_MASS, _TORSO_MASS,
)
from .sensors import GRAVITY, PADS


REST, WALK, RUN = 0., .5, 1.
_JOINTS = len(_MAX_FORCE)
_WEIGHT = -GRAVITY[2] * (_TORSO_MASS + _JOINTS * _SEGMENT_MASS)
N_OBS = 1 + MUSCLE_COUNT + _JOINTS + MUSCLE_COUNT + 3*len(PADS) + 3
MEMORY = 12
UNROLL = 25


def observation(
    command: float | Tensor, tensions: Tensor, angles: Tensor, previous: Tensor,
    pad_forces: Tensor, gravity: Tensor,
) -> Tensor:
    """Pack raw readings with arbitrary leading batch dimensions.

    Tensions and previous pulls use the 16 motor inputs' order. Angles
    are eight relative hinge displacements. Pad forces end in (4, 3).
    """
    drive = torch.as_tensor(command, device=angles.device, dtype=angles.dtype)
    if drive.ndim == angles.ndim:
        drive = drive.squeeze(-1)
    drive = drive.expand(angles.shape[:-1]).unsqueeze(-1)
    return torch.cat((drive, tensions, angles, previous, pad_forces.flatten(-2), gravity), dim=-1)


def live_observation(walker: WalkerSimulation, command: float) -> Tensor:
    """Read the last completed control interval as a single CPU observation."""
    return observation(
        command,
        torch.tensor(walker.spring_forces, dtype=torch.float32),
        torch.tensor([q for q, _ in walker.joint_state()], dtype=torch.float32),
        torch.tensor(walker.previous_activations, dtype=torch.float32),
        torch.as_tensor(walker.sensors.pad_forces, dtype=torch.float32),
        torch.as_tensor(walker.sensors.apparent_gravity, dtype=torch.float32),
    )


def rollout_observations(
    command: float | Tensor, activations: Tensor, readings: tuple[Tensor, ...],
) -> Tensor:
    """Build (ticks, batch, 56) inputs for the *next* actions, retaining gradients.

    Pass the same (substeps, 16, batch) inputs supplied to the Hotfish
    rollout and its returned observations. Match SimpleWalker.step by
    taking the last angles and tensions and averaging the sensor samples.
    """
    angles, tensions, pads, _, gravity, _ = readings
    last = slice(SUBSTEPS - 1, None, SUBSTEPS)
    return observation(
        command,
        tensions[last].transpose(1, 2),
        angles[last].transpose(1, 2),
        activations[last].transpose(1, 2).clamp(0., 1.),
        pads.unflatten(0, (-1, SUBSTEPS)).mean(1).transpose(1, 2),
        gravity.unflatten(0, (-1, SUBSTEPS)).mean(1),
    )


class SwiGLU(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.project = nn.Linear(width, 2*width)

    def forward(self, x: Tensor) -> Tensor:
        gate, value = self.project(x).chunk(2, dim=-1)
        return nn.functional.silu(gate) * value


class WalkerPolicy(nn.Module):
    """One shared control tick with explicit, per-walker memory."""

    scale: Tensor

    def __init__(self):
        super().__init__()
        # Scale physical units without clipping impacts or changing the
        # command, relative angles (rad) or previous muscle activations.
        capacities = [force for force in _MAX_FORCE for _ in range(2)]
        self.register_buffer("scale", torch.tensor([
            1., *capacities, *([1.] * (_JOINTS + MUSCLE_COUNT)),
            *([_WEIGHT] * (3*len(PADS))), *([-GRAVITY[2]] * 3),
        ]))
        self.network = nn.Sequential(
            nn.Linear(N_OBS + MEMORY, 1024), nn.SiLU(),
            nn.Linear(1024, 1024), nn.SiLU(),
            SwiGLU(1024),
            nn.Linear(1024, 256), nn.SiLU(),
            nn.Linear(256, MUSCLE_COUNT + MEMORY),
        )
        # Give the feedback a direct path through time. Start with a range
        # of retention times and let each neuron learn its own update rate.
        self.update_logits = nn.Parameter(torch.linspace(-3., -1., MEMORY))
        # Keep the two branches of the multiplicative gate active at startup.
        for layer in self.network[:-1].modules():
            if isinstance(layer, nn.Linear):
                nn.init.kaiming_normal_(layer.weight)

    def forward(self, obs: Tensor, memory: Tensor | None = None) -> tuple[Tensor, Tensor]:
        """Return the 16 muscle pulls and the 12 values to carry into the next tick."""
        if memory is None:
            memory = obs.new_zeros((*obs.shape[:-1], MEMORY))
        outputs = self.network(torch.cat((obs / self.scale, memory), dim=-1))
        muscles, feedback = outputs.split((MUSCLE_COUNT, MEMORY), dim=-1)
        next_memory = torch.lerp(memory, feedback.tanh(), self.update_logits.sigmoid())
        return muscles.sigmoid(), next_memory

    def unroll(self, obs: Tensor, state: tuple[Tensor, ...], rollout,
               ticks: int = UNROLL) -> tuple[Tensor, Tensor]:
        """Return tick activations and (substep, pad, batch, XYZ) ground reactions."""
        command = obs[:, 0]  # Each window lies inside a single walk or recovery.
        memory = None
        predictions, contacts = [], []
        for tick in range(ticks):
            pulls, memory = self(obs, memory)
            predictions.append(pulls)
            # The last action also contributes to the ground impulse.
            actions = pulls.T.unsqueeze(0).expand(SUBSTEPS, -1, -1).contiguous()
            state, readings = rollout(state, actions)
            contacts.append(readings[2])
            if tick + 1 < ticks:
                obs = rollout_observations(command, actions, readings)[0]
        return torch.stack(predictions), torch.cat(contacts)
