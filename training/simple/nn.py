"""Feed-forward muscle policy for the simple walker."""

import torch
from torch import Tensor, nn

from .model import (
    MUSCLE_COUNT, SUBSTEPS, SimpleWalker, _MAX_FORCE, _SEGMENT_MASS, _TORSO_MASS,
)
from .sensors import GRAVITY, PADS


REST, WALK, RUN = 0., .5, 1.
_JOINTS = len(_MAX_FORCE)
_WEIGHT = -GRAVITY[2] * (_TORSO_MASS + _JOINTS * _SEGMENT_MASS)
N_OBS = 1 + MUSCLE_COUNT + _JOINTS + MUSCLE_COUNT + 3*len(PADS) + 3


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


def live_observation(walker: SimpleWalker, command: float) -> Tensor:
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
    """Map (..., 56) raw observations to (..., 16) opposing pulls in [0, 1]."""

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
            nn.Linear(N_OBS, 1024), nn.SiLU(),
            nn.Linear(1024, 1024), nn.SiLU(),
            SwiGLU(1024),
            nn.Linear(1024, 256), nn.SiLU(),
            nn.Linear(256, MUSCLE_COUNT), nn.Sigmoid(),
        )

    def forward(self, obs: Tensor) -> Tensor:
        return self.network(obs / self.scale)
