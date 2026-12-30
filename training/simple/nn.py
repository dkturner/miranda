"""Recurrent muscle policy for the simple walker."""

import torch
from torch import Tensor, nn

from .ik import GAIT_TICKS
from .model import (
    MUSCLE_COUNT, SUBSTEPS, WalkerSimulation, _MAX_FORCE, _SEGMENT_MASS, _TORSO_MASS,
)
from .sensors import GRAVITY, PADS


REST, WALK, RUN = 0., .5, 1.
_JOINTS = len(_MAX_FORCE)
_WEIGHT = -GRAVITY[2] * (_TORSO_MASS + _JOINTS * _SEGMENT_MASS)
_SENSORS = 1 + MUSCLE_COUNT + _JOINTS + MUSCLE_COUNT + 3*len(PADS) + 3
N_OBS = _SENSORS + 1  # Store one gait tick and expand it only at the policy input.
MEMORY = 12
UNROLL = 25
_PREVIOUS = slice(25, 41)  # Previous muscle activations in the observation.


def observation(
    command: float | Tensor, tensions: Tensor, angles: Tensor, previous: Tensor,
    pad_forces: Tensor, gravity: Tensor, tick: int | Tensor = 0,
) -> Tensor:
    """Pack raw readings with arbitrary leading batch dimensions.

    Tensions and previous pulls use the 16 motor inputs' order. Angles
    are eight relative hinge displacements. Pad forces end in (4, 3).
    """
    drive = torch.as_tensor(command, device=angles.device, dtype=angles.dtype)
    if drive.ndim == angles.ndim:
        drive = drive.squeeze(-1)
    drive = drive.expand(angles.shape[:-1]).unsqueeze(-1)
    phase = torch.as_tensor(tick, device=angles.device, dtype=angles.dtype)
    phase = phase.expand(angles.shape[:-1]).unsqueeze(-1)
    return torch.cat((drive, tensions, angles, previous, pad_forces.flatten(-2), gravity, phase), dim=-1)


def live_observation(walker: WalkerSimulation, command: float, tick: int = 0) -> Tensor:
    """Read the last completed control interval as a single CPU observation."""
    return observation(
        command,
        torch.tensor(walker.spring_forces, dtype=torch.float32),
        torch.tensor([q for q, _ in walker.joint_state()], dtype=torch.float32),
        torch.tensor(walker.previous_activations, dtype=torch.float32),
        torch.as_tensor(walker.sensors.pad_forces, dtype=torch.float32),
        torch.as_tensor(walker.sensors.apparent_gravity, dtype=torch.float32),
        tick,
    )


def rollout_observations(
    command: float | Tensor, activations: Tensor, readings: tuple[Tensor, ...],
    *, start_tick: int | Tensor = 0,
) -> Tensor:
    """Build inputs for the next actions, advancing from the first action's tick.

    Pass the same (substeps, 16, batch) inputs supplied to the Hotfish
    rollout and its returned observations. Match SimpleWalker.step by
    taking the last angles and tensions and averaging the sensor samples.
    """
    angles, tensions, pads, _, gravity, _ = readings
    last = slice(SUBSTEPS - 1, None, SUBSTEPS)
    ticks = activations.shape[0] // SUBSTEPS
    next_tick = start_tick + 1
    if ticks > 1:
        next_tick = next_tick + torch.arange(ticks, device=angles.device)[:, None]
    return observation(
        command,
        tensions[last].transpose(1, 2),
        angles[last].transpose(1, 2),
        activations[last].transpose(1, 2).clamp(0., 1.),
        pads.unflatten(0, (-1, SUBSTEPS)).mean(1).transpose(1, 2),
        gravity.unflatten(0, (-1, SUBSTEPS)).mean(1),
        next_tick,
    )


class SwiGLU(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.project = nn.Linear(width, 2*width)

    def forward(self, x: Tensor) -> Tensor:
        gate, value = self.project(x).chunk(2, dim=-1)
        return nn.functional.silu(gate) * value


class ResidualSwish(nn.Module):
    """Start near identity while learning a nonlinear correction to the gated features."""

    def __init__(self, width: int):
        super().__init__()
        self.project = nn.Linear(width, width)
        nn.init.normal_(self.project.weight, std=.001 / width**.5)
        nn.init.zeros_(self.project.bias)

    def forward(self, x: Tensor) -> Tensor:
        return x + self.project(nn.functional.silu(x))


class WalkerPolicy(nn.Module):
    """One shared control tick with explicit, per-walker memory."""

    scale: Tensor
    clock: Tensor

    def __init__(self, gait_ticks: int = GAIT_TICKS):
        super().__init__()
        # Scale physical units without clipping impacts or changing the
        # command, relative angles (rad) or previous muscle activations.
        capacities = [force for force in _MAX_FORCE for _ in range(2)]
        self.register_buffer("scale", torch.tensor([
            1., *capacities, *([1.] * (_JOINTS + MUSCLE_COUNT)),
            *([_WEIGHT] * (3*len(PADS))), *([-GRAVITY[2]] * 3),
        ]))
        # Smooth phase across the stride boundary. Shorter periods distinguish
        # adjacent ticks around the brief push-off and knee release.
        angle = torch.arange(gait_ticks)[:, None] * (2 * torch.pi / gait_ticks)
        # Keep the original twelve columns together for checkpoint upgrades.
        # The odd harmonics change sign between the two diagonal half-strides.
        base = angle * torch.tensor([1, 2, 4, 8, 16, 32])
        odd = angle * torch.tensor([3, 5, 7, 9])
        self.register_buffer("clock", torch.cat((base.sin(), base.cos(), odd.sin(), odd.cos()), dim=1))
        residual = ResidualSwish(1024)
        self.network = nn.Sequential(
            nn.Linear(_SENSORS + self.clock.shape[1] + MEMORY, 1024), nn.SiLU(),
            nn.Linear(1024, 1024), nn.SiLU(),
            SwiGLU(1024),
            residual,
            nn.Linear(1024, 256), nn.SiLU(),
            nn.Linear(256, MUSCLE_COUNT + MEMORY),
        )
        # Give the feedback a direct path through time. Start with a range
        # of retention times and let each neuron learn its own update rate.
        self.update_logits = nn.Parameter(torch.linspace(-3., -1., MEMORY))
        # Keep the two branches of the multiplicative gate active at startup.
        for layer in self.network[:-1].modules():
            if isinstance(layer, nn.Linear) and layer is not residual.project:
                nn.init.kaiming_normal_(layer.weight)

    def forward(self, obs: Tensor, memory: Tensor | None = None) -> tuple[Tensor, Tensor]:
        """Return the 16 muscle pulls and the 12 values to carry into the next tick."""
        if memory is None:
            memory = obs.new_zeros((*obs.shape[:-1], MEMORY))
        timing = self.clock[obs[..., -1].long() % len(self.clock)] * (obs[..., :1] != REST)
        outputs = self.network(torch.cat((obs[..., :-1] / self.scale, timing, memory), dim=-1))
        muscles, feedback = outputs.split((MUSCLE_COUNT, MEMORY), dim=-1)
        next_memory = torch.lerp(memory, feedback.tanh(), self.update_logits.sigmoid())
        return muscles.sigmoid(), next_memory

    def imitate_recording(self, observations: Tensor) -> Tensor:
        """Use recorded sensors, but feed back the policy's own pulls and memory."""
        previous = observations[0, ..., _PREVIOUS]
        memory = None
        predictions = []
        for obs in observations.unbind(0):
            inputs = torch.cat((obs[..., :_PREVIOUS.start], previous, obs[..., _PREVIOUS.stop:]), dim=-1)
            previous, memory = self(inputs, memory)
            predictions.append(previous)
        return torch.stack(predictions)

    def unroll(self, obs: Tensor, state: tuple[Tensor, ...], rollout, ticks: int = UNROLL,
               *, physics_grad_ticks: int | None = None) -> Tensor:
        """Predict (ticks, batch, 16) from one initial observation and rigid state."""
        command = obs[:, 0]  # Each window lies inside a single walk or recovery.
        memory = None
        predictions = []
        for tick in range(ticks):
            pulls, memory = self(obs, memory)
            predictions.append(pulls)
            if tick + 1 < ticks:
                # Hold the pulls for a control interval. Hotfish recomputes
                # tensions and torques at each substep, just like the preview.
                actions = pulls.T.unsqueeze(0).expand(SUBSTEPS, -1, -1).contiguous()
                state, readings = rollout(state, actions)
                obs = rollout_observations(command, actions, readings, start_tick=obs[:, -1])[0]
                if physics_grad_ticks is not None and (tick + 1) % physics_grad_ticks == 0:
                    # Repeated contacts can amplify gradients. Carry the exact
                    # state and inputs forward, keeping the memory graph intact.
                    state = tuple(field.detach() for field in state)
                    obs = obs.detach()
        return torch.stack(predictions)
