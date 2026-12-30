"""Closed-loop imitation loss for a batch of independent walker trajectories."""

from typing import NamedTuple

import torch
from torch import Tensor
from torch.nn import functional as F

from .model import DT, SUBSTEPS
from .nn import _WEIGHT


IMPULSE_TICKS = 5
CHANGE_WEIGHT = 2.
IMPULSE_WEIGHT = .05


class LossTerms(NamedTuple):
    """Weighted contributions, in the same units as the total drawn in the UI."""

    activation: Tensor
    change: Tensor
    impulse: Tensor

    @property
    def total(self) -> Tensor:
        return self.activation + self.change + self.impulse


def forward_impulse(pads: Tensor) -> Tensor:
    """Signed N s over every overlapping five-tick interval, per batch lane."""
    # Hotfish reports (substep, pad, batch, XYZ). Forward is negative world Y.
    force = -pads[..., 1].sum(dim=1)
    per_tick = force.unflatten(0, (-1, SUBSTEPS)).sum(dim=1) * (DT / SUBSTEPS)
    return per_tick.unfold(0, IMPULSE_TICKS, 1).sum(dim=-1)


@torch.no_grad()
def teacher_impulse(rollout, state: tuple[Tensor, ...], targets: Tensor) -> Tensor:
    """Replay the labels with the same solver and starting state as the policy."""
    actions = targets.transpose(1, 2).repeat_interleave(SUBSTEPS, dim=0).contiguous()
    _, readings = rollout(state, actions)
    return forward_impulse(readings[2])


def imitation_loss(predictions: Tensor, targets: Tensor, pads: Tensor, reference: Tensor) -> LossTerms:
    """Match pulls, their first differences per tick and short forward impulses."""
    # Use the impulse of one body weight over the interval as the unit.
    scale = _WEIGHT * (DT * IMPULSE_TICKS)
    return LossTerms(
        F.mse_loss(predictions, targets),
        CHANGE_WEIGHT * F.mse_loss(predictions.diff(dim=0), targets.diff(dim=0)),
        IMPULSE_WEIGHT * F.mse_loss(forward_impulse(pads) / scale, reference / scale),
    )
