"""Optimize a finite sequence of muscle pulls to recover a standing pose."""

from dataclasses import dataclass
from threading import Event

import torch
from torch import Tensor
from torch.nn import functional as F
from hotfish import direct

from .ik import RestPose, solve_rest
from .model import (
    DT, MUSCLE_COUNT, SUBSTEPS, _FLOOR, _FLOOR_POSITION, _HIP_REST, _KNEE_REST,
    _MAX_FORCE, _MOMENT_ARM, _PRESTRETCH, _SEGMENT_MASS, _TORSO_MASS,
    build_model, compile_rollout, pair_power,
)
from .sensors import GRAVITY, PADS


_FLOOR_Z = _FLOOR_POSITION[2] + _FLOOR.size[2]/2
_PAD_LOAD = -GRAVITY[2] * (_TORSO_MASS + len(_MAX_FORCE)*_SEGMENT_MASS) / len(PADS)


@dataclass
class Recovery:
    """Independent plans per batch lane, including a final standing hold."""

    activations: Tensor  # (ticks, batch, 16)
    baseline_loss: Tensor
    loss: Tensor
    energy_j: Tensor
    angle_rms: Tensor
    speed_rms: Tensor
    spin_rms: Tensor
    tilt_rms: Tensor
    pad_loads: Tensor


def _initial_angles(orientation: Tensor) -> Tensor:
    """Extract the relative X hinge twists from the initial XYZW body poses."""
    parent = orientation[[0, 1, 0, 3, 0, 5, 0, 7]]
    child = orientation[1:9]
    x, y, z, w = parent.unbind(-1)
    i, j, k, r = child.unbind(-1)
    twist = 2*torch.atan2(w*i - x*r - y*k + z*j, (parent*child).sum(-1))
    relative = twist.T - twist.new_tensor([_HIP_REST, _KNEE_REST] * len(PADS))
    return torch.atan2(relative.sin(), relative.cos())


class RecoveryOptimizer:
    """Reuse a compiled differentiable Hotfish world across recovery solves."""

    def __init__(self, device: direct.ResourceGroup, batch_size: int = 1,
                 *, target: RestPose | None = None, ticks: int = 72, hold: int = 36):
        if batch_size < 1 or ticks < 6 or hold < 1:
            raise ValueError("Use a positive batch, at least six recovery ticks and a standing hold")
        self.target = target if target is not None else solve_rest()
        self.ticks, self.hold = ticks, hold
        self.batch_size = batch_size
        model = build_model()
        self.bodies = len(model.rigid_rest_poses)
        self.rollout = compile_rollout(device, model, batch_size, include_motion=True).as_torch()

    def _seed(self, state, standing: Tensor, goal: Tensor) -> Tensor:
        # A sudden extension can launch a crouched walker. Shift the spring
        # balance points toward the measured bend, then ease back to standing.
        height = state[0][0, :, 2] - _FLOOR_Z
        crouch = ((self.target.height - height)/.15).clamp(0., 1.)
        delta = _initial_angles(state[1]) - goal
        total = standing.view(-1, 2).sum(-1)
        shift = .5 * total * delta * (_MOMENT_ARM / _PRESTRETCH)
        bias = torch.stack((shift, -shift), dim=-1).flatten(1)
        u = torch.arange(1, self.ticks+1, device=standing.device) / self.ticks
        return (standing + (1-u.square()*(3-2*u))[:, None, None]
                * crouch[:, None] * bias).clamp(0., 1.)

    def _evaluate(self, state, actions: Tensor, goal: Tensor, previous: Tensor | None,
                  has_previous: Tensor | None):
        inputs = actions.transpose(1, 2).repeat_interleave(SUBSTEPS, dim=0).contiguous()
        _, readings = self.rollout(state, inputs)
        q, tensions, pads, _, _, _, dq, pos, rot, vel, spin = readings
        # All trajectory errors below are (physics steps, batch). Keep
        # horizontal position and heading free so the body can brake in place.
        angle = (q.transpose(1, 2) - goal).square().mean(-1)
        height = (pos[..., 2] - _FLOOR_Z - self.target.height).square()
        tilt = 4*rot[..., :2].square().sum(-1)  # squared chord from upright
        speed = vel.square().sum(-1)
        rotation = spin.square().sum(-1)
        motion = speed + .25*rotation + .01*dq.square().mean(1)
        posture = 20*angle + 10*height + 4*tilt
        # Evaluate a whole interval under constant IK pulls. This penalizes
        # passing through the target with residual momentum or feet in flight.
        tail = slice(-self.hold*SUBSTEPS, None)
        load = pads[tail, :, :, 2].mean(0).T
        balance = (load/_PAD_LOAD - 1).square().mean(1)
        capacity = inputs.new_tensor(_MAX_FORCE)[:, None]
        power = pair_power(inputs[:, ::2], inputs[:, 1::2], tensions[:, ::2],
                           tensions[:, 1::2], dq, capacity)
        energy = power.sum((0, 1)) * (DT/SUBSTEPS)
        slew = actions.diff(dim=0).square().sum(0).mean(-1)
        if previous is not None:
            initial_change = (actions[0] - previous).square().mean(-1)
            slew = slew + (initial_change if has_previous is None else initial_change * has_previous)
        loss = ((posture + .1*motion).mean(0) + (3*posture + motion)[tail].mean(0)
                + .1*balance + .1*slew + .0001*energy)
        # Report the actual inclination in radians. Use the smooth chord
        # distance above for the loss to avoid singular gradients at upright.
        inclination = 2 * torch.asin(rot[..., :2].norm(dim=-1).clamp_max(1.))
        rms = tuple(t[tail].mean(0).sqrt() for t in (angle, speed, rotation, inclination.square()))
        return loss, energy, *rms, load

    @torch.enable_grad()
    def solve(self, initial, *, previous=None, has_previous=None, iterations: int = 10,
              stop: Event | None = None) -> Recovery:
        """Optimize from a Hotfish state without mutating it or resetting any bodies.

        Supply (position, orientation, velocity, spin) in rollout order and
        optionally the preceding pulls (batch, 16). For mixed batches,
        has_previous marks lanes continuing a walk. Each lane keeps its best
        trajectory, including the immediate standing command as a fallback.
        """
        state = tuple(torch.as_tensor(x, dtype=torch.float32).detach().contiguous() for x in initial)
        n = self.batch_size
        if iterations < 0 or len(state) != 4 or any(
            x.shape != (self.bodies, n, dim) or not x.isfinite().all()
            for x, dim in zip(state, (3, 4, 3, 3))
        ):
            raise ValueError("Expected nonnegative iterations and a finite Hotfish state for this batch")
        standing = state[0].new_tensor(self.target.activations)
        goal = state[0].new_tensor(self.target.angles)
        if previous is not None:
            previous = torch.as_tensor(previous, device=goal.device, dtype=goal.dtype).detach()
            if n == 1 and previous.shape == (MUSCLE_COUNT,):
                previous = previous[None]
            if previous.shape != (n, MUSCLE_COUNT) or not ((previous >= 0) & (previous <= 1)).all():
                raise ValueError("Expected previous activations in [0, 1] with shape (batch, 16)")
        if has_previous is not None:
            has_previous = torch.as_tensor(has_previous, device=goal.device, dtype=torch.bool)
            if previous is None or has_previous.shape != (n,):
                raise ValueError("Expected previous pulls and a history mask of shape (batch,)")
        best = standing.expand(self.ticks+self.hold, n, -1).clone()
        metrics = self._evaluate(state, best, goal, previous, has_previous)
        baseline = metrics[0]
        seed = self._seed(state, standing, goal)
        # Optimize one knot per 50 ms, interpolating to control rate with
        # the last knot fixed at zero correction to the standing solution.
        knots = standing.new_zeros(n, MUSCLE_COUNT, self.ticks//6, requires_grad=True)
        optimizer = torch.optim.Adam([knots], lr=.004)
        for step in range(iterations+1):
            if stop is not None and stop.is_set():
                break
            correction = F.interpolate(F.pad(knots, (0, 1)), self.ticks+1,
                                       mode="linear", align_corners=True)
            active = (seed + correction[..., :-1].permute(2, 0, 1)).clamp(0., 1.)
            actions = torch.cat((active, standing.expand(self.hold, n, -1)))
            candidate = self._evaluate(state, actions, goal, previous, has_previous)
            loss = candidate[0]
            with torch.no_grad():
                better = loss.isfinite() & ((loss < metrics[0]) | ~metrics[0].isfinite())
                best[:, better] = actions[:, better]
                metrics = tuple(torch.where(better[:, None] if new.ndim == 2 else better, new, old)
                                for new, old in zip(candidate, metrics, strict=True))
            if step == iterations:
                break
            optimizer.zero_grad()
            loss.sum().backward()
            # A hard impact in one lane must not rescale another lane's step.
            grad = knots.grad
            assert grad is not None
            grad.nan_to_num_(0., 0., 0.)
            grad.div_(grad.norm(dim=(1, 2), keepdim=True).clamp_min(1e-8))
            optimizer.param_groups[0]["lr"] = .004 * (1 - step/iterations)
            optimizer.step()
        if not metrics[0].isfinite().all():
            raise RuntimeError("No finite recovery trajectory for one or more initial states")
        return Recovery(best, baseline, *metrics)
