"""Reproducible batches of physically connected recovery starts."""

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from .ik import Gait, RestPose, _initial_state, inverse_kinematics, solve_gait, solve_rest
from .model import _HIP_LIMITS, _HIP_REST, _HIPS, _KNEE_REST, _LOWER, _TORSO


_KINDS = ("near_rest", "crouch", "single", "diagonal", "moving", "gait")


@dataclass(frozen=True)
class StartRanges:
    """Synthetic starts only. Distances in m, speed in m/s and tilt in radians."""

    crouch: tuple[float, float] = (.08, .19)
    lift: tuple[float, float] = (.05, .30)
    speed: tuple[float, float] = (.10, .55)
    shallow_drop: float = .04
    foot_shift: float = .07
    tilt: float = np.deg2rad(2.)

    def __post_init__(self):
        for low, high in (self.crouch, self.lift, self.speed):
            if not 0 < low <= high < np.inf:
                raise ValueError("Expected positive finite ranges in increasing order")
        if not (0 <= self.shallow_drop < np.inf and 0 <= self.foot_shift < np.inf
                and 0 <= self.tilt < np.pi/2):
            raise ValueError("Use nonnegative finite bounds and tilt below 90 degrees")


@dataclass
class StartBatch:
    """State arrays in Hotfish order, with matching metadata for each batch lane."""

    state: tuple[np.ndarray, ...]
    kind: np.ndarray
    lifts: np.ndarray  # (batch, 4) pad-edge clearances in FL, FR, BL, BR order
    gait_tick: np.ndarray  # -1 for synthetic poses


def _pose(height, shifts, lifts, pitch, roll, speed):
    vertical = np.array([-np.sin(roll), np.cos(roll)*np.sin(pitch), np.cos(roll)*np.cos(pitch)])
    if height <= abs(vertical) @ np.asarray(_TORSO.size) / 2 or np.any(lifts >= height):
        raise ValueError("The torso must clear the floor and the requested pad lifts")
    # Solve in the sagittal plane before rolling the whole walker. The
    # downhill edge of a rolled pad is lower than its centre by half-width
    # times sin(roll). Include that difference in the ground constraint.
    x, y = np.asarray(_HIPS).T
    z = (lifts - height + x*np.sin(roll) + _LOWER.size[0]/2*abs(np.sin(roll))) / np.cos(roll)
    q = inverse_kinematics(np.stack([shifts, z - y*np.sin(pitch)], axis=1))
    hip = q[:, 0] - pitch
    shin = q.sum(axis=1) + _HIP_REST + _KNEE_REST
    if ((hip < _HIP_LIMITS[0]) | (hip > _HIP_LIMITS[1]) | (shin >= np.pi/2)).any():
        raise ValueError("The tilted pose exceeds the hip range or tips a pad past vertical")

    # The IK angles are already expressed in the unrolled world frame.
    # Pitch moves the hip anchors, then roll rotates all nine bodies about
    # the torso. A common sliding velocity along Y is unchanged by roll.
    state = _initial_state(q.reshape(1, -1), height, speed)
    pos, quat = state[:2]
    pos[1:-1, 0, 1] += np.repeat(y*(np.cos(pitch)-1), 2)
    pos[1:-1, 0, 2] += np.repeat(y*np.sin(pitch), 2)
    quat[0, 0] = Rotation.from_euler("x", pitch).as_quat()
    rotation = Rotation.from_euler("y", roll)
    pos[1:-1, 0] = pos[0, 0] + rotation.apply(pos[1:-1, 0] - pos[0, 0])
    quat[:-1, 0] = (rotation * Rotation.from_quat(quat[:-1, 0])).as_quat()
    return state


def sample_starts(batch_size: int, *, seed: int | np.random.Generator,
                  mix: Mapping[str, float] | None = None, ranges: StartRanges = StartRanges(),
                  target: RestPose | None = None, gait: Gait | None = None) -> StartBatch:
    """Sample a shuffled, stratified batch for RecoveryOptimizer.solve(batch.state).

    Use a seed for repeatable batches or pass a Generator for a stream.
    Mix weights are relative. Omitted categories have zero weight when a
    mix is supplied. The default gives each category equal weight.
    """
    if batch_size < 1:
        raise ValueError("Expected a positive batch size")
    if mix is None:
        mix = dict.fromkeys(_KINDS, 1.)
    if set(mix).difference(_KINDS):
        raise ValueError(f"Choose start kinds from {_KINDS}")
    weights = np.array([mix.get(k, 0.) for k in _KINDS], dtype=float)
    if (weights < 0).any() or not 0 < weights.sum() < np.inf:
        raise ValueError("Use finite nonnegative weights with a positive total")
    rng = np.random.default_rng(seed)
    # Systematic sampling keeps every count within one of its quota, even
    # for small batches. Shuffle within each kind separately below.
    cuts = np.cumsum(weights) / weights.sum()
    slots = (np.arange(batch_size) + rng.random()) / batch_size
    kinds = np.array(_KINDS)[np.searchsorted(cuts, slots, side="right")]
    rng.shuffle(kinds)
    lifts = np.zeros((batch_size, len(_HIPS)))
    ticks = np.full(batch_size, -1, dtype=int)
    rest = target if target is not None else solve_rest()

    def balanced(kind, choices):
        indices = np.flatnonzero(kinds == kind)
        rng.shuffle(indices)
        for j, index in enumerate(indices):
            yield index, choices[j % len(choices)]

    for i, leg in balanced("single", rng.permutation(4)):
        lifts[i, leg] = rng.uniform(*ranges.lift)
    for i, pair in balanced("diagonal", rng.permutation([[0, 3], [1, 2]])):
        lifts[i, pair] = rng.uniform(*ranges.lift, size=2)
    speeds = np.zeros(batch_size)
    for i, sign in balanced("moving", rng.permutation([-1, 1])):
        speeds[i] = sign*rng.uniform(*ranges.speed)
    walking = np.flatnonzero(kinds == "gait")
    if len(walking):
        gait = gait if gait is not None else solve_gait()
        phases = (np.arange(len(walking)) + rng.random()) / len(walking)
        ticks[walking] = rng.permutation((phases * len(gait.angles)).astype(int))
        clearance = gait.height + gait.feet[ticks[walking], :, 1]
        lifts[walking] = np.where(clearance > 1e-9, clearance, 0.)

    states = []
    for i, kind in enumerate(kinds):
        if kind == "gait":
            assert gait is not None
            states.append(gait.initial_state(int(ticks[i])))
            continue
        drop = rng.uniform(*ranges.crouch) if kind == "crouch" else rng.uniform(0., ranges.shallow_drop)
        shifts = rest.offset + rng.uniform(-ranges.foot_shift, ranges.foot_shift, len(_HIPS))
        pitch, roll = rng.uniform(-ranges.tilt, ranges.tilt, 2)
        states.append(_pose(rest.height - drop, shifts, lifts[i], pitch, roll, speeds[i]))
    state = tuple(np.concatenate(field, axis=1) for field in zip(*states, strict=True))
    return StartBatch(state, kinds, lifts, ticks)
