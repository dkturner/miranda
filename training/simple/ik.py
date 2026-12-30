"""Standing and trotting IK, inverse dynamics and minimum-effort muscle recruitment."""

from dataclasses import dataclass
from math import atan2, hypot

import numpy as np
from hotfish import physics

from .model import (
    DT, SUBSTEPS, WalkerSimulation, _FLOOR, _FLOOR_POSITION, _FRICTION, _HIPS, _HIP_LIMITS, _HIP_REST,
    _HIP_TO_KNEE, _KNEE_LIMITS, _KNEE_REST, _LOWER_CENTER, _MAX_FORCE,
    _LOWER, _MOMENT_ARM, _SEGMENT_MASS, _TORSO_MASS, _UPPER, _UPPER_CENTER,
    _muscle_pair, _muscle_step, pair_power,
)
from .sensors import GRAVITY

GAIT_TICKS = 168

# On a flexed leg the forward edge of the pad touches the floor first.
_EDGE = _LOWER.size[1] / 2
_DISTAL = _LOWER.size[2]
_SHIN = hypot(_EDGE, _DISTAL)
_OFFSET = atan2(_EDGE, _DISTAL)
_CAPACITY = np.array(_MAX_FORCE[:2])


def inverse_kinematics(feet):
    """Solve hip and knee displacements for hip-relative (y, z) sole edges."""
    y, z = np.moveaxis(np.asarray(feet), -1, 0)
    cosine = (y*y + z*z - _HIP_TO_KNEE**2 - _SHIN**2) / (2 * _HIP_TO_KNEE * _SHIN)
    if np.any(abs(cosine) > 1 + 1e-9):
        raise ValueError("Foot target outside leg reach")
    bend = np.arccos(np.clip(cosine, -1, 1))
    hip = np.arctan2(y, -z) - np.arctan2(_SHIN*np.sin(bend), _HIP_TO_KNEE + _SHIN*cosine)
    knee = bend + _OFFSET
    q = np.stack([hip - _HIP_REST, knee - _KNEE_REST], axis=-1)
    lo, hi = np.array([_HIP_LIMITS, _KNEE_LIMITS]).T
    if np.any((q < lo) | (q > hi)) or np.any(hip + knee < 0):
        raise ValueError("Foot target exceeds joint limits or changes the contact edge")
    return q


def _down(angle, length):
    return length * np.stack([np.sin(angle), -np.cos(angle)], axis=-1)


def _derivative(x):
    return (np.roll(x, -1, axis=0) - np.roll(x, 1, axis=0)) / (2*DT)


def _moment(arm, force):
    return arm[..., 0]*force[..., 1] - arm[..., 1]*force[..., 0]


def _torques(q, feet, support):
    """Planar Newton-Euler balance about each hinge for a level, translating torso."""
    hip = q[:, 0] + _HIP_REST
    shin = hip + q[:, 1] + _KNEE_REST
    knee = _down(hip, _HIP_TO_KNEE)
    upper = _down(hip, _UPPER_CENTER)
    lower = knee + _down(shin, _LOWER_CENTER)

    def inertia(shape):
        return _SEGMENT_MASS * sum(s*s for s in shape.size[1:]) / 12

    def force(center):
        return _SEGMENT_MASS * (_derivative(_derivative(center)) - GRAVITY[1:])

    # Each diagonal carries two identical legs. The ground must also
    # accelerate the swinging legs, even when torso height stays constant.
    upper_force, lower_force = force(upper), force(lower)
    leg_force = upper_force + lower_force
    half_load = leg_force + np.roll(leg_force, len(q)//2, axis=0)
    half_load[:, 1] -= _TORSO_MASS * GRAVITY[2]/2
    if np.any(abs(half_load[:, 0]) > _FRICTION * half_load[:, 1]):
        raise ValueError("Swing exceeds available ground traction. Allow more swing time.")
    # Negative Y is forward. Only planted feet can push against the ground.
    reaction = support[:, None] * half_load
    upper_spin = inertia(_UPPER) * _derivative(_derivative(hip))
    lower_spin = inertia(_LOWER) * _derivative(_derivative(shin))
    h = (_moment(upper, upper_force) + _moment(lower, lower_force)
         + upper_spin + lower_spin - _moment(feet, reaction))
    k = (_moment(lower - knee, lower_force) + lower_spin
         - _moment(feet - knee, reaction))
    return np.stack([h, k], axis=1)


def _recruit(q, speed, torque, support, swing):
    """Minimize estimated power on a 0.01 grid of summed pair activation."""
    # Fix a+b and bisect the split. Evaluate the actual nonlinear muscle law
    # at the moving joint, including force limits and velocity-dependent damping.
    total = np.linspace(0, 2, 201)
    lo = np.maximum(0, total - 1)
    hi = np.minimum(1, total)
    capacity = _CAPACITY[:, None]
    goal = torque[..., None] / (capacity * _MOMENT_ARM)
    angle, rate = q[..., None], speed[..., None]
    for _ in range(20):
        a = (lo + hi) / 2
        command, _, _ = _muscle_pair(a, total-a, angle, rate, capacity)
        lo, hi = np.where(command < goal, a, lo), np.where(command < goal, hi, a)
    a = (lo + hi) / 2
    b = total-a
    cmd, pos, neg = _muscle_pair(a, b, angle, rate, capacity)
    cost = pair_power(a, b, pos, neg, rate, capacity)
    # Reject limp solutions that balance the nominal load but yield on impact.
    plus = _muscle_pair(a, b, angle + .01, rate, capacity)[0]
    minus = _muscle_pair(a, b, angle - .01, rate, capacity)[0]
    slope = (minus - plus) * capacity * _MOMENT_ARM / .02
    matched = abs(cmd - goal) < 2e-5
    # Deep flexion leaves little tension in the shortened knee flexor.
    # Only in flight, cap the knee's stiffness requirement at 90% of the
    # best slope available at the required torque. Keep full landing stiffness.
    available = np.max(np.where(matched[:, 1], slope[:, 1], 0.), axis=-1)
    stiffness = 160 * (1 + support)  # N m/rad, rising to 320 at full support
    knee = np.where(swing, np.minimum(stiffness, .9 * available), stiffness)
    required = np.stack([stiffness, knee], axis=1)
    feasible = matched & (slope >= required[..., None])
    if not feasible.any(axis=-1).all():
        raise ValueError(f"Insufficient muscle capacity at {np.argwhere(~feasible.any(axis=-1))[:4]}")
    pick = np.argmin(np.where(feasible, cost, np.inf), axis=-1)
    rows = (*np.indices(pick.shape), pick)
    return np.stack([a[rows], b[rows]], axis=-1), cost[rows]


def _initial_state(angles, height, speed):
    """Build the first rigid state from a periodic joint path in Hotfish order."""
    z = _FLOOR_POSITION[2] + _FLOOR.size[2]/2 + height
    bodies = 2 + 2*len(_HIPS)
    position = np.zeros((bodies, 1, 3), dtype=np.float32)
    orientation = np.zeros((bodies, 1, 4), dtype=np.float32)
    orientation[:, :, 3] = 1.
    velocity = np.zeros_like(position)
    spin = np.zeros_like(position)
    position[0, 0, 2] = z
    velocity[0, 0, 1] = -speed
    position[-1, 0] = _FLOOR_POSITION

    def place(index, x, y, center, angle):
        position[index, 0] = [x, y + center[0, 0], z + center[0, 1]]
        orientation[index, 0] = [np.sin(angle[0]/2), 0, 0, np.cos(angle[0]/2)]
        velocity[index, 0, 1:] = _derivative(center)[0] - [speed, 0.]
        spin[index, 0, 0] = _derivative(angle)[0]

    for i, (x, y) in enumerate(_HIPS):
        hip = angles[:, 2*i] + _HIP_REST
        shin = hip + angles[:, 2*i+1] + _KNEE_REST
        upper = _down(hip, _UPPER_CENTER)
        lower = _down(hip, _HIP_TO_KNEE) + _down(shin, _LOWER_CENTER)
        place(2*i+1, x, y, upper, hip)
        place(2*i+2, x, y, lower, shin)
    return position, orientation, velocity, spin


@dataclass
class RestPose:
    """Level four-pad equilibrium and the muscle pulls needed to hold it."""

    height: float
    offset: float
    angles: np.ndarray
    activations: np.ndarray

    def initial_state(self, *, height=None, lifts=(0., 0., 0., 0.), speed=0.):
        """Start level, optionally crouched, with specified pad lifts and forward speed."""
        height = self.height if height is None else height
        lifts = np.asarray(lifts)
        if (lifts.shape != (len(_HIPS),) or not np.isfinite(lifts).all()
                or not np.isfinite([height, speed]).all() or np.any((lifts < 0) | (lifts >= height))):
            raise ValueError("Use finite speed and four nonnegative lifts below the torso height")
        feet = np.column_stack((np.full(len(_HIPS), self.offset), lifts - height))
        angles = inverse_kinematics(feet).reshape(1, -1)
        return _initial_state(angles, height, speed)


def solve_rest(height=1.39) -> RestPose:
    """Centre the four-pad support rectangle under the whole-body centre of mass."""
    from scipy.optimize import fixed_point

    if not np.isfinite(height) or height <= 0:
        raise ValueError("Standing height must be finite and positive")

    def centre(y):
        hip, knee = inverse_kinematics([float(y), -height]) + [_HIP_REST, _KNEE_REST]
        upper = _down(hip, _UPPER_CENTER)
        lower = _down(hip, _HIP_TO_KNEE) + _down(hip + knee, _LOWER_CENTER)
        mass = _TORSO_MASS + 2 * len(_HIPS) * _SEGMENT_MASS
        return len(_HIPS) * _SEGMENT_MASS * (upper[0] + lower[0]) / mass

    offset = float(fixed_point(centre, 0.))
    feet = np.array([[offset, -height]])
    q = inverse_kinematics(feet)
    # A constant one-sample path has zero velocity and acceleration.
    support = np.array([.5])
    torque = _torques(q, feet, support)
    pulls, _ = _recruit(q, np.zeros_like(q), torque, support, np.array([False]))
    return RestPose(height, offset, np.tile(q.ravel(), len(_HIPS)),
                    np.tile(pulls.ravel(), len(_HIPS)))


@dataclass
class Gait:
    """One cycle at DT, with leg order FL, FR, BL, BR and interleaved +/- pulls."""
    feet: np.ndarray
    angles: np.ndarray
    speeds: np.ndarray
    torques: np.ndarray
    activations: np.ndarray
    power: np.ndarray
    support: np.ndarray
    speed: float
    height: float

    @property
    def energy_j(self) -> float:
        """Estimated energy for the reference cycle, before simulation."""
        return float(self.power.sum() * DT)

    def controlled_activations(self, tick: int, world: physics.World) -> np.ndarray:
        """Adjust the reference pulls for forward speed, heading and roll."""
        torso = physics.RigidBody(0)
        pose = world.pose(torso)
        lateral, _, _, x, y, z, w = np.frombuffer(
            pose.buffer.get_data(pose.offset, pose.byte_size), np.float32
        ).tolist()
        yaw = atan2(2*(w*z + x*y), 1 - 2*(y*y + z*z))
        velocity = world.rigid_velocity(torso)
        # Hotfish may pad the linear velocity before the angular vector.
        _, vy, *_, roll_rate, _ = np.frombuffer(
            velocity.buffer.get_data(velocity.offset, velocity.byte_size), np.float32
        ).tolist()
        i = tick % len(self.activations)
        # Increase backward push when moving too slowly. Transfer propulsion
        # with the load so the suspended diagonal can complete its swing.
        drive = np.clip(.02*(self.speed + vy), -.04, .04)
        # Positive yaw turns toward +X. Push the left feet back to turn right.
        # Bias the push as the torso rolls onto that side, before drift builds.
        steer = np.clip(.16*lateral + .30*yaw + .06*roll_rate, -.06, .06)
        clearance = self.feet[i, :, 1] + self.height
        planted = np.clip(1 - clearance/.10, 0., 1.)
        bias = steer * planted * np.array([1, -1, 1, -1])
        bias += drive * self.support[i]
        # A smaller knee correction keeps the pad near its planned height.
        correction = bias[:, None] * np.array([1., -1., .25, -.25])
        return np.clip(self.activations[i] + correction.ravel(), 0., 1.)

    def initial_state(self, tick: int = 0):
        """Rigid state at a cycle phase, including motion and the static floor."""
        return _initial_state(np.roll(self.angles, -tick, axis=0), self.height, self.speed)

    def start_tick(self, walker: WalkerSimulation, sampled_tick: int) -> int:
        """Use the sampled gait phase, or match a synthetic pose once at reset."""
        if sampled_tick >= 0:
            return int(sampled_tick)
        angles = np.asarray(walker.joint_state())[:, 0]
        return int(np.argmin(np.square(self.angles - angles).sum(1)))

    def start(self, world: physics.World):
        """Set up the first frame. All subsequent motion is muscle driven."""
        world.reset()
        pos, quat, vel, spin = self.initial_state()
        for i in range(len(pos) - 1):
            pose = physics.Pose(pos[i, 0].tolist(), quat[i, 0].tolist())
            world.set_rigid_state(physics.RigidBody(i), pose, vel[i, 0].tolist(), spin[i, 0].tolist())
        # Refresh Hotfish's joint readings after setting the individual bodies.
        commands, _ = _muscle_step(self.activations[0], list(zip(self.angles[0], self.speeds[0])))
        world.set_motor_commands(commands)
        world.step(DT/SUBSTEPS)


def solve_gait(*, ticks=GAIT_TICKS, speed=.50, height=1.39, lift=.65, stance=.625, offset=-.14):
    """Plan a cycle moving along -Y with a level torso and no stance slip.

    Speed is the reference speed in m/s. Height, nominal lift and stance-centre
    offset along Y are in metres. Stance is the planted fraction of a cycle.
    """
    if not np.isfinite([speed, height, lift, stance, offset]).all() or height <= lift or lift <= 0:
        raise ValueError("Use finite parameters with 0 < lift < height")
    if ticks < 8 or ticks % 2 or not 0.5 < stance < 1:
        raise ValueError("Use an even cycle and an overlapping diagonal stance")
    phase = np.arange(ticks) / ticks
    u = np.clip((phase - stance)/(1 - stance), 0, 1)
    stride = speed * ticks * DT
    y = offset + stride * (phase - stance/2 - u**3*(10 - 15*u + 6*u*u))
    z = -height + lift * (4*u*(1-u))**3
    # Take the hip sweep from a level stride and the knee bend from the
    # lifted target. Let the pad arc back as the knee folds, so the hip
    # doesn't have to reverse sharply to hold the pad on a vertical path.
    hip = inverse_kinematics(np.stack([y, np.full_like(z, -height)], axis=1))[:, 0] + _HIP_REST
    knee = inverse_kinematics(np.stack([y, z], axis=1))[:, 1] + _KNEE_REST
    feet = _down(hip, _HIP_TO_KNEE) + _down(hip + knee - _OFFSET, _SHIN)
    q = inverse_kinematics(feet)
    dq = _derivative(q)
    # Share weight continuously between the two diagonals during handover.
    s = np.clip(np.minimum(phase, stance - phase)/(stance - .5), 0, 1)
    support = s*s*(3 - 2*s)
    torque = _torques(q, feet, support)
    inputs, power = _recruit(q, dq, torque, support, phase > stance)

    def diagonals(x):
        other = np.roll(x, ticks//2, axis=0)
        return np.stack([x, other, other, x], axis=1)

    return Gait(diagonals(feet), diagonals(q).reshape(ticks, 8),
                diagonals(dq).reshape(ticks, 8), diagonals(torque).reshape(ticks, 8),
                diagonals(inputs).reshape(ticks, 16), diagonals(power).sum(axis=(1, 2)),
                diagonals(support), speed, height)


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Export one 120 Hz trot cycle for training.")
    parser.add_argument("output", type=Path, help="Destination .npz file")
    args = parser.parse_args()
    gait = solve_gait()
    pos, quat, vel, spin = gait.initial_state()
    with args.output.open("xb") as output:
        np.savez_compressed(output, dt=DT, **vars(gait), origin=pos, orientation=quat,
                            linear_velocity=vel, angular_velocity=spin)
    print(f"{len(gait.angles)} frames, {gait.energy_j:.1f} J estimated per cycle")
