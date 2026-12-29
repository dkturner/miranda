"""Lower-leg sole contacts and a torso-centred apparent gravity sensor."""

from dataclasses import dataclass

import numpy as np
from hotfish import physics, tensor


# Rigid body order in build_model. The soles are the local -Z faces.
PADS = (2, 4, 6, 8)
FLOOR = 9
GRAVITY = [0.0, 0.0, -9.81]
_EPS = 0.01  # Ignore numerical noise near free fall (m/s²) or zero load (N).


def _tilt(v: np.ndarray, vertical: int):
    """Unsigned radians from +Z (contact) or -Z (gravity). Zero if unloaded."""
    loaded = np.linalg.norm(v, axis=-1) > _EPS
    return np.where(loaded, np.arctan2(np.hypot(v[..., 0], v[..., 1]), vertical*v[..., 2]), 0.0)


@dataclass
class Sensors:
    """World-space pad forces (N) and torso-local apparent gravity (m/s²).

    Angles are unsigned radians from the floor normal and torso down,
    respectively. An unloaded sensor returns zero angle. A false pad_reliable
    entry means that the solver could not isolate that sole's load.
    """

    pad_forces: np.ndarray
    apparent_gravity: np.ndarray
    pad_reliable: np.ndarray

    @property
    def pad_angles(self):
        return _tilt(self.pad_forces, 1)

    @property
    def apparent_angle(self):
        return float(_tilt(self.apparent_gravity, -1))

    @classmethod
    def empty(cls):
        return cls(np.zeros((len(PADS), 3)), np.zeros(3), np.zeros(len(PADS), dtype=bool))

    @classmethod
    def average(cls, samples):
        """Average the vectors before computing angles to preserve the net impulse."""
        return cls(
            np.mean([s.pad_forces for s in samples], axis=0),
            np.mean([s.apparent_gravity for s in samples], axis=0),
            np.all([s.pad_reliable for s in samples], axis=0),
        )


def torso_velocity(world: physics.World):
    view = world.rigid_velocity(physics.RigidBody(0))
    return np.frombuffer(view.buffer.get_data(view.offset, 12), dtype=np.float32)


def read_sensors(world: physics.World, acceleration, segment, floor):
    view = world.pose_tensor.view
    poses = np.frombuffer(view.buffer.get_data(view.offset, view.byte_size), np.float32).reshape(-1, 7)
    pads, reliable = _read_pads(world, poses, segment, floor)
    # Inverse-rotate g - a into the frame at the torso's centre of mass.
    q = poses[0, 3:6]
    gravity = GRAVITY - acceleration
    t = 2 * np.cross(q, gravity)
    local = gravity - poses[0, 6]*t + np.cross(q, t)
    return Sensors(pads, local, reliable)


def _read_pads(world: physics.World, poses, segment, floor):
    """Isolate sole loads from the solver's per-body contact force sums."""
    view = world.contact_force_tensor.view
    forces = np.frombuffer(view.buffer.get_data(view.offset, view.byte_size), np.float32).reshape(-1, 3)
    pads = np.zeros((len(PADS), 3))
    reliable = np.ones(len(PADS), dtype=bool)
    floor_top = poses[FLOOR, 2] + floor.size[2]/2
    sole_z = -segment.size[2]/2

    # Sum over bodies touching each other. Their internal contact reactions
    # cancel even during impacts. Multiple floor contacts can make the split
    # between two soles indeterminate, so flag those body readings.
    neighbours = [set() for _ in poses]
    grounded = set()
    soles = set()
    other_contacts = set()
    for c in world.contact_report():
        a, b = int(c.body_a), int(c.body_b)
        if FLOOR not in (a, b):
            neighbours[a].add(b)
            neighbours[b].add(a)
            continue
        if b == FLOOR:
            body, point, surface = a, c.point_a, c.point_b
        else:
            body, point, surface = b, c.point_b, c.point_a
        grounded.add(body)
        if body in PADS:
            x, y, z, w = poses[body, 3:]
            up = np.array([2*(x*z + w*y), 2*(y*z - w*x), 1 - 2*(x*x + y*y)])
            on_top = abs(surface[2] - floor_top) < 0.001
            if on_top and up[2] > 0 and up @ (point - poses[body, :3]) < sole_z + 0.01:
                soles.add(body)
            else:
                other_contacts.add(body)

    for i, body in enumerate(PADS):
        if body not in soles:
            continue
        group = {body}
        pending = [body]
        while pending:
            for other in neighbours[pending.pop()] - group:
                group.add(other)
                pending.append(other)
        isolated = len(group & grounded) == 1
        reliable[i] = isolated and body not in other_contacts
        pads[i] = forces[list(group)].sum(axis=0) if isolated else forces[body]
    return pads, reliable


def _angle(v, vertical):
    x, y, z = (v[:, i] for i in range(3))
    loaded = x*x + y*y + z*z > tensor.Expr(_EPS**2)
    # Keep atan2 and its derivatives defined even in flight.
    tangent = tensor.norm(tensor.stack([x, y]), axis=1)
    return tensor.atan2(tangent * loaded, tensor.where(loaded, vertical*z, tensor.Expr(1.0)))


def _cross(a, b):
    x, y, z = (a[:, i] for i in range(3))
    u, v, w = (b[:, i] for i in range(3))
    return tensor.stack([y*w - z*v, z*u - x*w, x*v - y*u])


def _rotate(q, v, inverse=False):
    xyz = tensor.stack([q[:, i] for i in range(3)])
    t = tensor.materialize(2 * _cross(xyz, v))
    return tensor.materialize(v + (-1 if inverse else 1) * q[:, 3, None] * t + _cross(xyz, t))


def rollout_sensors(state, after, dt, segment, floor, friction, contact):
    """Reproduce Hotfish's box contact response for the nine sole probes only."""
    position, orientation, velocity, spin = state
    batch = position.shape[1]
    sx, sy, sz = segment.size
    sole = [[i*sx/2, j*sy/2, -sz/2] for i in (-1, 0, 1) for j in (-1, 0, 1)]
    # Flatten in pad, batch, probe order. Each probe uses its own lane's state.
    ids = tensor.constant([i*batch + b for i in PADS for b in range(batch) for _ in sole])
    lanes = tensor.constant([b for _ in PADS for b in range(batch) for _ in sole])

    def repeat(field):
        return field.reshape(-1, field.shape[2])[ids]

    offsets = _rotate(repeat(orientation), tensor.constant(sole * (len(PADS)*batch)))
    p = repeat(position) + offsets - position[FLOOR][lanes]
    fx, fy, fz = floor.size
    x, y, z = (p[:, i] for i in range(3))
    depth = tensor.materialize(tensor.maximum(tensor.Expr(0.0), fz/2 - z))
    # Only the top surface of the finite track supports the soles.
    inside = ((abs(x) + depth < tensor.Expr(fx/2)) *
              (abs(y) + depth < tensor.Expr(fy/2)) * (depth < tensor.Expr(fz/2)))
    arm = offsets + tensor.stack([0*depth, 0*depth, depth/2])
    v = tensor.materialize(repeat(velocity) + _cross(repeat(spin), arm))
    vx, vy, vz = (v[:, i] for i in range(3))
    s = contact.normal_smoothing
    # Hotfish weights every box-on-box probe by 1/8, including face centres.
    pressure = tensor.materialize(0.125 * inside * depth*depth * (
        contact.stiffness / (depth + s) +
        contact.damping * tensor.maximum(-vz, tensor.Expr(0.0)) / (depth*depth + s*s)
    ))
    shear = -friction * pressure / tensor.sqrt(vx*vx + vy*vy + contact.slip_speed**2)
    probes = tensor.stack([shear*vx, shear*vy, pressure])
    pads = tensor.materialize(tensor.sum(probes.reshape(len(PADS), batch, len(sole), 3), axis=2))
    angles = _angle(pads.reshape(-1, 3), 1).reshape(len(PADS), batch)
    acceleration = (after[2][0] - velocity[0]) / dt
    gravity = _rotate(after[1][0], tensor.constant(GRAVITY) - acceleration, inverse=True)
    return pads, angles, gravity, _angle(gravity, -1)
