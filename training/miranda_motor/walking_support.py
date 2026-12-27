"""Balance offline walking clips against the ground wrench implied by link motion."""
from itertools import product

import numpy as np
from scipy.linalg import solve_banded
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from .gait import gait_targets
from .muscle import DT
from .rig import FLOOR


def walking_clock(t, level):
    """Ease faster gaits in from rest, reaching their original steady cadence."""
    if level == 0:
        return t
    u = np.clip(t / level, 0., 1.)
    return level * (u**3 - .5 * u**4) + np.maximum(t - level, 0.)


def _toward_polygon(point, corners, margin):
    # Heel-off can leave a contact line. In that case the hull is a segment.
    xy = np.unique(corners[:, :2], axis=0)
    if len(xy) == 1:
        return xy[0] - point
    if len(xy) > 2 and np.linalg.matrix_rank(xy[1:] - xy[0]) == 2:
        hull = xy[ConvexHull(xy).vertices]
    else:
        hull = xy[[0, -1]]
    hull = hull.mean(0) + (1. - margin) * (hull - hull.mean(0))
    edge = np.roll(hull, -1, axis=0) - hull
    offset = point - hull
    cross = edge[:, 0] * offset[:, 1] - edge[:, 1] * offset[:, 0]
    if len(hull) > 2 and np.all(cross >= 0):
        return np.zeros(2)
    fraction = ((offset * edge).sum(1) / (edge * edge).sum(1)).clip(0, 1)
    delta = fraction[:, None] * edge - offset
    return delta[np.argmin((delta * delta).sum(1))]


def link_frames(rig, q, root):
    """World origins and rotation matrices of the physical links along a joint clip."""
    n, bodies = len(q), rig.human
    rot = np.tile(np.eye(3), (n, bodies, 1, 1))
    shift = np.zeros((n, bodies, 3))
    shift[:, 0] = root
    for joint, (_, parent, child) in enumerate(rig.joints):
        turn = Rotation.from_rotvec(q[:, joint, None] * rig.axes[joint]).as_matrix()
        rot[:, child] = rot[:, parent] @ turn
        shift[:, child] = shift[:, parent] + (rot[:, parent] - rot[:, child]) @ rig.anchors[joint]
    orientation = rot @ Rotation.from_quat(rig.quats[:bodies]).as_matrix()
    origins = (rot @ np.asarray(rig.centers[:bodies])[..., None])[..., 0] + shift
    return origins, orientation


def link_dynamics(rig, q, root):
    """Per-link inertial and gravity wrench about world zero and sole geometry."""
    origins, orientation = link_frames(rig, q, root)
    n, bodies = origins.shape[:2]
    com = origins + (orientation @ np.asarray(rig.com[:bodies])[..., None])[..., 0]
    mass = np.asarray(rig.masses[:bodies])
    # Match the three-point second difference used by the pelvis correction.
    acceleration = np.pad(np.diff(com, n=2, axis=0) / DT**2,
                          ((1, 1), (0, 0), (0, 0)), mode="edge")
    forces = (acceleration + [0., 0., 9.81]) * mass[:, None]

    turning = orientation[2:] @ orientation[:-2].swapaxes(-1, -2)
    omega = Rotation.from_matrix(turning.reshape(-1, 3, 3)).as_rotvec().reshape(n-2, bodies, 3) / (2*DT)
    omega = np.pad(omega, ((1, 1), (0, 0), (0, 0)), mode="edge")
    # Each link's principal inertia is diagonal in its own local frame.
    local_omega = (orientation.swapaxes(-1, -2) @ omega[..., None])[..., 0]
    spin = (orientation @ (np.asarray(rig.inertias[:bodies]) * local_omega)[..., None])[..., 0]
    moment = np.cross(com, forces) + np.gradient(spin, DT, axis=0)
    feet = rig.soles.flatten()
    signs = np.array(list(product((-1, 1), repeat=3)))
    local = .5 * np.asarray(rig.sizes)[feet, None] * signs
    corners = origins[:, feet, None, :] + np.einsum('nbij,bkj->nbki', orientation[:, feet], local)
    return origins, orientation, com, forces, moment, corners


def _launch_support(slabs, frame, gap):
    """Move the load from right to left over the last five double-support ticks."""
    feet = slabs.reshape(2, -1, 3)
    if 9 <= frame <= 14:
        left, right = (foot[foot[:, 2] <= FLOOR + gap] for foot in feet)
        fraction = (frame - 9) / 5
        # Convex combinations with fixed left/right normal loads.
        return (fraction*left[:, None] + (1-fraction)*right[None]).reshape(-1, 3)
    grounded = feet[feet[:, :, 2].min(1) <= FLOOR + 1.e-5]
    return grounded[grounded[:, :, 2] <= FLOOR + gap]


def ground_support(rig, q, root, *, margin=0., gap=.003, launch=False):
    """Horizontal change needed in centre of pressure, COM height and vertical load/mass.

    Sum each link's inertial and gravity wrench about the floor. Project the
    resulting centre of pressure onto the hull of sole corners within the specified gap of
    the floor. A nonzero displacement is a necessary-condition failure for the
    reference pose sequence, independently of its tracking controller.
    """
    _, _, com, forces, moments, corners = link_dynamics(rig, q, root)
    mass = np.asarray(rig.masses[:rig.human])
    load = forces[:, :, 2].sum(1)
    moment = moments.sum(1) - np.cross([0., 0., FLOOR], forces.sum(1))
    pressure_point = np.column_stack((-moment[:, 1], moment[:, 0])) / load.clip(min=1.)[:, None]
    # With neither grounded corners nor a positive load there is no physical
    # centre of pressure. Report it as undefined to diagnostic callers.
    correction = np.full((len(q), 2), np.nan)
    for frame, slabs in enumerate(corners):
        points = _launch_support(slabs, frame, gap) if launch else slabs[slabs[..., 2] <= FLOOR + gap]
        inset = .24 if launch and frame >= 36 else margin
        if len(points) and load[frame] > 0:
            correction[frame] = _toward_polygon(pressure_point[frame], points, inset)
    height = (com[:, :, 2] @ mass) / mass.sum() - FLOOR
    return correction, height, load / mass.sum()


def balance_walk(rig, q, root, clock, level):
    """Shift the pelvis and solve leg IK again, preserving planted feet and the toe-off arc."""
    q, root = q.copy(), root.copy()
    legs = [rig.index(name + side) for name in
            ("hip_abduction", "upperleg01", "lowerleg01", "foot", "ankle_roll")
            for side in (".L", ".R")]
    n = len(q)
    t = np.arange(n) * DT
    # The first walk starts from a wide bind stance. Allow time to transfer
    # the load before narrowing the support polygon at toe-off.
    launch = level == 0
    gap, recovery, margin = (.001, .57, .16) if launch else (.003, .15, .18)
    decay = t * np.exp(-t/recovery) * (1. - t/t[-1])
    for _ in range(8):
        pressure_error, height, load = ground_support(rig, q, root, margin=margin, gap=gap, launch=launch)
        if np.linalg.norm(pressure_error[3:-3], axis=1).max() < .005:
            break
        # Invert delta_pressure = delta_COM - height/load * delta_COM''.
        # Re-evaluating the full articulated wrench compensates for legs reposing.
        k = height.clip(.5, 1.25) / (load.clip(4., 14.) * DT**2)
        band = np.zeros((3, n))
        band[0, 1:], band[1], band[2, :-1] = -k[:-1], 1. + 2.*k, -k[1:]
        band[1, 0] = band[1, -1] = 1.
        band[0, 1] = band[2, -2] = 0.
        # Position corrections cannot create a missing contact by themselves.
        pressure_error = np.nan_to_num(pressure_error)
        pressure_error[[0, -1]] = 0.
        delta = solve_banded((1, 1), band, pressure_error)
        # Preserve the observed reset position and velocity and total distance.
        delta -= (decay / decay[1])[:, None] * delta[1]
        root[:, :2] += .85 * delta
        corrected = gait_targets(rig, clock, np.full(n, level), False, pelvis_xy=root[:, :2])
        q[:, legs] = corrected[:, legs]
    return q, root
