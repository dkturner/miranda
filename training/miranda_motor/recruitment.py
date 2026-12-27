"""Contact-constrained inverse dynamics and delayed opposing muscle recruitment."""
from functools import lru_cache

import numpy as np
from scipy.optimize import linprog
from scipy.spatial.transform import Rotation
import torch

from .muscle import DT, INNER, Pairs
from .rig import FLOOR, Rig
from .walking_support import link_dynamics


def dynamics(rig, q, root):
    """World forces and moments about zero, and hinge axes and pivots."""
    origins, rotation, _, force, moment, points = link_dynamics(rig, q, root)
    bodies = rig.human
    children = [child for _, _, child in rig.joints]
    bind = Rotation.from_quat(rig.quats[:bodies]).as_matrix()
    change = rotation[:, children] @ bind[children].swapaxes(-1, -2)
    axis = (change @ np.array(rig.axes)[..., None])[..., 0]
    offset = np.array(rig.anchors) - np.array(rig.centers)[children]
    pivot = origins[:, children] + (change @ offset[..., None])[..., 0]
    descendants = np.eye(bodies)
    for _, parent, child in reversed(rig.joints):
        descendants[parent] += descendants[child]
    subtree = descendants[children]
    torque = ((subtree @ moment - np.cross(pivot, subtree @ force)) * axis).sum(-1)
    wrench = np.concatenate((force.sum(1), moment.sum(1)), axis=1)
    return wrench, torque, pivot, axis, subtree, points


def contact_matrices(rig, fields, frame, gap=.001, friction=.9):
    """Map nonnegative contact weights to a ground wrench and joint moments."""
    _, _, pivot, axis, subtree, points = fields
    slab, corner = np.where(points[frame, :, :, 2] <= FLOOR + gap)
    if not len(slab):
        return None
    # Positive combinations of rays form an inscribed friction polygon.
    phi = np.arange(12) * np.pi / 6
    rays = np.column_stack((friction*np.cos(phi), friction*np.sin(phi), np.ones_like(phi)))
    force = np.tile(rays, (len(slab), 1))
    point = np.repeat(points[frame, slab, corner], len(rays), axis=0)
    point[:, 2] = FLOOR
    body = np.repeat(rig.soles.flatten()[slab], len(rays))
    contact = np.cross(point - pivot[frame, :, None], force)
    mapping = (contact * axis[frame, :, None]).sum(-1) * subtree[:, body]
    balance = np.column_stack((force, np.cross(point, force))).T
    return balance, mapping, body


def solve_frame(rig, fields, frame, gap):
    """Minimize maximum fractional hinge torque at one instant."""
    wrench, torque = fields[:2]
    matrices = contact_matrices(rig, fields, frame, gap)
    if matrices is None:
        return None
    balance, mapping, _ = matrices
    # tau = inertial torque minus ground reaction moment on the distal links.
    limits = np.array(rig.caps)
    lhs = np.vstack((np.column_stack((-mapping, -limits)), np.column_stack((mapping, -limits))))
    rhs = np.r_[-torque[frame], torque[frame]]
    result = linprog(np.r_[np.zeros(balance.shape[1]), 1.], A_ub=lhs, b_ub=rhs,
                     A_eq=np.column_stack((balance, np.zeros(6))), b_eq=wrench[frame], method="highs")
    if result.status == 2:
        return None
    if not result.success:
        raise RuntimeError(result.message)
    return torque[frame] - mapping @ result.x[:-1]


def recruitment(rig, q, root):
    """Solve all ticks together from rest, with exact ground and torque balance.

    Hold the reference pose and speed constant within a control tick. A pair's
    activation evolves at each inner step, so the mean and final activation
    have different coefficients. Minimize total excitation under those dynamics.
    """
    from scipy import sparse

    frames = len(q) - 1
    pairs = Pairs(rig, frames, "cpu")
    angle = torch.Tensor(q[:-1])
    speed = torch.Tensor(np.gradient(q, DT, axis=0)[:-1])
    # Invert the reference filter so the equilibrium angle follows q.
    previous = torch.cat((angle[:1], angle[:-1]))
    goal = previous + (angle - previous) / pairs.filter
    if ((goal < pairs.lo + .015) | (goal > pairs.hi - .015) |
            ((angle - previous).abs() > pairs.rate * DT)).any():
        raise ValueError("Walking reference exceeds angle or slew limits")
    if (angle - pairs.neutral).abs().max() > 1.45:
        raise ValueError("Walking reference enters the passive torque region")
    _, _, pull = pairs.contraction(angle, torch.ones_like(pairs.active), angle, speed)
    gains = (pull * pairs.sign).numpy().reshape(-1, 2)
    n = len(gains)
    decay = (1 - pairs.alpha) ** np.arange(1, INNER + 1)
    activation = sparse.coo_matrix((gains.ravel(), (np.arange(2*n)//2, np.arange(2*n))),
                                   shape=(n, 2*n)).tocsr()

    fields = dynamics(rig, q, root)
    matrices = [contact_matrices(rig, fields, f) for f in range(frames)]
    if any(m is None for m in matrices):
        raise ValueError("Walking reference contains an unsupported frame")
    contact = sparse.block_diag([b for b, _, _ in matrices], format="csr")
    moment = sparse.block_diag([m / np.array(rig.caps)[:, None] for _, m, _ in matrices], format="csr")
    # Variables are ground reaction weights, initial activations and excitations.
    width = 2 * len(rig.joints)
    identity = sparse.eye(2*n, format="csr")
    transition = identity[width:] - decay[-1] * identity[:-width]
    equations = sparse.bmat([
        [contact, None, None],
        [moment, decay.mean()*activation, (1-decay.mean())*activation],
        [None, transition, -(1-decay[-1])*identity[:-width]],
    ], format="csr")
    wrench, torque = fields[:2]
    rhs = np.r_[wrench[:-1].ravel(), (torque[:-1]/rig.caps).ravel(), np.zeros(2*n-width)]
    cost = np.r_[np.zeros(contact.shape[1]+2*n), np.ones(2*n)]
    bounds = np.zeros((len(cost), 2))
    bounds[:contact.shape[1], 1] = np.inf
    bounds[contact.shape[1]+width:, 1] = 1.
    # When a single muscle could exceed the cap, constrain both endpoints
    # of the monotone inner-step torque. All other rows are bounded already.
    strong = activation[np.abs(gains).max(1) > 1.]
    limits = sparse.vstack([sparse.hstack((sparse.csr_matrix((strong.shape[0], contact.shape[1])),
                                          weight * strong, (1-weight) * strong))
                            for weight in (decay[0], decay[-1])])
    limits = sparse.vstack((limits, -limits), format="csr")
    result = linprog(cost, A_eq=equations, b_eq=rhs, bounds=bounds, A_ub=limits,
                     b_ub=np.ones(limits.shape[0]), method="highs")
    if not result.success:
        raise RuntimeError(f"Unable to recruit the walking reference: {result.message}")
    active, excitation = result.x[-4*n:].reshape(2, frames, -1, 2)
    forces = np.zeros((frames, rig.human, 3))
    offset = 0
    for tick, (balance, _, bodies) in enumerate(matrices):
        weights = result.x[offset:offset+len(bodies)]
        np.add.at(forces[tick], bodies, balance[:3].T * weights[:, None])
        offset += len(bodies)
    return goal.numpy(), active, excitation, forces


@lru_cache(maxsize=1)
def walking_plan():
    """The fixed Miranda rig shares one solution across training environments."""
    from .marker_clips import animation_pose
    from .tasks import WALK

    rig = Rig()
    return recruitment(rig, *animation_pose(rig, WALK, 0.))
