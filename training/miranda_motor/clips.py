"""Offline imitation of synthetic movements. No references are consulted during PPO."""

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from .gait import _leg, _smooth, _trajectory, gait_targets
from .muscle import DT, Pairs
from .policy import FREQ, basis
from .reach import grasp_targets
from .rig import Rig
from .tasks import CROUCH, GRASP, RUN, SKILLS, STAND, WALK, Tasks


def support(t, d, running):
    """Estimate vertical load / body weight during each foot's stance phase."""
    _, _, _, _, hz, duty, _, _ = _trajectory(t, d, running)
    phase = (t[:, None] * hz[:, None] + np.array([0.0, 0.5])) % 1.0
    width = duty[:, None]
    if running:
        load = np.where(phase < width, np.sin(np.pi * phase / width) * np.pi / (4.0 * width), 0.0)
    else:
        double = width - 0.5
        load = _smooth(phase / double) * _smooth((width - phase) / double)
    # Blend the initial load from the two planted feet at reset.
    return 0.5 + (load - 0.5) * _smooth(t[:, None] / 0.35)


def static_torque(r, q, weights=None):
    """Inverse statics about each measured joint with estimated vertical loading.

    This only labels an animation. During gait it is a rough initial guess,
    omitting horizontal acceleration and collision impulses.
    """
    b = len(q)
    c = np.asarray(r.centers[: r.human]) + Rotation.from_quat(r.quats[: r.human]).apply(
        r.com[: r.human]
    )
    mass = np.asarray(r.masses[: r.human])
    R = np.tile(np.eye(3), (b, r.human, 1, 1))
    shift = np.zeros((b, r.human, 3))
    axes = np.empty((b, len(r.joints), 3))
    pivot = np.empty_like(axes)
    for i, (_, p, k) in enumerate(r.joints):
        a = r.anchors[i]
        axes[:, i] = R[:, p] @ r.axes[i]
        pivot[:, i] = R[:, p] @ a + shift[:, p]
        R[:, k] = R[:, p] @ Rotation.from_rotvec(q[:, i, None] * r.axes[i]).as_matrix()
        shift[:, k] = pivot[:, i] - R[:, k] @ a
    pos = (R @ c[..., None])[..., 0] + shift
    f = np.tile(-9.81 * mass, (b, 1))
    m = pos * f[..., None]
    y = pos[:, :, 1] @ mass / mass.sum()
    for side, i in enumerate(r.soles[:, 0]):
        load = mass.sum() * 9.81 * (0.5 if weights is None else weights[:, side])
        f[:, i] += load
        m[:, i, 0] += pos[:, i, 0] * load
        m[:, i, 1] += np.clip(y, pos[:, i, 1] - 0.09, pos[:, i, 1] + 0.09) * load
    torque = np.empty_like(q)
    for i, (_, p, k) in reversed(list(enumerate(r.joints))):
        torque[:, i] = -(
            np.cross(m[:, k] - f[:, k, None] * pivot[:, i], [0, 0, 1]) * axes[:, i]
        ).sum(-1)
        m[:, p] += m[:, k]
        f[:, p] += f[:, k]
    return torque


def labels(r, skill, level):
    task = Tasks(1, "cpu", DT, r.height)
    task.reset(torch.tensor([0]), torch.tensor([skill]), torch.tensor([float(level)]))
    n = int(task.horizon.item())
    t = np.arange(n) * DT
    ph = np.arange(n) / n
    d = np.full(n, level)
    q = np.zeros((n, len(r.joints)))
    extra = np.zeros_like(q)
    weights = None
    if skill in (WALK, RUN):
        weights = support(t + 0.045, d, skill == RUN)
        q = gait_targets(r, t + 0.045, d, skill == RUN)
    if skill == GRASP:
        q, extra = grasp_targets(r, t, d, -0.0535 * d)
        if level == 0:
            # Object begins between the open pads. Ask for closure immediately.
            # Muscle activation still ramps up from zero in the live world.
            for name in ("finger1-1.L", "finger3-1.L"):
                i = r.index(name)
                q[:, i] = q[-1, i]
                extra[:, i] = extra[-1, i]
    if skill in (STAND, CROUCH, GRASP):
        for s in (".L", ".R"):
            if skill != GRASP or s == ".R":
                q[:, r.index("shoulder01" + s)] = 0.49 * _smooth(t / 0.8)
            if skill == CROUCH:
                depth = (
                    (0.08 + 0.28 * d) * _smooth((ph - 0.08) / 0.28) * _smooth((0.88 - ph) / 0.24)
                )
                _leg(
                    r,
                    q,
                    s,
                    1 if s == ".L" else -1,
                    (-0.22 if level == 0 else 0.40) * depth,
                    0.0,
                    depth * 0.87,
                    0.0,
                )
                q[:, r.index("spine05")] = (0.42 if level == 0 else 1.0) * depth
    # Allocate enough common activation to support either sign of recruitment.
    span = Pairs(r, 1, "cpu").span.numpy()
    common = np.full_like(q, 0.5)
    for i, (name, *_) in enumerate(r.joints):
        if name.startswith(("finger", "wrist")):
            if skill != GRASP or name.endswith(".R"):
                common[:, i] = 0.14
        elif name.startswith(("shoulder", "upperarm", "lowerarm")) and (
            skill != GRASP or name.endswith(".R")
        ):
            common[:, i] = 0.41 if skill in (WALK, RUN) else 0.35
    length = np.exp(-(((q - np.asarray(r.neutral)) / 3.0) ** 2))
    drive = (static_torque(r, q, weights) / np.array(r.caps) + extra) / length
    common = np.maximum(common, 0.5 * np.minimum(1.0, np.abs(drive) + 0.04))
    drive = np.arctanh((drive / (2 * common)).clip(-0.95, 0.95))
    for suffix in (".L", ".R"):
        if skill == CROUCH and level > 0:
            drive[:, r.index("foot" + suffix)] += 6.0 * 0.4 * depth
    y = np.concatenate((q / span, drive, common * 2 - 1), 1)
    return torch.from_numpy(ph), torch.from_numpy(y)


@torch.no_grad()
def initialise(actor):
    """Fit the trainable command layer by ridge regression in raw action space."""
    r = Rig()
    errors = {}
    for skill, name in enumerate(SKILLS):
        residuals = []
        for j, level in enumerate((0.0, 0.5, 1.0)):
            phase, target = labels(r, skill, level)
            k = FREQ if skill in (WALK, RUN) else 48
            design = basis(phase.double())[:, :k]
            w = torch.linalg.solve(design.T @ design + 0.002 * torch.eye(k), design.T @ target)
            start = (3 * skill + j) * FREQ
            actor.drive.weight[:, start : start + k].copy_(w.T)
            residuals.append(float((design @ w - target).square().mean().sqrt()))
        errors[name] = round(max(residuals), 6)
    # Initial derivative of ankle recruitment with respect to horizontal
    # displacement and speed. Local linear initialisation only. All 87 x 4
    # entries are trainable and the forward pass has no external controller.
    for suffix, side in ((".L", 1.0), (".R", -1.0)):
        fore = len(r.joints) + r.index("foot" + suffix)
        lat = len(r.joints) + r.index("ankle_roll" + suffix)
        actor.quick.weight[fore, 1] = 6.0
        actor.quick.weight[fore, 3] = 1.9
        actor.quick.weight[lat, 0] = 7.0 * side
        actor.quick.weight[lat, 2] = 2.6 * side
    return errors
