"""Two opposed digits on each wrist. The left hand picks up a free rigid box.

The two pads represent the thumb and a coupled four-finger group. They have
independent flexion hinges, each driven by an antagonistic muscle pair.
"""

import numpy as np
import torch

PAD = np.array([0.022, 0.054, 0.090])
BLOCK = np.array([0.044, 0.046, 0.062])
BLOCK_MASS = 0.09
HALF_SPAN = 0.042
GRIP_Z = 0.076
FEATURES = 16


def _inertia(mass, dims):
    return mass * (np.square(dims).sum() - np.square(dims)) / 12.0


def extend(rig):
    """Append palm and digit bodies, redistribute the original hand mass."""
    for side, outward in (("L", 1.0), ("R", -1.0)):
        arm = rig.names.index("lowerarm01." + side)
        elbow = rig.bind["lowerarm01." + side]
        wrist = rig.bind["wrist." + side]
        thumb = rig.bind["finger1-1." + side]
        middle = rig.bind["finger3-1." + side]
        # The old arm box extended all the way into the hand. Keep the original
        # segment orientation and shorten it to the wrist before adding a palm.
        rig.centers[arm] = (elbow + wrist) * 0.5
        size = rig.sizes[arm].copy()
        size[2] = 0.92 * np.linalg.norm(wrist - elbow)
        rig.sizes[arm] = size
        rig.masses[arm] -= 0.48
        rig.inertias[arm] = _inertia(rig.masses[arm], size)
        knuckles = (thumb + middle) * 0.5
        knuckles[2] = middle[2]
        center = (wrist + knuckles) * 0.5
        center[0] = knuckles[0]
        palm = rig.box("wrist." + side, center, np.array([0.106, 0.116, 0.068]), 0.32)
        rig.hinge("wrist." + side, arm, palm, wrist, (1, 0, 0), (-1.2, 1.2), 5.0)
        pads = []
        for bone, sign in (("finger1-1", -outward), ("finger3-1", outward)):
            anchor = knuckles + np.array([sign * HALF_SPAN, 0.0, 0.0])
            name = bone + "." + side
            pad = rig.box(name, anchor - [0.0, 0.0, PAD[2] / 2], PAD.copy(), 0.08, friction=1.2)
            rig.hinge(name, palm, pad, anchor, (0.0, sign, 0.0), (-0.40, 0.34), 0.55)
            pads.append(pad)
        if side == "L":
            rig.grasp_pads = tuple(pads)
            pickup = knuckles - [0.0, 0.0, GRIP_Z]

    rig.object_id = rig.box("block", pickup, BLOCK.copy(), BLOCK_MASS, friction=1.2)
    # Surface clear of both pads. The pedestal can be parked for locomotion.
    table_size = np.array([0.18, 0.22, 0.05])
    rig.table(pickup - [0.0, 0.03, (table_size[2] + BLOCK[2]) / 2], table_size)


def spawn(rig, difficulty, rng):
    """Opening initially straddles the box. Move the box forwards to demand reach."""
    level = np.clip(np.asarray(difficulty).reshape(-1), 0.0, 1.0)
    p = np.tile(rig.centers[rig.object_id], (len(level), 1))
    p[:, 0] += rng.uniform(-0.003, 0.003, len(level))
    p[:, 1] += rng.uniform(-0.003, 0.003, len(level)) - level * rng.uniform(
        0.040, 0.067, len(level)
    )
    return p


def _axes(q):
    """Column axes of a local box in world coordinates, quaternion xyzw."""
    x, y, z, w = q.unbind(-1)
    return torch.stack(
        (
            1 - 2 * (y * y + z * z),
            2 * (x * y - z * w),
            2 * (x * z + y * w),
            2 * (x * y + z * w),
            1 - 2 * (x * x + z * z),
            2 * (y * z - x * w),
            2 * (x * z - y * w),
            2 * (y * z + x * w),
            1 - 2 * (x * x + y * y),
        ),
        dim=-1,
    ).reshape(*q.shape[:-1], 3, 3)


def _gaps(pads, obj):
    """Maximum signed separation along the 15 box separating axes, in metres."""
    a = _axes(pads[..., 3:])
    b = _axes(obj[..., 3:])[:, None]
    delta = obj[:, None, :3] - pads[..., :3]
    # Test the six face normals and all nine cross products of box edges.
    cross = torch.linalg.cross(
        a.transpose(-1, -2)[:, :, :, None, :],
        b.transpose(-1, -2)[:, :, None, :, :],
        dim=-1,
    ).flatten(2, 3)
    length = cross.norm(dim=-1, keepdim=True)
    face = a.transpose(-1, -2)
    # Parallel edge pairs add no constraint. Replace them with a face axis.
    cross = torch.where(length > 1e-5, cross / length.clamp_min(1e-5), face[:, :, :1, :])
    axes = torch.cat((face, b.transpose(-1, -2).expand_as(face), cross), dim=2)
    pa, ob = (axes @ a).abs(), (axes @ b).abs()
    span = sum(pa[..., i] * float(PAD[i] / 2) + ob[..., i] * float(BLOCK[i] / 2) for i in range(3))
    gaps = ((axes * delta[:, :, None, :]).sum(-1).abs() - span).amax(-1)
    return gaps, b[:, 0], a[..., 2]


def sense(rig, poses, forces, start_xyz):
    """Measure a pinch without altering dynamics.

    Hotfish 1.3.2 reports total contact force per rigid body. Require both
    pad boxes at the object surface, the object between them and opposite
    outward loads on the pads. This is evidence of contact, not pair IDs.
    """
    pads = poses[:, rig.grasp_pads]
    obj = poses[:, rig.object_id]
    f = forces[:, rig.grasp_pads, :3]
    gaps, axes, pad_z = _gaps(pads, obj)
    # Aim the reach metric at the fingertip grasp region. Using the centre
    # of the whole finger would reward pushing the pads into the table.
    grip = pads[:, :, :3] - pad_z * float(GRIP_Z - PAD[2] / 2)
    offset = obj[:, :3] - grip.mean(dim=1)
    across = pads[:, 1, :3] - pads[:, 0, :3]
    span = across.norm(dim=1)
    axis = across / span[:, None].clamp_min(1.0e-6)
    loads = torch.stack((-(axis * f[:, 0]).sum(1), (axis * f[:, 1]).sum(1)), 1)
    centered = (offset * axis).sum(1).abs() < (0.5 * span - 0.010)
    touching = (gaps < 0.004) & (gaps > -0.012) & (loads > 0.12)
    pinch = centered & touching.all(dim=1)
    lift = obj[:, 2] - start_xyz[:, 2]
    clearance = (
        lift
        + float(BLOCK[2] / 2)
        - sum(axes[:, 2, i].abs() * float(BLOCK[i] / 2) for i in range(3))
    )
    dropped = lift < -0.11
    features = torch.cat(
        (
            offset,
            obj[:, :3] - start_xyz,
            axes[:, :, 2],
            span[:, None],
            gaps,
            (loads / 10.0).clamp(-2, 2),
            pinch[:, None].to(obj.dtype),
            clearance[:, None],
        ),
        dim=1,
    )
    return {
        "features": features,
        "reach": offset.norm(dim=1),
        "pinch": pinch,
        "lift": lift,
        "object_clearance": clearance,
        "dropped": dropped,
    }
