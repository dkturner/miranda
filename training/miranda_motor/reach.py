"""Offline reference for acquiring the free object with the left hand.

The schedule generates joint angles and a small load estimate for imitation.
It never changes the live object, creates a constraint or runs at policy time.
"""

import numpy as np

from .hands import BLOCK, BLOCK_MASS, HALF_SPAN, PAD


def _ramp(phase, start, stop):
    u = np.clip((phase - start) / (stop - start), 0.0, 1.0)
    return u**3 * (10 - 15 * u + 6 * u**2)


def grasp_targets(rig, elapsed, difficulty, object_y_offset):
    """Return [frames, joints] bind-relative angles and extra torque / capacity.

    Inputs broadcast across frames. Time is in seconds, forward displacement
    from the nominal block centre is negative Y, and difficulty is in [0, 1].
    Arm gravity is already accounted for by the clip builder. Only the added
    object weight and sustained squeeze are estimated here.
    """
    time, d, dy = (
        x.reshape(-1)
        for x in np.broadcast_arrays(
            np.asarray(elapsed, float),
            np.clip(difficulty, 0.0, 1.0),
            np.asarray(object_y_offset, float),
        )
    )
    phase = time / (3 + 3 * d)
    q = np.zeros((time.size, len(rig.joints)))
    drive = np.zeros_like(q)
    side, shoulder, elbow, wrist, thumb, fingers = (
        rig.index(name + ".L")
        for name in (
            "shoulder01",
            "upperarm01",
            "lowerarm01",
            "wrist",
            "finger1-1",
            "finger3-1",
        )
    )
    # On this rig the last three arm hinges are parallel X axes. Keep shoulder
    # abduction at bind, so X stays constant. Represent Y,Z as a complex number.
    s, e, w = (rig.anchors[j] for j in (shoulder, elbow, wrist))
    upper = (e - s) @ [0, 1, 1j]
    lower = (w - e) @ [0, 1, 1j]
    bind = upper + lower

    # A small rearward bias preserves finger overlap at the farthest targets.
    # Reach the top portion of the box if limited by elbow extension.
    forward = 0.78 * dy
    reach_radius = abs(upper + lower * np.exp(1j * (rig.limits[elbow][1] - 0.03)))
    z_limit = -np.sqrt(np.maximum(0.0, reach_radius**2 - (bind.real + forward) ** 2))
    dyz = forward + 1j * np.maximum(0.0, z_limit - bind.imag)
    target = bind + dyz * _ramp(phase, 0.01, 0.22)
    # Leave a 24 mm margin for compliance above the required lift threshold.
    dz = np.where(d > 0, 0.06 + 0.08 * d + 0.024, 0.0)
    target += 1j * dz * _ramp(phase, 0.36, 0.70)

    # Cosine rule, retaining the flexed-elbow solution through the entire clip.
    cosine = (abs(target) ** 2 - abs(upper) ** 2 - abs(lower) ** 2) / (2 * abs(upper) * abs(lower))
    q[:, elbow] = -np.arccos(np.clip(cosine, -1.0, 1.0)) - np.angle(lower / upper)
    q[:, shoulder] = np.angle(target / (upper + lower * np.exp(1j * q[:, elbow])))
    q[:, wrist] = -(q[:, shoulder] + q[:, elbow])

    # Angle at which the two inside distal corners meet the sides of the box.
    half = PAD[0] / 2
    contact = np.arcsin((HALF_SPAN - BLOCK[0] / 2) / np.hypot(PAD[2], half)) - np.arctan2(
        half, PAD[2]
    )
    close = _ramp(phase, 0.22, 0.30)
    aperture = -0.065 * _ramp(phase, 0.0, 0.08) * (1 - close) + contact * close
    q[:, thumb] = q[:, fingers] = aperture
    drive[:, thumb] = drive[:, fingers] = 0.20 * _ramp(phase, 0.27, 0.33)

    # Torque about each axis from carrying the additional point mass.
    load = BLOCK_MASS * 9.81 * _ramp(phase, 0.345, 0.39) * (d > 0)
    block = rig.centers[rig.object_id]
    y = block[1] + dy - s[1]
    elbow_y = (upper * np.exp(1j * q[:, shoulder])).real
    drive[:, side] = -(block[0] - s[0]) * load / rig.caps[side]
    drive[:, shoulder] = y * load / rig.caps[shoulder]
    drive[:, elbow] = (y - elbow_y) * load / rig.caps[elbow]
    drive[:, wrist] = (y - target.real) * load / rig.caps[wrist]
    return q, drive
