"""Heading-relative stance feedback and sole contact history, batched over worlds."""
import math

import torch


LOAD_THRESHOLD_N = 3.
GROUND_CLEARANCE_M = .035
LOAD_FILTER_SECONDS = .035
POSITION_GAIN = .8
VELOCITY_GAIN = .23
STANCE_LIMIT = .20
SENSOR_NAMES = (
    "com_velocity_heading.x", "com_velocity_heading.y",
    *(f"{side}_{patch}_load_div350" for side in ("left", "right") for patch in ("hindfoot", "forefoot")),
    *(f"{side}_foot_velocity_heading.{axis}" for side in ("left", "right") for axis in "xyz"),
    "left_sole_height", "right_sole_height", "left_contact_seconds", "right_contact_seconds",
)


def heading_frame(quaternion):
    """Horizontal axes from pelvis +X, with projected +Y as fallback near vertical."""
    x, y, z, w = quaternion.unbind(-1)
    lateral = torch.stack((1 - 2*(y*y+z*z), 2*(x*y+w*z)), -1)
    alternate = torch.stack((1 - 2*(x*x+z*z), -2*(x*y-w*z)), -1)
    lateral = torch.where(lateral.square().sum(-1, keepdim=True) > 1e-8, lateral, alternate)
    lateral = torch.nn.functional.normalize(lateral, dim=-1)
    forward = torch.stack((-lateral[:, 1], lateral[:, 0]), -1)
    return torch.stack((lateral, forward), -1)


def update_loads(raw, heights, previous, duration, dt):
    # Net self-collision forces on raised sole bodies do not imply ground support.
    grounded = (heights <= GROUND_CLEARANCE_M) & (raw > LOAD_THRESHOLD_N)
    filtered = previous.lerp(raw.clamp_min(0), -math.expm1(-dt/LOAD_FILTER_SECONDS))
    load = torch.where(grounded, filtered, 0.)
    age = torch.where(grounded.any(-1), duration + dt, 0.)
    return load, age


def ankle_response(frame, com, local_velocity, patch_xy, load, commanded_velocity):
    # Patch centres approximate the support location. The solver reports no contact moments.
    total = load.sum((1, 2))
    weights = load / total.clamp_min(1e-8)[:, None, None]
    centre = (patch_xy * weights[..., None]).sum((1, 2))
    displacement = ((com-centre)[:, None] @ frame).squeeze(1)
    error = POSITION_GAIN*displacement + VELOCITY_GAIN*(local_velocity-commanded_velocity)
    # The stance shank receives the opposite of the foot torque. A positive
    # Y error needs negative foot pitch, a positive X error positive foot roll.
    pitch_roll = torch.stack((-error[:, 1], error[:, 0]), -1).clamp(-STANCE_LIMIT, STANCE_LIMIT)
    return weights.sum(2)[:, :, None] * pitch_roll[:, None]
