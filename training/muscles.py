"""Normalized rigid-tendon muscles. Joint angles are radians and positive velocity lengthens a muscle."""
from dataclasses import dataclass
import math

import torch


@dataclass(frozen=True)
class Curves:
    activation_seconds: float = .0607304264
    length_width: float = .60
    velocity_gain: float = .35
    velocity_scale: float = 2.
    passive_threshold: float = .25
    passive_gain: float = 1.6


CURVES = Curves()
FEEDBACK_HZ = 180
SUBSTEPS = 8
MIN_KNEE_GAP = math.radians(15)
# Hotfish joint limits are compliant. Engage early enough to absorb a loaded landing.
KNEE_STOP_ALLOWANCE = math.radians(8)
# Sagittal hip–knee–ankle openings in miranda.blend, for the asset-free torque probe.
BIND_KNEE_OPENINGS = tuple(map(math.radians, (170.88296378428723, 170.8829618815859)))
# Stop angles in the pelvis frame. Reserve travel for compliant stops under impact.
SPINE_LIMITS = {name: tuple(map(math.radians, angles)) for name, angles in (
    ("spine05", (-20, 32)), ("spine_roll", (-16, 16)), ("spine_twist", (-22, 22)))}
LEGACY_SPINE_LIMITS = {"spine05": (-.55, .65), "spine_roll": (-.40, .40), "spine_twist": (-.55, .55)}
SPINE_GAIN = 1.8
MAX_REFLEX = .25
INITIAL_ACTIVATION = .25


@dataclass(frozen=True)
class Hinge:
    name: str
    limits: tuple[float, float]
    cap: float
    strain_per_rad: float = .20
    neutral: float = 0.


def posture_hinges(shoulder_angles=(.7252594193983067, .7252595184886279), *, knee_limits=None, balance=True, legacy_spine=False):
    """The asset-free probe uses the shoulder and knee angles measured in Miranda’s bind pose."""
    limits = LEGACY_SPINE_LIMITS if legacy_spine or not balance else SPINE_LIMITS
    hinges = [Hinge("spine05", limits["spine05"], 140.)]
    if balance:
        hinges.extend((Hinge("spine_roll", limits["spine_roll"], 100.), Hinge("spine_twist", limits["spine_twist"], 75.)))
    if knee_limits is None:
        knee_limits = [angle - MIN_KNEE_GAP - KNEE_STOP_ALLOWANCE for angle in BIND_KNEE_OPENINGS]
    for side, hang, flexion_limit in zip(("L", "R"), shoulder_angles, knee_limits, strict=True):
        hang = float(hang)
        for name, limits, cap, strain, neutral in (
                ("upperleg01", (-1.8, .8), 155., .2, 0.), ("lowerleg01", (-.12, float(flexion_limit)), 140., .2, 0.),
                ("foot", (-.65, .65), 105., .3, 0.), ("shoulder01", (-1.3, hang+.15), 30., .2, hang),
                ("upperarm01", (-1.9, 1.2), 36., .2, 0.), ("lowerarm01", (-2., .15), 22., .2, 0.)):
            if balance and name == "upperleg01":
                hinges.extend((Hinge(f"hip_abduction.{side}", (-.40, .85), 115.),
                               Hinge(f"hip_rotation.{side}", (-.55, .55), 65.)))
            hinges.append(Hinge(f"{name}.{side}", limits, cap, strain, float(neutral)))
            if balance and name == "foot":
                hinges.extend((Hinge(f"ankle_roll.{side}", (-.40, .40), 65., .3),
                               Hinge(f"toe1-1.{side}", (-.75, .35), 24., .3)))
    return tuple(hinges)


@dataclass(frozen=True)
class Geometry:
    q0: torch.Tensor
    cap: torch.Tensor
    S: torch.Tensor
    C: torch.Tensor

    @classmethod
    def paired(cls, hinges, device="cpu", dtype=torch.float32):
        def vector(values):
            return torch.tensor(values, device=device, dtype=dtype)
        cap = vector([h.cap for h in hinges])
        strain = vector([h.strain_per_rad for h in hinges])
        signs = vector([1., -1.] * len(hinges))
        pairs = torch.eye(len(hinges), device=device, dtype=dtype).repeat_interleave(2, dim=1) * signs
        return cls(vector([h.neutral for h in hinges]), cap, strain[:, None]*pairs, cap[:, None]*pairs)

    def command(self, raw):
        return (raw / self.cap).clamp(-1, 1)


def reset_activation(a, lanes=slice(None)):
    a[lanes] = INITIAL_ACTIVATION


def muscle_step(q, qd, a, u, q0, S, C, dt, curves=CURVES, *, speed_scale=1., stretch_gain=None, hold_strain=None, stretch_width=.02):
    alpha = -math.expm1(-dt / curves.activation_seconds)
    activation = a + alpha * (u.clamp(0, 1) - a)
    strain = -(q - q0) @ S
    speed = -qd @ S
    length_factor = torch.exp(-(strain / curves.length_width).square())
    speed_factor = 1. + curves.velocity_gain * speed_scale * torch.tanh(speed / curves.velocity_scale)
    passive = curves.passive_gain * torch.relu(strain-curves.passive_threshold).square()
    active = activation * length_factor * speed_factor
    if stretch_gain is not None:
        active = active * (1 + stretch_gain*torch.tanh((strain-hold_strain)/stretch_width))
    raw = (active + passive) @ C.T
    return activation, strain, speed, active, passive, raw
