"""Antagonistic, finite-rate contractile pairs in joint coordinates."""

import math

import torch

HZ = 60
INNER = 3
SUBSTEPS = 8
DT = 1 / HZ


def excitation(drive, tension):
    """Convert differential and common drive to positive and negative excitation."""
    common = (.5 + .5 * tension).clamp(0., 1.)
    differential = drive.tanh() * torch.minimum(common, 1. - common)
    return torch.stack((common + differential, common - differential), dim=-1)


def recruitment_command(reference, desired):
    """Encode a solved antagonist pair in the actor's bounded command space."""
    positive, negative = desired.unbind(-1)
    common = (positive + negative) * .5
    scale = torch.minimum(common, 1. - common)
    fraction = (positive - negative) * .5 / scale.clamp_min(1.e-7)
    # A fully unilateral command is the finite-precision limit of tanh.
    drive = torch.atanh(fraction.clamp(-.999999, .999999))
    return torch.cat((reference, drive, 2*common - 1), dim=1)


class Pairs:
    def __init__(self, rig, n, device):
        const = lambda x: torch.as_tensor(x, dtype=torch.float32, device=device)
        self.width = len(rig.joints)
        shape = n, self.width
        self.lo, self.hi = const(rig.limits).T
        self.neutral = const(rig.neutral)
        self.capacity = const(rig.caps)
        self.active = torch.zeros(*shape, 2, device=device)
        self.exc = torch.zeros_like(self.active)
        self.pull = torch.zeros_like(self.active)
        self.reference = torch.zeros(*shape, device=device)
        self.last = torch.zeros(n, 3 * self.width, device=device)
        self.alpha = 1.0 - math.exp(-DT / INNER / 0.045)
        self.filter = 1.0 - math.exp(-DT / 0.045)
        self.rate = const([10.0 if name.startswith("finger") else 6.0 for name, _, _ in rig.joints])
        self.stretch = const(
            [
                0.17
                if name.startswith(("finger", "wrist", "ankle_roll", "toe1-1", "foot"))
                else 0.10
                for name, _, _ in rig.joints
            ]
        )
        self.vscale = const(
            [
                0.10
                if name.startswith(("finger", "wrist", "ankle_roll", "toe1-1", "foot"))
                else (0.25 if name.startswith(("shoulder", "upperarm", "lowerarm")) else 1.0)
                for name, _, _ in rig.joints
            ]
        )
        for i, (name, *_) in enumerate(rig.joints):
            if name.startswith("wrist"):
                self.vscale[i] = 2.2
            if name.startswith("finger"):
                self.vscale[i] = 0.66
            if name.startswith("hip_rotation"):
                self.vscale[i] = 0.22
                self.stretch[i] = 0.38
            if name.startswith("foot"):
                self.stretch[i] = 2.0
            if name.startswith(("lowerleg", "upperleg", "foot")):
                self.rate[i] = 15.0
            if name.startswith("toe1-1"):
                self.stretch[i] = 0.7
        # Span is expressed per joint, in radians per unit raw policy output.
        self.span = ((self.hi - self.lo) * 0.45).clamp(0.4, 1.1)
        self.sign = const([1.0, -1.0])

    def reset(self, ids, measured):
        self.active[ids] = 0.0
        self.exc[ids] = 0.0
        self.pull[ids] = 0.0
        self.last[ids] = 0.0
        self.reference[ids] = measured

    def targets(self, reference, raw, noise):
        # Independent policy channels. The pair mean controls the available
        # co-contraction. Zero common drive permits complete release.
        q, d, c = raw.chunk(3, dim=1)
        goal = (self.span * q).clamp(self.lo + 0.015, self.hi - 0.015)
        delta = (goal - reference) * self.filter
        reference = reference + delta.clamp(-self.rate * DT, self.rate * DT)
        exc = (excitation(d, c) + noise).clamp(0., 1.)
        return reference, exc

    def set_target(self, raw, noise):
        self.reference, self.exc = self.targets(self.reference, raw, noise)
        self.last.copy_(raw)

    def contraction(self, reference, active, q, qd):
        # A positive error stretches the positive-torque muscle. When
        # activation vanishes there is no reference-directed force.
        strain = (reference - q) / self.stretch
        length = torch.exp(-((q - self.neutral) / 3.0).square())
        factor = 1.0 + 0.55 * strain.tanh()[..., None] * self.sign
        shortening = 1.0 - 0.32 * self.vscale[..., None] * (qd / 10.0).tanh()[..., None] * self.sign
        pull = active * length[..., None] * factor * shortening
        # Passive tissue at extreme travel only. Strength is independent of activation.
        excursion = q - self.neutral
        passive = -0.18 * torch.relu(excursion.abs() - 1.45).square() * excursion.sign()
        cmd = (pull[..., 0] - pull[..., 1] + passive).clamp(-1.0, 1.0)
        # Maintenance cost charges both opposing pulls, including static holds.
        watts = 0.4 * pull.sum(-1) * self.capacity
        return cmd, watts, pull

    def active_work(self, pull, delta_angle):
        """Gross active mechanical work per joint (J), including resisted motion.

        The two moment arms have opposite signs. Multiplying each active torque
        by its angular excursion before summing charges both during co-contraction.
        Passive joint-limit torque does not consume muscle energy.
        """
        return pull.sum(-1) * self.capacity * delta_angle.abs()

    def forces(self, joint):
        self.active.lerp_(self.exc, self.alpha)
        cmd, watts, self.pull = self.contraction(self.reference, self.active, *joint.unbind(-1))
        return cmd, watts
