"""Measure signed torque envelopes or hold a calibrated load with a free Hotfish hinge."""
import argparse
import csv
import math
import struct
import sys

import torch

from .muscles import FEEDBACK_HZ, SUBSTEPS, Geometry, muscle_step, posture_hinges


def sweep(hinges):
    for h in hinges:
        # Include exact endpoints as well as every integer degree in the physical range.
        low, high = map(math.degrees, h.limits)
        angles = sorted({low, high, *range(math.ceil(low), math.floor(high)+1)})
        g = Geometry.paired([h], dtype=torch.float64)
        q = torch.deg2rad(torch.tensor(angles, dtype=g.q0.dtype)).repeat_interleave(2)[:, None]
        a = torch.eye(2, dtype=q.dtype).repeat(len(angles), 1)
        *_, raw = muscle_step(q, torch.zeros_like(q), a, a, g.q0, g.S, g.C, 1/FEEDBACK_HZ)
        demands = raw.reshape(-1, 2)
        applied = (g.command(raw)*g.cap).reshape(-1, 2)
        for angle, (upper, lower), demand in zip(angles, applied.tolist(), demands):
            yield (h.name, angle, lower, upper, h.cap, demand.abs().max().item(),
                   (demand.abs() > h.cap).double().mean().item())


def hinge_trials():
    from hotfish import direct, physics

    dt = 1/FEEDBACK_HZ
    device = direct.Device()
    model = physics.Model(gravity=(0, 0, 0))
    arm = model.add_rigid(physics.Box((.1, .1, 1.)), mass=3., position=(0, 0, 0))
    joint = model.add_joint(physics.JointType.HINGE, None, arm, (0, 0, 0), (1, 0, 0))
    # A second coaxial fixture motor applies the disturbance independently. Both
    # anchors coincide with the centre of mass; neither restrains axial rotation.
    load = model.add_joint(physics.JointType.HINGE, None, arm, (0, 0, 0), (1, 0, 0))
    elbow = next(h for h in posture_hinges() if h.name == "lowerarm01.L")
    model.add_motor(joint, elbow.cap)
    model.add_motor(load, 5.)
    world = model.compile(device)
    def joint_state():
        view = world.joint_state(joint)
        return struct.unpack("=2f", view.buffer.get_data(view.offset, view.byte_size))

    inertia = 3*(.1**2+1.**2)/12
    for sign in (-1, 1):
        world.reset()
        world.set_motor_commands([.5*sign, 0.])
        world.step(dt, substeps=SUBSTEPS)
        _, rate = joint_state()
        measured = inertia*rate/dt
        if abs(measured-sign*elbow.cap*.5) > .05*elbow.cap:
            raise AssertionError(f"Free hinge inferred {measured} Nm for command {sign*.5}")

    g = Geometry.paired([elbow])
    for sign in (-1, 1):
        world.reset()
        target = -math.pi/2
        quat = (math.sin(target/2), 0., 0., math.cos(target/2))
        world.set_rigid_state(arm, physics.Pose((0, 0, 0), quat))
        world.set_motor_commands([0., 0.])
        world.step(dt, substeps=SUBSTEPS)
        activation = torch.zeros(1, 2)
        integral, saturated = 0., 0
        errors = []
        for tick in range(5*FEEDBACK_HZ):
            angle, rate = joint_state()
            error = target-angle
            integral = max(-.5, min(.5, integral+dt*error))
            request = max(-1., min(1., (36*error-5*rate+32*integral)/elbow.cap))
            excitation = torch.tensor([[max(0., request), max(0., -request)]])
            activation, *_, raw = muscle_step(torch.tensor([[angle]]), torch.tensor([[rate]]), activation,
                                              excitation, g.q0, g.S, g.C, dt)
            world.set_motor_commands([g.command(raw).item(), float(sign)])
            world.step(dt, substeps=SUBSTEPS)
            if tick >= 3*FEEDBACK_HZ:
                errors.append(math.degrees(joint_state()[0]-target))
                saturated += int(raw.abs().item() > elbow.cap)
        yield (5*sign, max(map(abs, errors)), math.sqrt(sum(x*x for x in errors)/len(errors)), saturated/len(errors))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--sweep", action="store_true")
    modes.add_argument("--load", action="store_true")
    args = parser.parse_args()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    if args.sweep:
        writer.writerow(("joint", "angle_deg", "min_Nm", "max_Nm", "capacity_Nm", "peak_raw_Nm", "saturated_fraction"))
        writer.writerows(sweep(posture_hinges()))
    else:
        writer.writerow(("external_Nm", "peak_error_deg", "rms_error_deg", "saturated_fraction"))
        writer.writerows(hinge_trials())


if __name__ == "__main__":
    main()
