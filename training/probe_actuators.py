"""Inspect Miranda's commanded torques without stepping the simulation.

Place beside the training/ directory and run in the trainer's Python environment.
    python probe_actuators.py
    python probe_actuators.py --sweep > torques.csv

The sweep samples both antagonists independently at 0.01 intervals, including
their limiting values. Each row is a separate static experiment at zero rate.
Angles and torques use the rig's signs. Positive torque increases joint angle.
The results exclude gravity, joint reactions, contacts and any other forces
from the physics solver. They describe motor commands, not reachable poses.
"""
import argparse
import csv
import math
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from training import body


def fixture():
    # Only the names, axes and actuator settings matter for these probes.
    # Supply non-degenerate landmarks so Body uses its real motor definitions.
    bind = {"spine05": (0, 0, 1.03), "head": (0, 0, 1.60)}
    for side, sign in (("L", 1), ("R", -1)):
        for name, x, z in [
            ("upperleg01", .09, 1.), ("lowerleg01", .09, .56), ("foot", .09, .085),
            ("toe1-1", .09, .03), ("shoulder01", .10, 1.47), ("upperarm01", .21, 1.47),
            ("lowerarm01", .30, 1.17), ("wrist", .33, .90), ("finger3-1", .35, .80),
        ]:
            bind[f"{name}.{side}"] = (sign*x, -.15 if name == "toe1-1" else 0., z)
    rig = body.Body({k: np.asarray(v) for k, v in bind.items()})
    rig.model = SimpleNamespace(compile=lambda *args, **kwargs: None)
    return rig


class CommandCaptured(Exception):
    """Stop on the first feedback tick, before Hotfish integration."""


class Probe:
    def __init__(self, task, rig, flex, extend):
        n = flex.numel()
        # Skip GPU allocation and reset. Keep the task's actual constructor
        # so that changes to the actuator parameters appear in the results.
        with patch.object(body.tensor, "Tensor", return_value=None), patch.object(task, "reset"):
            env = task(None, rig, n, place="cpu")
        self.env = env
        self.index = {name: i for i, (name, _, _) in enumerate(rig.joints)}
        pose = np.column_stack((rig.centers, rig.rest_rotation.as_quat()))
        pose[:, 1] = 0.  # COM over the midpoint of the soles
        env.poses = env.constant(pose).unsqueeze(0).expand(n, -1, -1)
        env.root = env.poses[:, 0, 3:]
        env.work_j = torch.zeros(n)
        env.joint = torch.zeros(n, len(rig.joints), 2)
        self.pair = torch.stack((flex, extend), 1)
        env.apply_torque = self.capture

    def capture(self, cmd, dt):
        raise CommandCaptured(cmd * self.env.max_torque)

    def torque(self, name, degrees, speed_y=0.):
        env = self.env
        i = self.index[name]
        env.joint.zero_()
        env.joint[:, i, 0] = math.radians(degrees)
        env.activation = torch.full((env.batch, env.body.actions), .25)
        env.activation[:, 2*i:2*i+2] = self.pair
        com, _ = env.support_state()
        env.previous_com = com - speed_y * (body.DT / 3)
        env.com_speed = torch.full_like(com, speed_y)
        try:
            env.step(env.activation.clone())  # settled activation, no filter transient
        except CommandCaptured as captured:
            return captured.args[0][:, i]
        raise RuntimeError("No motor command reached apply_torque")


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sweep", action="store_true", help="Write one-degree torque ranges as CSV to stdout")
    args = parser.parse_args()
    torch.set_num_threads(1)
    rig = fixture()
    values = torch.linspace(0, 1, 101)
    flex, extend = torch.cartesian_prod(values, values).T
    # Extra rows for the neutral knee and matched ankle tests.
    flex = torch.cat((flex, torch.tensor([.30, .25])))
    extend = torch.cat((extend, torch.tensor([.20, .25])))
    tasks = (body.Standing, body.Crouching)
    probes = [Probe(task, rig, flex, extend) for task in tasks]
    # Sample inside the uploaded rig's limits. Update these if limits change.
    joints = [("lowerleg01.L", 1, 143), ("upperleg01.L", -1, 103),
              ("lowerarm01.L", -1, 114), ("upperarm01.L", -1, 108)]
    if args.sweep:
        writer = csv.writer(sys.stdout, lineterminator=chr(10))
        writer.writerow(["task", "joint", "angle_deg", "min_Nm", "max_Nm"])
        for task, p in zip(tasks, probes):
            for name, sign, stop in joints:
                for angle in range(stop + 1):
                    tau = p.torque(name, sign*angle)[:-2]
                    writer.writerow([task.label, name, sign*angle, f"{tau.min():.6f}", f"{tau.max():.6f}"])
        return

    print("Static motor torque in N m, sampled over 10,201 antagonist pairs")
    print(f"{'Joint':<16}{'Angle (deg)':>12}{'Standing [min, max]':>24}{'Crouch [min, max]':>24}")
    for name, sign, _ in joints:
        for angle in (0, 5, 6, 14, 15, 30, 90):
            row = f"{name:<16}{sign*angle:>12}"
            for p in probes:
                tau = p.torque(name, sign*angle)[:-2]
                row += f"    [{tau.min():+8.2f}, {tau.max():+8.2f}]"
            print(row)
    print()
    for task, p in zip(tasks, probes):
        knee = p.torque("lowerleg01.L", 0)[-2]
        ankle = [p.torque("foot.L", 0, speed_y=v)[-1].item() for v in (0., 1.)]
        print(f"{task.label}, neutral knee (.30, .20) = {knee:+.2f} N m")
        print(f"{task.label}, neutral ankle (.25, .25) at 0 and +1 m/s along Y = {ankle[0]:+.2f}, {ankle[1]:+.2f} N m")


if __name__ == "__main__":
    main()
