"""Check the level-zero IK walk against the rig, muscle dynamics and Hotfish."""
import argparse

import numpy as np
import torch

from miranda_motor.marker_clips import animation_pose
from miranda_motor.muscle import DT, Pairs
from miranda_motor.rig import Rig
from miranda_motor.tasks import WALK
from miranda_motor.recruitment import dynamics, solve_frame, recruitment


def momentum(env):
    total = np.zeros((env.n, 3))
    for lane in range(env.n):
        for i, mass in enumerate(env.rig.masses[:env.rig.human]):
            velocity = env.solver.rigid_velocity(env.rig.handles[i], lane)
            total[lane] += mass * np.frombuffer(velocity.buffer.get_data(velocity.offset, 12), dtype="f")
    return total


def pulse(env, raw, hip, reference, drive):
    raw[:, hip] = reference
    raw[:, env.j + hip] = drive
    raw[:, 2*env.j + hip] = 0.


@torch.no_grad()
def rollout(env, actor, test):
    """Two independent interventions, each compared to the unmodified policy."""
    env.seed(2851)
    env.reset(np.arange(env.n), [WALK]*env.n, [0.]*env.n)
    left = env.rig.index("hip_abduction.L")
    right = env.rig.index("hip_abduction.R")
    joints = ["foot.L", "foot.R", "lowerleg01.L", "lowerleg01.R", "hip_abduction.L"]
    drives = [env.j + env.rig.index(name) for name in joints]
    # Constant offsets selected on seed 713 to match COM momentum at 0.20 s.
    offsets = torch.tensor([.02473, -.87491, -.10256, .17165, -.26683])
    start = momentum(env)
    hip_impulse = torch.zeros(env.n)
    activation = torch.zeros(env.n, 2)
    for tick in range(60):
        raw = actor(env.observe())
        if test == "launch" and tick < 12:
            pulse(env, raw, right, .4, 1.84833)
            raw[:, drives] += offsets
        if test == "stance" and 25 <= tick < 35:
            pulse(env, raw, left, 1., 1.)
        _, failed, _, _ = env.step(raw)
        if failed.any():
            print(test, "first failure at tick", tick + 1)
            break
        if tick == 11:
            ground = momentum(env) - start + [0, 0, float(env.mass.sum()) * 9.81 * 12 * DT]
            print(test, "launch impulse mean, SD (N s, X left, Y back, Z up)",
                  ground.mean(0).round(3), ground.std(0).round(3))
            print("Mean marker distance at 0.20 s (m)",
                  round(float((env.positions()-env.targets(env.task.age)).norm(dim=-1).mean()), 4))
        if 25 <= tick < 35:
            hip_impulse += env.last_torque[:, left]*DT
            activation += env.pairs.active[:, left]/10
        if tick == 34:
            print(test, "left hip impulse (N m s)", round(float(hip_impulse.mean()), 3),
                  "mean activation (+/-)", activation.mean(0).numpy().round(3))
        if tick == 59:
            print(test, "mean pelvis travel at 1 s (m)", round(float(env.state["forward"].mean()), 4),
                  "mean steps", float(env.task.step_count.float().mean()))


def main(checkpoint):
    from hotfish import direct
    from miranda_motor.marker_world import MarkerSimulator
    from miranda_motor.runner import checkpoint_agent
    from miranda_motor.walk_starts import StrideStarts

    torch.set_num_threads(1)
    rig = Rig()
    q, root = animation_pose(rig, WALK, 0.)
    # Skip both ends where differentiating COM and angular momentum is one-sided.
    frames = np.arange(3, len(q)-3)
    fields = dynamics(rig, q, root)
    pairs = Pairs(rig, 1, "cpu")
    goal = q[:-1] + np.diff(q, axis=0)/pairs.filter
    assert np.all((goal >= pairs.lo.numpy()+.015) & (goal <= pairs.hi.numpy()-.015))
    assert np.all(abs(np.diff(q, axis=0)) <= pairs.rate.numpy()*DT)
    assert np.max(abs(q - rig.neutral)) < 1.45  # No passive torque in this clip.
    print("Maximum IK joint speed (rad/s)", np.max(abs(np.gradient(q, DT, axis=0))))
    for gap in (.003, .002, .001):
        solutions = [solve_frame(rig, fields, f, gap) for f in frames]
        missing = sum(t is None for t in solutions)
        print("Sole tolerance (mm)", gap*1000, "infeasible ground wrenches", missing, "of", len(frames))
    if missing:
        raise ValueError("The 1 mm support assumption cannot sustain this clip")
    torque = np.stack(solutions)
    fraction = abs(torque)/rig.caps
    i, j = np.unravel_index(fraction.argmax(), fraction.shape)
    print("Peak instantaneous fraction", fraction[i,j], rig.joints[j][0], "frame", frames[i],
          "torque (N m)", torque[i,j], "cap", rig.caps[j])
    left = rig.index("hip_abduction.L")
    stance = (frames >= 25) & (frames < 35)
    print("Left stance hip impulse (N m s)", torque[stance, left].sum()*DT)
    _, active, _, _ = recruitment(rig, q, root)
    print("One fitted stance activation (+/-)", active[frames[stance], left].mean(0))
    velocity = StrideStarts(rig).vel[12]
    mass = np.asarray(rig.masses[:rig.human])
    target = mass @ velocity + [0, 0, mass.sum()*9.81*12*DT]
    print("Target launch impulse from rest (N s)", target, "1 s pelvis travel (m)", -root[60,1], flush=True)
    agent, data = checkpoint_agent(checkpoint)
    print("Checkpoint update", data["update"], flush=True)
    dev = direct.Device()
    try:
        env = MarkerSimulator(dev, 8, "cpu", seed=2851, noise=0.)
        for test in ("policy", "launch", "stance"):
            rollout(env, agent.actor.eval(), test)
    finally:
        dev.wait_idle()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", nargs="?", default="runs/markers-energy/latest.pt")
    main(parser.parse_args().checkpoint)
