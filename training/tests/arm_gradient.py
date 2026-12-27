"""Audit standing arm gradients and replay temporary bias changes in Hotfish."""
import argparse

import numpy as np
import torch
from hotfish import direct

from miranda_motor.marker_clips import animation_pose
from miranda_motor.marker_policy import MarkerAgent
from miranda_motor.marker_world import MarkerSimulator
from miranda_motor.pretrain import DEFAULT_ENERGY_WEIGHT, MarkerWindows, WINDOW
from miranda_motor.runner import checkpoint_agent
from miranda_motor.tasks import STAND


@torch.no_grad()
def trial(env, actor, seed, windows=None):
    """Use identical resets and motor noise for each policy. Stop scoring at the first fall."""
    env.seed(seed)
    env.reset(np.arange(env.n), [STAND] * env.n, [0.] * env.n)
    horizon = int(env.task.horizon[0])
    live = torch.ones(env.n, dtype=torch.bool)
    passed = torch.zeros_like(live)
    error, worst, joules, ticks = torch.zeros(4, env.n)
    records, actions = [], []
    for tick in range(horizon):
        raw = actor(env.observe())
        if windows is not None and tick % WINDOW == 0 and tick + WINDOW <= horizon:
            records.append(windows.take_rows(windows.physical_window(env), live))
            actions.append(raw[live])
        _, failed, done, ok = env.step(raw)
        distance = (env.positions() - env.targets(env.task.age)).norm(dim=-1)
        error[live] += distance[live].mean(1)
        worst[live] = distance[live].amax(1)
        joules[live] += env.last_arm_energy[live]
        ticks += live
        passed |= live & ok
        live &= ~(failed | done)
        if not live.any():
            break
    print(f"mean {(error/ticks).mean()*100:.2f} cm, final worst {worst.mean()*100:.2f} cm, "
          f"arms {(joules/(ticks*env.dt)).mean():.1f} W, passed {int(passed.sum())}/{env.n}",
          flush=True)
    if windows is not None:
        return windows.archive(records), torch.cat(actions)


def marker_gradient(windows, batch, actor, arm):
    """Differentiate the actual warm-up objective at measured standing states."""
    bias = actor.feedback[-1].bias
    terms = windows.terms(actor, batch)
    marker, = torch.autograd.grad(terms.marker_mse, bias, retain_graph=True)
    energy, = torch.autograd.grad(DEFAULT_ENERGY_WEIGHT * terms.penalized_power_kw, bias)
    gradient = marker + energy
    tension = 2 * windows.hinges + arm
    delta = torch.zeros_like(bias)
    delta[tension] = .001
    with torch.no_grad():
        plus = windows.loss(lambda x: actor(x) + delta, batch)
        minus = windows.loss(lambda x: actor(x) - delta, batch)
    print(f"Uniform arm tension derivative, marker {marker[tension].sum():.7f}, "
          f"energy {energy[tension].sum():.7f}, total {gradient[tension].sum():.7f}, "
          f"finite difference {(plus-minus)/.002:.7f}", flush=True)
    return gradient


def audit(env, actor):
    windows = MarkerWindows(env)
    print("Sample states", end="  ")
    batch, actions = trial(env, actor, 719, windows)
    gradient = marker_gradient(windows, batch, actor, env.arm)
    arm = env.arm
    tension = 2 * env.j + arm
    channels = torch.cat((arm, env.j + arm, tension))
    descent = -gradient[channels]
    descent = .05 * descent / descent.abs().max().clamp_min(1.e-8)

    # Independent control experiment. Fit only output biases to the settled
    # reference, zero differential drive and 5% common excitation. The mean
    # residual is the exact least-squares bias update on the sampled states.
    q, _ = animation_pose(env.rig, STAND, 0.)
    target = actions.new_zeros(env.actions)
    target[arm] = actions.new_tensor(q[-1])[arm] / env.pairs.span[arm]
    target[tension] = -.9
    fit = target - actions.mean(0)
    bias = actor.feedback[-1].bias
    original = bias.detach().clone()
    with torch.no_grad():
        try:
            for label, indices, change in (
                ("Checkpoint", channels, 0.),
                ("Marker descent", channels, descent),
                ("Fit tension", tension, fit[tension]),
                ("Fit angles", arm, fit[arm]),
                ("Fit all arm outputs", channels, fit[channels]),
            ):
                bias.copy_(original)
                bias[indices] += change
                print(f"{label:22}", end=" ")
                trial(env, actor, 11221)
        finally:
            bias.copy_(original)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", nargs="?", default="runs/markers-energy/latest.pt")
    args = parser.parse_args()
    torch.set_num_threads(1)
    agent, data = checkpoint_agent(args.checkpoint)
    if not isinstance(agent, MarkerAgent) or agent.actor.prior is not None:
        parser.error("Supply a shared marker checkpoint")
    print("Checkpoint update", data.get("update", 0), flush=True)
    device = direct.Device()
    try:
        audit(MarkerSimulator(device, 8, "cpu", 719, noise=.005), agent.actor.eval())
    finally:
        device.wait_idle()


if __name__ == "__main__":
    main()
