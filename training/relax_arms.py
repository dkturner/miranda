"""One-time gradient fit of standing arm drive, followed by paired physics trials."""
import argparse
from pathlib import Path

import torch

from .full_checkpoint import load_policy, read_student, save
from .full_cli import check_asset, hardware, log
from .full_env import FreeStanding
from .full_eval import evaluate, validation_starts


@torch.no_grad()
def standing_samples(env, actor, seed, noise):
    env.reset(validation_starts(env.batch, seed))
    rng = torch.Generator(device=env.place).manual_seed(seed)
    alive = torch.ones(env.batch, device=env.place, dtype=torch.bool)
    states, masks = [], []
    for _ in range(120):
        obs = env.observe().clone()
        mean, _ = actor(obs)
        _, fall = env.act(mean, noise, rng)
        alive = alive & env.valid & ~fall
        states.append(obs)
        masks.append(alive)
    return torch.stack(states)[torch.stack(masks)]


def fit_arm_biases(actor, observations, arm_joints, retain):
    """Fit twelve output biases; preserve state-dependent balance responses."""
    if not 0 <= retain <= 1 or not len(observations):
        raise ValueError("Expected standing observations and a retained fraction in [0, 1]")
    joints = arm_joints.nonzero().flatten()
    if len(joints) != 6:
        raise ValueError("Expected six arm and shoulder hinges")
    channels = torch.cat((21 + joints, 44 + joints))
    bias = actor.linear.bias
    with torch.no_grad():
        original = actor(observations)[0].index_select(1, channels)
        target = retain * original
        scale = actor.scale.index_select(0, channels)
        initial = bias.index_select(0, channels)
    # The output is affine in this bias. Reuse the frozen part of the forward
    # pass so the fit needs neither repeated physics nor a second actor.
    optimizer = torch.optim.SGD([bias], lr=1.)
    for _ in range(45):
        delta = bias.index_select(0, channels) - initial
        error = (original - target) / scale + delta
        loss = error.square().mean()
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite arm fit")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    optimizer.zero_grad(set_to_none=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--retain", type=float, default=.10, help="Target fraction of the source arm drive")
    parser.add_argument("--seed", type=int, default=81347)
    parser.add_argument("--lanes", type=int, default=32)
    parser.add_argument("--backend", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a fresh output path for the fitted policy")
    if args.lanes < 1 or not 0 <= args.retain <= 1:
        parser.error("Expected positive lanes and --retain in [0, 1]")
    torch.set_num_threads(1)
    obj = read_student(args.checkpoint)
    args.asset = None
    check_asset(obj, args)
    controls = obj.get("controls", obj.get("settings", {}))
    noise = controls.get("noise", .5)
    ticks = controls.get("eval_ticks", 600)
    pushes = obj.get("settings", {}).get("pushes", False)
    device, body, place = hardware(obj["layout"], args, False)
    try:
        env = FreeStanding(device, body, args.lanes, obj["layout"], place)
        actor = load_policy(obj, place)
        observations = standing_samples(env, actor, args.seed, noise)
        test_seed = args.seed + 1
        starts = validation_starts(args.lanes, test_seed)

        def assess():
            return evaluate(env, actor, starts, ticks, noise, test_seed, pushes, arm_posture=True)

        before = assess()
        log("original", **before)
        fit_arm_biases(actor, observations, env.stance.arm_joints, args.retain)
        after = assess()
        log("fitted", **after)
        report = dict(source=str(args.checkpoint), source_update=obj["update"], retained_target=args.retain,
                      seed=args.seed, samples=len(observations), original=before, fitted=after)
        fitted = {key: obj[key] for key in ("format", "layout", "imitation", "settings", "controls") if key in obj}
        fitted.update(model=actor.state_dict(), phase="arm_fit", update=0, arm_fit=report, evaluation=after)
        save(fitted, args.output)
        log("saved", path=str(args.output))
    finally:
        device.wait_idle()


if __name__ == "__main__":
    main()
