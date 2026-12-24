"""Training, evaluation, portable actor checkpoints and deterministic playback."""

import copy
import json
from itertools import count
import os
import time
from pathlib import Path

import numpy as np
import torch
from hotfish import direct

from . import ppo
from .course import NAMES, Course
from .policy import N_ACTIONS, N_OBS, SCHEMA, Agent
from .world import Simulator


def save(data, path):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".writing")
    torch.save(data, tmp)
    os.replace(tmp, path)


def portable(agent, kind, **metadata):
    return dict(schema=SCHEMA, actor=agent.actor.state_dict(), kind=kind, **metadata)


def load(path, agent):
    data = torch.load(path, weights_only=True, map_location="cpu")
    if data.get("schema") == "miranda-motor-1":
        from .migration import upgrade_v1

        upgrade_v1(data, agent)
    if data.get("schema") != SCHEMA:
        raise ValueError("Incompatible checkpoint. This trainer uses its own rig and action order.")
    agent.actor.load_state_dict(data["actor"])
    return data


def initialise(path, seed):
    from .clips import initialise as fit

    if Path(path).exists():
        raise FileExistsError(path)
    torch.manual_seed(seed)
    agent = Agent()
    errors = fit(agent.actor)
    save(portable(agent, "initial", seed=seed, fit_rmse=errors), path)
    print(json.dumps(dict(path=str(path), worst_clip_raw_rmse=errors)), flush=True)


@torch.no_grad()
def evaluate(actor, env, skill, d, seed, energy):
    """Score each lane once. A fallen lane cannot re-enter its trial."""
    env.seed(seed)
    n = env.n
    ids = np.arange(n)
    env.reset(ids, [skill] * n, [d] * n)
    live = torch.ones(n, dtype=torch.bool, device=env.place)
    totals = torch.zeros(n, device=env.place)
    joules = totals.clone()
    arms = totals.clone()
    result = {}
    for _ in range(int(env.task.horizon.max())):
        r, f, end, ok = env.step(actor(env.observe()))
        totals += ppo.reward(env, r, f, ok, energy) * live
        joules += env.last_energy * live
        arms += env.last_arm * live
        stop = live & (f | end)
        done_ids = ids[(f | end).cpu().numpy()]
        if len(done_ids):
            secs = env.task.age * env.dt
            measures = dict(
                success=ok.float(),
                failed=f.float(),
                invalid=env.bad.float(),
                seconds=secs,
                reward_per_s=totals / secs,
                power_proxy=joules / secs,
                arm_hold_proxy=arms / secs,
                **env.task.metrics(),
                **env.extension.metrics(),
            )
            for k, v in measures.items():
                result[k] = torch.where(stop, v, result.get(k, torch.zeros_like(v)))
            live &= ~stop
            if not live.any():
                break
            # Reset inactive lanes so a failed body never injects NaNs.
            env.reset(done_ids, [0] * len(done_ids), [0.0] * len(done_ids))
    if live.any():
        raise RuntimeError("Task did not supply a terminal verdict")
    return dict(
        skill=NAMES[skill],
        level=d,
        seed=seed,
        lanes=n,
        **{k: float(v.mean()) for k, v in result.items()},
    )


def inference(checkpoint, device, skill, level, seed):
    env = Simulator(device, 1, seed=seed)
    model = Agent()
    load(checkpoint, model)
    actor = model.actor.to(env.place).eval()
    env.seed(seed)
    env.reset([0], [skill], [level])

    return env, policy_step(env, actor)


def policy_step(env, actor):
    return controller_step(env, lambda: actor(env.observe()))


def controller_step(env, control):
    @torch.no_grad()
    def action():
        raw = control()
        r, f, end, ok = env.step(raw)
        return dict(
            done=bool((f | end).item()),
            tick=int(env.task.age.item()),
            success=bool(ok.item()),
            reward=float(ppo.reward(env, r, f, ok, 0.04).item()),
        )

    return action


def phase_only(actor):
    """Remove all sensory feedback from a diagnostic copy, keeping learned timing."""
    probe = copy.deepcopy(actor)
    with torch.no_grad():
        for branch in (probe.feedback, probe.quick, probe.adapter):
            for parameter in branch.parameters():
                parameter.zero_()
    return probe


def validate(args):
    dev = direct.Device()
    try:
        agent = Agent()
        load(args.checkpoint, agent)
        env = Simulator(dev, args.lanes, args.backend, args.seed, args.noise)
        actor = agent.actor.to(env.place).eval()
        variants = [("policy", actor)]
        if args.compare:
            other = Agent()
            load(args.compare, other)
            variants.append(("comparison", other.actor.to(env.place).eval()))
        if args.phase_only:
            variants.append(("phase_only", phase_only(actor)))
        for skill in (
            range(6)
            if args.skill == "all"
            else (range(5) if args.skill == "base" else [NAMES.index(args.skill)])
        ):
            for label, policy in variants:
                row = evaluate(policy, env, skill, args.level, args.seed, args.energy)
                print(json.dumps(dict(variant=label, **row)), flush=True)
    finally:
        dev.wait_idle()


def train(args):
    run = Path(args.run)
    from filelock import FileLock
    run.mkdir(exist_ok=True, parents=True)
    from .dashboard import trainer_session
    with FileLock(run / ".trainer.lock", timeout=0), trainer_session(run) as stop:
        _train(args, run, stop)


def _train(args, run, stop):
    from .dashboard import CONTROL_DIR
    latest = run / "latest.pt"
    if not args.resume and any(p.name not in (".trainer.lock", "trainer.log", CONTROL_DIR) for p in run.iterdir()):
        raise FileExistsError("Use a new --run directory or supply --resume")
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    agent = Agent()
    mode = "base" if args.cmd == "train" else "full" if args.full else "adapter"
    course = Course(mode)
    first = 0
    if args.resume:
        data = load(latest, agent)
        if mode != data["course"]["mode"]:
            raise ValueError("Resume with the original mode")
        agent.critic.load_state_dict(data["critic"])
        course.__dict__.update(data["course"])
        first = data["update"]
        for k in (
            "seed",
            "steps",
            "lanes",
            "eval_lanes",
            "eval_every",
            "mini",
            "epochs",
            "energy",
            "noise",
            "lr",
        ):
            setattr(args, k, data["settings"][k])
        rng.bit_generator.state = data["rng"]
        if course.complete:
            print("Curriculum already complete.")
            return
    elif args.source:
        source = load(args.source, agent)
        print(f"Loaded {source['kind']} actor", flush=True)
        if mode == "adapter" and source["kind"] not in ("base", "reach"):
            print(
                "Warning: the adapter cannot fix failed base skills. Use a validated base.pt for transfer.",
                flush=True,
            )
    elif mode != "base":
        raise ValueError("Use tune --from CHECKPOINT or --resume")
    elif not args.blank:
        from .clips import initialise as fit

        print(json.dumps(dict(worst_clip_raw_rmse=fit(agent.actor))), flush=True)

    if mode == "adapter":
        agent.actor.transfer()
        if args.resume:
            agent.actor.load_state_dict(data["actor"])
    elif mode == "full" and not args.resume:
        with torch.no_grad():
            agent.actor.adapt_std.copy_(agent.actor.logstd)
    dev = direct.Device()
    try:
        env = Simulator(dev, args.lanes, args.backend, args.seed + first, args.noise)
        if (env.inputs, env.actions) != (N_OBS, N_ACTIONS):
            raise ValueError("Schema mismatch")
        agent.to(env.place)
        opt = ppo.optimizer(agent, args.lr)
        if args.resume:
            opt.load_state_dict(data["optimizer"])
            torch.set_rng_state(data["torch_rng"])
            if env.shared and "cuda_rng" in data:
                torch.cuda.set_rng_state(data["cuda_rng"], env.place)
        evaluator = None
        ids = np.arange(env.n)
        env.reset(ids, *course.sample(env.n, rng))
        print(
            f"{mode}   {env.place}   {env.n} lanes   {env.inputs} inputs   {env.actions} outputs",
            flush=True,
        )
        updates = count(first + 1) if args.until_complete else range(first + 1, first + args.updates + 1)
        for step in updates:
            start = time.monotonic()
            skill, level = course.current
            stage = course.stage
            batch, stats = ppo.collect(agent, env, course, rng, args.steps, args.energy)
            train_info = ppo.update(agent, opt, batch, args.epochs, args.mini)
            row = dict(
                update=step,
                skill=NAMES[skill],
                level=level,
                stage=stage,
                samples_s=env.n * args.steps / (time.monotonic() - start),
                **stats,
                **train_info,
            )
            if step % args.eval_every == 0:
                if evaluator is None:
                    evaluator = Simulator(
                        dev, args.eval_lanes, args.backend, args.seed + 100000, args.noise
                    )
                checks = [
                    evaluate(
                        agent.actor,
                        evaluator,
                        s,
                        d,
                        args.seed + 100000 + step * 20 + 3 * s + int(d * 2),
                        args.energy,
                    )
                    for s, d in course.checks()
                ]
                improved, advanced = course.record(checks)
                row.update(validation=checks, promoted=advanced, streak=course.streak)
                info = dict(update=step, stage=stage, validation=checks)
                if improved:
                    save(portable(agent, "candidate", **info), run / f"best-{stage:02}.pt")
                if advanced:
                    save(
                        portable(agent, "stage", **info), run / f"pass-{stage:02}-{NAMES[skill]}.pt"
                    )
                    if course.complete:
                        name = "base" if mode == "base" else "reach"
                        save(portable(agent, name, **info), run / (name + ".pt"))
                    else:
                        env.reset(ids, *course.sample(env.n, rng))
            ck = portable(
                agent,
                "resume",
                critic=agent.critic.state_dict(),
                optimizer=opt.state_dict(),
                course=vars(course),
                update=step,
                settings=vars(args),
                rng=rng.bit_generator.state,
                torch_rng=torch.get_rng_state(),
            )
            if env.shared:
                ck["cuda_rng"] = torch.cuda.get_rng_state(env.place)
            save(ck, latest)
            line = json.dumps(row, allow_nan=False)
            with (run / "train.jsonl").open("a", encoding="utf-8") as out:
                print(line, file=out)
            print(line, flush=True)
            if course.complete or stop.exists():
                break
    finally:
        dev.wait_idle()
