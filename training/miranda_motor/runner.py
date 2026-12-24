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
from .course import NAMES, course_for
from .policy import N_ACTIONS, N_OBS, SCHEMA, Agent
from .world import Simulator
from .marker_policy import MarkerAgent, SCHEMA as MARKER_SCHEMA, N_OBS as MARKER_OBS
from .marker_world import MarkerSimulator


def save(data, path):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".writing")
    torch.save(data, tmp)
    os.replace(tmp, path)


def portable(agent, kind, **metadata):
    return dict(schema=MARKER_SCHEMA if isinstance(agent, MarkerAgent) else SCHEMA, actor=agent.actor.state_dict(), kind=kind, **metadata)


def load(path, agent):
    data = torch.load(path, weights_only=True, map_location="cpu")
    return restore_actor(data, agent)


def checkpoint_agent(path):
    data = torch.load(path, weights_only=True, map_location="cpu")
    agent = MarkerAgent() if data.get("schema") == MARKER_SCHEMA else Agent()
    return agent, restore_actor(data, agent)


def simulator_for(agent):
    return MarkerSimulator if isinstance(agent, MarkerAgent) else Simulator


def restore_actor(data, agent):
    if not isinstance(agent, MarkerAgent) and data.get("schema") == "miranda-motor-1":
        from .migration import upgrade_v1

        upgrade_v1(data, agent)
    if data.get("schema") != (MARKER_SCHEMA if isinstance(agent, MarkerAgent) else SCHEMA):
        raise ValueError("Incompatible checkpoint. This trainer uses its own rig and action order.")
    agent.actor.load_state_dict(data["actor"])
    return data


def initialise(path, seed):
    if Path(path).exists():
        raise FileExistsError(path)
    torch.manual_seed(seed)
    save(portable(MarkerAgent(), "initial", seed=seed), path)
    print(path, flush=True)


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
            )
            if isinstance(env, MarkerSimulator):
                measures["marker_error_m"] = env.error_sum / env.task.age
                measures["clip_fraction"] = env.task.age / env.task.horizon
            else:
                measures.update(env.task.metrics(), **env.extension.metrics())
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
    model, _ = checkpoint_agent(checkpoint)
    env = simulator_for(model)(device, 1, seed=seed)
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
        agent, _ = checkpoint_agent(args.checkpoint)
        marker = isinstance(agent, MarkerAgent)
        env = simulator_for(agent)(dev, args.lanes, args.backend, args.seed, args.noise)
        actor = agent.actor.to(env.place).eval()
        variants = [("policy", actor)]
        if args.compare:
            other, _ = checkpoint_agent(args.compare)
            if type(agent) is not type(other):
                raise ValueError("Comparison requires matching observation layouts")
            variants.append(("comparison", other.actor.to(env.place).eval()))
        if args.phase_only:
            if marker:
                raise ValueError("The marker policy has no phase branch")
            variants.append(("phase_only", phase_only(actor)))
        for skill in (
            range(len(NAMES) if marker else 6)
            if args.skill == "all"
            else (range(len(NAMES) if marker else 5) if args.skill == "base" else [NAMES.index(args.skill)])
        ):
            for label, policy in variants:
                row = evaluate(policy, env, skill, args.level, args.seed, args.energy)
                print(json.dumps(dict(variant=label, **row)), flush=True)
    finally:
        dev.wait_idle()


def write_progress(run, row):
    line = json.dumps(row, allow_nan=False)
    with (run / "train.jsonl").open("a", encoding="utf-8") as out:
        print(line, file=out)
    print(line, flush=True)


def save_training(agent, optimizer, course, update, args, rng, env, path, **phase):
    state = portable(agent, "resume", critic=agent.critic.state_dict(),
                     optimizer=optimizer.state_dict(), course=vars(course), update=update,
                     settings=vars(args), rng=rng.bit_generator.state,
                     torch_rng=torch.get_rng_state(), **phase)
    if env.shared:
        state["cuda_rng"] = torch.cuda.get_rng_state(env.place)
    save(state, path)


def pretrain(agent, env, args, run, course, rng, stop, saved):
    from .pretrain import MarkerWindows, DEFAULT_ENERGY_WEIGHT
    if saved:
        # Warm-ups created by the marker-only trainer keep their original objective.
        args.pretrain_energy = saved["settings"].get("pretrain_energy", 0.)
    elif args.pretrain_energy is None:
        args.pretrain_energy = DEFAULT_ENERGY_WEIGHT
    weight = args.pretrain_energy
    windows = MarkerWindows(env)
    actor = agent.actor
    optimizer = torch.optim.Adam(actor.feedback.parameters(), lr=2e-4)
    first = saved.get("pretrain_update", 0)
    if first:
        optimizer.load_state_dict(saved["optimizer"])
    batch_size = min(128, max(16, env.n))
    holdout = windows.sample(128, args.seed, validation=True)
    @torch.no_grad()
    def validate_actor():
        terms = windows.terms(actor, holdout)
        return dict(validation_objective=float(terms.objective(weight)),
                    validation_rmse_m=float(terms.marker_mse.sqrt()),
                    validation_holding_j=float(terms.holding_j), validation_work_j=float(terms.work_j),
                    validation_power_kw=float(terms.mean_power_kw))

    best = run / "pretrained.pt"
    baseline = validate_actor()
    if not saved:
        save_training(agent, optimizer, course, 0, args, rng, env, run / "latest.pt",
                      phase="marker_pretrain", pretrain_update=0)
    best_score = float("inf")
    if saved and best.is_file():
        metadata = torch.load(best, weights_only=True, mmap=True, map_location="cpu")
        if "validation_objective" in metadata:
            best_score = metadata["validation_objective"]
        elif weight == 0. and "validation_rmse_m" in metadata:
            best_score = metadata["validation_rmse_m"] ** 2
        del metadata

    def consider(step, metrics):
        nonlocal best_score
        if metrics["validation_objective"] < best_score:
            best_score = metrics["validation_objective"]
            save(portable(agent, "pretrained", pretrain_update=step, pretrain_energy=weight, **metrics), best)

    consider(first, baseline)
    print(f"{len(windows.poses)} reference clips. Marker pretraining {first}/{args.pretrain_steps}. "
          f"Held-out marker RMS {baseline['validation_rmse_m']:.5f} m, "
          f"muscle power {baseline['validation_power_kw']:.3f} kW, energy weight {weight:g} m²/kW.", flush=True)
    for step in range(first + 1, args.pretrain_steps + 1):
        batch = windows.sample(batch_size, args.seed + step)
        terms = windows.terms(actor, batch)
        loss = terms.objective(weight)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.feedback.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        stopping = stop.exists()
        if step == 1 or step % 64 == 0 or step == args.pretrain_steps or stopping:
            metrics = validate_actor()
            consider(step, metrics)
            save_training(agent, optimizer, course, 0, args, rng, env, run / "latest.pt",
                          phase="marker_pretrain", pretrain_update=step, best_validation_objective=best_score)
            write_progress(run, dict(phase="marker_pretrain", update=step,
                                     pretrain_energy=weight, objective=float(loss.detach()),
                                     marker_rmse_m=float(terms.marker_mse.detach().sqrt()),
                                     power_kw=float(terms.mean_power_kw.detach()), **metrics,
                                     **({"initial_validation_rmse_m": baseline["validation_rmse_m"],
                                         "initial_validation_power_kw": baseline["validation_power_kw"]} if step == 1 else {})))
        if stopping:
            return False
    best_data = load(best, agent)
    print(f"Selected supervised update {best_data['pretrain_update']} with held-out marker RMS {best_data['validation_rmse_m']:.5f} m.", flush=True)
    return True


@torch.no_grad()
def calibrate_handoff(agent, device, args):
    """Choose a final-layer scale on matched, full-physics starts across all skills."""
    gains = (1., .4, .2, .1, .05, .025, .01)
    skills = np.tile(np.arange(len(NAMES)), 2)
    lanes = len(skills)
    seed = args.seed + 17071
    env = MarkerSimulator(device, lanes * len(gains), args.backend, seed, noise=0.)
    for group in range(len(gains)):
        # Same poses, objects and initial velocities for every candidate.
        env.seed(seed)
        env.reset(np.arange(lanes) + group * lanes, skills, np.zeros(lanes))
    scale = env.origin.new_tensor(gains).repeat_interleave(lanes)[:, None]
    live = torch.ones(env.n, device=env.place, dtype=torch.bool)
    score = torch.zeros_like(scale[:, 0])
    seconds = torch.zeros_like(score)
    # Each lane earns the same PPO reward until its verdict, up to two seconds.
    for _ in range(round(2 / env.dt)):
        rate, failed, done, ok = env.step(scale * agent.actor(env.observe()))
        score += live * ppo.reward(env, rate, failed, ok, args.energy)
        seconds += live * env.dt
        ended = failed | done
        live &= ~ended
        if not live.any():
            break
        reset = ended.nonzero().flatten().cpu().numpy()
        if len(reset):
            env.reset(reset, np.zeros(len(reset), int), np.zeros(len(reset)))
    returns = score.reshape(-1, lanes).mean(1).tolist()
    durations = seconds.reshape(-1, lanes).mean(1).tolist()
    chosen = int(np.argmax(returns))
    gain = gains[chosen]
    head = agent.actor.feedback[-1]
    head.weight.mul_(gain)
    head.bias.mul_(gain)
    return dict(gain=gain, trials_per_gain=lanes,
                candidates=[dict(gain=g, mean_return=r, seconds=t)
                            for g, r, t in zip(gains, returns, durations)])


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
    source_path = latest if args.resume else args.source
    agent, data = checkpoint_agent(source_path) if source_path else (MarkerAgent(), {})
    marker = isinstance(agent, MarkerAgent)
    if marker and args.cmd != "train":
        raise ValueError("Use train for marker policies. All skills share one actor.")
    mode = ("markers" if marker else "base") if args.cmd == "train" else "full" if args.full else "adapter"
    course = course_for(mode)
    first = 0
    if args.resume:
        if mode != data["course"]["mode"]:
            raise ValueError("Resume with the original mode")
        agent.critic.load_state_dict(data["critic"])
        course.restore(data["course"])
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
        source = data
        print(f"Loaded {source['kind']} actor", flush=True)
        if mode == "adapter" and source["kind"] not in ("base", "reach"):
            print(
                "Warning: the adapter cannot fix failed base skills. Use a validated base.pt for transfer.",
                flush=True,
            )
    elif mode not in ("base", "markers"):
        raise ValueError("Use tune --from CHECKPOINT or --resume")
    if mode == "adapter":
        agent.actor.transfer()
        if args.resume:
            agent.actor.load_state_dict(data["actor"])
    elif mode == "full" and not args.resume:
        with torch.no_grad():
            agent.actor.adapt_std.copy_(agent.actor.logstd)
    dev = direct.Device()
    try:
        env = simulator_for(agent)(dev, args.lanes, args.backend, args.seed + first, args.noise)
        if (env.inputs, env.actions) != (MARKER_OBS if marker else N_OBS, N_ACTIONS):
            raise ValueError("Schema mismatch")
        agent.to(env.place)
        warming = args.resume and data.get("phase") == "marker_pretrain"
        if args.resume:
            torch.set_rng_state(data["torch_rng"])
            if env.shared and "cuda_rng" in data:
                torch.cuda.set_rng_state(data["cuda_rng"], env.place)
        if marker and not args.resume:
            if args.pretrain_steps is None:
                fresh = not args.source or data.get("kind") == "initial"
                args.pretrain_steps = 4096 if fresh and not args.blank else 0
        elif warming:
            args.pretrain_steps = data["settings"]["pretrain_steps"]
        elif getattr(args, "pretrain_steps", None):
            raise ValueError("Marker pretraining requires a marker actor")
        newly_pretrained = marker and (warming or not args.resume) and bool(args.pretrain_steps)
        if newly_pretrained:
            if not pretrain(agent, env, args, run, course, rng, stop, data if warming else {}):
                return
            print("Checking pretrained commands in full Hotfish trials.", flush=True)
        if args.lr is None:
            args.lr = 1e-6 if marker else 1e-5
        opt = ppo.optimizer(agent, args.lr)
        if args.resume and not warming:
            opt.load_state_dict(data["optimizer"])
        handoff = data.get("settings", {}).get("handoff") if args.resume and not warming else None
        requested_handoff = getattr(args, "calibrate_handoff", False)
        if requested_handoff and (not args.resume or not marker):
            raise ValueError("--calibrate-handoff requires a resumed marker run")
        if handoff is None and (newly_pretrained or requested_handoff or
                                (not args.resume and data.get("kind") == "pretrained")):
            handoff = calibrate_handoff(agent, dev, args)
            if handoff["gain"] != 1.:
                # A scaled head starts a new policy distribution. Keep critic moments.
                for parameter in opt.param_groups[0]["params"]:
                    opt.state.pop(parameter, None)
            args.handoff = handoff
            save_training(agent, opt, course, first, args, rng, env, latest)
            write_progress(run, dict(phase="physical_handoff", update=first, **handoff))
            if stop.exists():
                return
        args.handoff = handoff
        evaluator = None
        ids = np.arange(env.n)
        if marker:
            env.trial_ticks = course.trial_ticks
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
                **({"trial_ticks": course.trial_ticks} if marker else {}),
                **stats,
                **train_info,
            )
            if step % args.eval_every == 0:
                if evaluator is None:
                    evaluator = simulator_for(agent)(
                        dev, args.eval_lanes, args.backend, args.seed + 100000, args.noise
                    )
                if marker:
                    evaluator.trial_ticks = course.trial_ticks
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
                        name = "base" if mode in ("base", "markers") else "reach"
                        save(portable(agent, name, **info), run / (name + ".pt"))
                    else:
                        if marker:
                            env.trial_ticks = course.trial_ticks
                        env.reset(ids, *course.sample(env.n, rng))
            save_training(agent, opt, course, step, args, rng, env, latest)
            write_progress(run, row)
            if course.complete or stop.exists():
                break
    finally:
        dev.wait_idle()
