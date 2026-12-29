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
from .course import LEVELS, NAMES, course_for
from .policy import N_ACTIONS, N_OBS, SCHEMA, Agent
from .world import Simulator
from .marker_policy import MarkerAgent, SCHEMA as MARKER_SCHEMA, LEGACY_MARKER_WIDTHS, N_OBS as MARKER_OBS
from .marker_world import MarkerSimulator
from .gait import RAMP_SECONDS
from .walk_metrics import Pace, WalkingForm, qualified, EXCESS_MOTION_WEIGHT, effort_cost_rate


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
    agent = MarkerAgent() if data.get("schema") in (*LEGACY_MARKER_WIDTHS, MARKER_SCHEMA) else Agent()
    return agent, restore_actor(data, agent)


def simulator_for(agent):
    return MarkerSimulator if isinstance(agent, MarkerAgent) else Simulator


def restore_actor(data, agent):
    if isinstance(agent, MarkerAgent) and data.get("schema") in LEGACY_MARKER_WIDTHS:
        from .migration import upgrade_marker_inputs

        upgrade_marker_inputs(data, agent)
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
def evaluate(actor, env, skill, d, seed, energy, *, stand_commands=False, walk_objective=False):
    """Score each lane once. A fallen lane cannot re-enter its trial."""
    env.seed(seed)
    n = env.n
    ids = np.arange(n)
    env.reset(ids, [skill] * n, [d] * n)
    live = torch.ones(n, dtype=torch.bool, device=env.place)
    totals = torch.zeros(n, device=env.place)
    joules = totals.clone()
    charged = totals.clone()
    arms = totals.clone()
    result = {}
    gait = isinstance(env, MarkerSimulator) and NAMES[skill] in ("walk", "run")
    first_second = {}
    survived_steps = torch.zeros_like(totals)
    if gait:
        env.enable_walk_motion()
        excess_distance = totals.clone()
        arm_energy = totals.clone()
        work_energy = totals.clone()
    pace = Pace(totals, env.dt, RAMP_SECONDS) if gait else None
    form = WalkingForm(totals) if gait else None
    for tick in range(1, int(env.task.horizon.max()) + 1):
        if stand_commands:
            if not gait:
                raise ValueError("Standing-command control requires a marker walking or running trial")
            clips = env.clip_ids.clone()
            env.clip_ids.zero_()
            obs = env.observe()
            env.clip_ids.copy_(clips)
        else:
            obs = env.observe()
        r, f, end, ok = env.step(actor(obs))
        totals += ppo.reward(env, r, f, ok, energy, walk_objective=walk_objective) * live
        charged += ppo.charged_energy(env, walk_objective=walk_objective) * live
        joules += env.last_energy * live
        arms += env.last_arm * live
        if gait:
            excess_distance += torch.where(live, env.last_upper_body_excess * env.dt, 0.)
            arm_energy += torch.where(live, env.last_arm_energy, 0.)
            work_energy += torch.where(live, env.last_work_energy, 0.)
            if walk_objective:
                totals -= torch.where(live, EXCESS_MOTION_WEIGHT * env.last_upper_body_excess * env.dt, 0.)
            survived_steps = torch.where(live & ~f, env.task.step_count, survived_steps)
            pace.step(tick, env.state["forward"], env.target_forward(), live & ~f)
            form.step(env.state, env.load.sum(2), live & ~f)
            form.landing(env.state, env.task.step_count, env.task._history["last_support"],
                         tick * env.dt, live & ~f)
        if gait and tick == round(1 / env.dt):
            survived = live & ~f
            first_second["survival_1s"] = float(survived.float().mean())
            # Distances and steps refer only to lanes still on their first
            # trial at one second. Failed/reset lanes cannot pad the average.
            for key, value in (("forward_1s_m", env.state["forward"]),
                               ("target_forward_1s_m", env.target_forward()),
                               ("steps_1s", survived_steps)):
                first_second[key] = float(value[survived].mean()) if survived.any() else None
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
                penalized_power_w=charged / secs,
                arm_hold_proxy=arms / secs,
            )
            if isinstance(env, MarkerSimulator):
                measures["marker_error_m"] = env.error_sum / env.task.age
                measures["clip_fraction"] = env.task.age / env.task.horizon
                if gait:
                    speed, requested, error = pace.results()
                    forward, target = env.state["forward"], env.target_forward()
                    completed = end & ~f
                    controlled = qualified(completed, survived_steps, forward, target, speed, requested, error)
                    measures.update(form.results(controlled, (speed, requested, error)))
                    measures.update(
                        upper_body_excess_m_s=excess_distance / secs,
                        mechanical_power_w=work_energy / secs,
                        holding_power_w=(joules-work_energy) / secs,
                        arm_power_w=arm_energy / secs,
                        effort_cost_per_s=effort_cost_rate(charged/secs, excess_distance/secs, energy),
                        two_touchdowns=(survived_steps >= 2).float(),
                        three_touchdowns=(survived_steps >= 3).float(),
                        four_touchdowns=(survived_steps >= 4).float(),
                        controlled_walk=controlled.float(),
                        post_ramp_speed_m_s=speed, requested_speed_m_s=requested,
                        pace_rmse_m_s=error, pace_seconds=pace.elapsed,
                        forward_m=forward, target_forward_m=target,
                        alternating_touchdowns=survived_steps, completed_clip=completed.float(),
                    )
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
    if gait and not first_second:
        first_second.update(survival_1s=0., forward_1s_m=None, target_forward_1s_m=None, steps_1s=None)
    return dict(
        **first_second,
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
        agent, metadata = checkpoint_agent(args.checkpoint)
        specialist = metadata.get("kind") in ("walking", "walking_practice", "walking_launch")
        from .walk_settings import DEFAULT_WALK_ENERGY, read_energy
        energy = args.energy
        if energy is None:
            energy = (read_energy(Path(args.checkpoint).parent, metadata.get("walk_energy", DEFAULT_WALK_ENERGY))
                      if specialist else metadata.get("settings", {}).get("energy", .04))
        del metadata
        marker = isinstance(agent, MarkerAgent)
        if getattr(args, "stand_control", False) and (
            not marker or args.skill not in ("walk", "run", "base", "all")
        ):
            raise ValueError("--stand-control requires a walking or running marker evaluation")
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
                row = evaluate(policy, env, skill, args.level, args.seed, energy, walk_objective=specialist)
                print(json.dumps(dict(variant=label, **row)), flush=True)
                if getattr(args, "stand_control", False) and marker and NAMES[skill] in ("walk", "run"):
                    row = evaluate(policy, env, skill, args.level, args.seed, energy, stand_commands=True, walk_objective=specialist)
                    print(json.dumps(dict(variant=label + "_standing_commands", **row)), flush=True)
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


def plan_pretraining(args, data, marker):
    """Resolve the supervised budget before opening the simulator."""
    steps = getattr(args, "pretrain_steps", None)
    energy = getattr(args, "pretrain_energy", None)
    if not marker:
        if steps or energy is not None:
            raise ValueError("Supervised marker updates require a marker actor")
        return False, False
    warming = args.resume and data.get("phase") == "marker_pretrain"
    if warming:
        saved = data["settings"]
        if steps is None:
            steps = saved["pretrain_steps"]
        if steps <= 0 or steps < data["pretrain_update"]:
            raise ValueError("Use a warm-up budget at least as large as the completed supervised updates")
        if energy is not None and energy != saved.get("pretrain_energy", 0.):
            raise ValueError("An interrupted warm-up resumes its saved energy objective")
    elif steps is None:
        fresh = not args.resume and (not args.source or data.get("kind") == "initial")
        steps = 4096 if fresh and not args.blank else 0
    if energy is not None and not steps:
        raise ValueError("--pretrain-energy requires a supervised warm-up")
    if args.resume and not warming and steps and energy is None:
        args.pretrain_energy = data["settings"].get("pretrain_energy")
    args.pretrain_steps = steps
    return warming, bool(steps)


def critic_optimizer_state(optimizer):
    """Keep PPO parameter groups and critic moments across supervised actor updates."""
    critic_ids = optimizer["param_groups"][1]["params"]
    return {**optimizer, "state": {i: optimizer["state"][i] for i in critic_ids if i in optimizer["state"]}}


def pretrain(agent, env, args, run, course, rng, stop, saved, *, ppo_update, critic_optimizer):
    from .pretrain import MarkerWindows, DEFAULT_ENERGY_WEIGHT
    if saved:
        # Warm-ups created by the marker-only trainer keep their original objective.
        args.pretrain_energy = saved["settings"].get("pretrain_energy", 0.)
    elif args.pretrain_energy is None:
        args.pretrain_energy = DEFAULT_ENERGY_WEIGHT
    weight = args.pretrain_energy
    windows = MarkerWindows(env)
    actor = agent.actor
    warmup_params = list(actor.feedback.parameters())
    if getattr(actor, "balance", None) is not None:
        warmup_params.extend(actor.balance.parameters())
    optimizer = torch.optim.Adam(warmup_params, lr=2e-4)
    first = saved.get("pretrain_update", 0)
    if first:
        optimizer.load_state_dict(saved["optimizer"])
    batch_size = min(128, max(16, env.n))
    holdout = windows.sample(128, args.seed, validation=True)
    @torch.no_grad()
    def validate_actor(controller=actor):
        terms = windows.terms(controller, holdout)
        return dict(validation_objective=float(terms.objective(weight)),
                    validation_rmse_m=float(terms.marker_mse.sqrt()),
                    validation_penalized_power_kw=float(terms.penalized_power_kw),
                    validation_holding_j=float(terms.holding_j), validation_work_j=float(terms.work_j),
                    validation_power_kw=float(terms.mean_power_kw))

    best = run / "pretrained.pt"
    from .physical_validation import PhysicalValidation
    physical = PhysicalValidation(env.device, args, args.seed + 47121)

    def check(controller=actor):
        metrics = validate_actor(controller)
        trial = physical.evaluate(controller)
        winner = next(row for row in trial["candidates"] if row["gain"] == trial["gain"])
        return dict(**metrics, physical_validation=winner)

    baseline = check()
    if not saved:
        save_training(agent, optimizer, course, ppo_update, args, rng, env, run / "latest.pt",
                      phase="marker_pretrain", pretrain_update=0, ppo_critic_optimizer=critic_optimizer)
    best_score = -float("inf")
    def consider(step, metrics, candidate=agent):
        nonlocal best_score
        score = metrics["physical_validation"]["score"]
        if score > best_score:
            best_score = score
            save(portable(candidate, "pretrained", pretrain_update=step, pretrain_energy=weight,
                          physical_validation_version=2, **metrics), best)

    if saved and best.is_file():
        # Re-run the incumbent against these exact resets, references and
        # scoring rules; its old score can refer to a different objective.
        # The temporary CPU modules initialise before loading their tensors.
        # Preserve the resumed training stream while constructing them.
        with torch.random.fork_rng(devices=[]):
            incumbent, metadata = checkpoint_agent(best)
        old_step = metadata["pretrain_update"]
        del metadata
        incumbent.to(env.place)
        consider(old_step, check(incumbent.actor), incumbent)
        del incumbent
    consider(first, baseline)
    def refresh_starts(step, metrics):
        sampled = windows.refresh_policy_starts(env, actor, args.seed + 98371 + step,
                                                metrics["physical_validation"]["gain"])
        print(f"Collected {sampled['policy_starts']} current-policy Hotfish starts; "
              f"{100*sampled['policy_released_fraction']:.1f}% of muscle pairs commanded fully released.",
              flush=True)
        return sampled

    recruitment = None
    if first < args.pretrain_steps and args.gait_supervision_every:
        from .walk_rehearsal import RecruitmentReplay
        from .walk_supervision import reference_examples

        recruitment = RecruitmentReplay(env)
        try:
            observations, commands = reference_examples(env, stop.exists)
            # Match the held-out segment used by differentiable marker training.
            starts, counts = windows.starts[False]
            clip = NAMES.index("walk") * windows.variants
            train_ids = starts[clip, :int(counts[clip])]
            recruitment.add((observations[train_ids], commands[train_ids]), args.seed)
        except InterruptedError:
            return False
    if first < args.pretrain_steps:
        refresh_starts(first, baseline)
    print(f"{len(windows.poses)} reference clips. Marker pretraining {first}/{args.pretrain_steps}. "
          f"Held-out marker RMS {baseline['validation_rmse_m']:.5f} m, "
          f"muscle power {baseline['validation_power_kw']:.3f} kW, energy weight {weight:g} m²/kW.", flush=True)
    for step in range(first + 1, args.pretrain_steps + 1):
        batch = windows.sample(batch_size, args.seed + step)
        terms = windows.terms(actor, batch)
        loss = terms.objective(weight)
        if recruitment is not None:
            recruitment_loss = recruitment.mean_loss(actor)
            # Express the auxiliary objective on the scale of squared marker error.
            loss = loss + .01 * recruitment_loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(warmup_params, 1., error_if_nonfinite=True)
        optimizer.step()
        stopping = stop.exists()
        if step == 1 or step % 64 == 0 or step == args.pretrain_steps or stopping:
            # Physical selection has its own held-out starts. The surrogate
            # objective remains in the log for diagnosing train/physics gaps.
            metrics = check() if step % 128 == 0 or step == args.pretrain_steps or stopping else validate_actor()
            if recruitment is not None:
                metrics["recruitment_loss"] = float(recruitment_loss.detach())
            if "physical_validation" in metrics:
                consider(step, metrics)
                if step < args.pretrain_steps and not stopping:
                    metrics.update(refresh_starts(step, metrics))
            save_training(agent, optimizer, course, ppo_update, args, rng, env, run / "latest.pt",
                          phase="marker_pretrain", pretrain_update=step, ppo_critic_optimizer=critic_optimizer,
                          best_physical_score=best_score)
            write_progress(run, dict(phase="marker_pretrain", update=step, ppo_update=ppo_update,
                                     pretrain_energy=weight, objective=float(loss.detach()),
                                     marker_rmse_m=float(terms.marker_mse.detach().sqrt()),
                                     power_kw=float(terms.mean_power_kw.detach()),
                                     penalized_power_kw=float(terms.penalized_power_kw.detach()), **metrics,
                                     **({"initial_validation_rmse_m": baseline["validation_rmse_m"],
                                         "initial_validation_power_kw": baseline["validation_power_kw"]} if step == 1 else {})))
        if stopping:
            return False
    best_data = load(best, agent)
    print(f"Selected supervised update {best_data['pretrain_update']} with held-out marker RMS {best_data['validation_rmse_m']:.5f} m.", flush=True)
    return True


@torch.no_grad()
def calibrate_handoff(agent, device, args):
    from .physical_validation import PhysicalValidation, scale_head
    trial = PhysicalValidation(device, args, args.seed + 17071).evaluate(agent.actor)
    scale_head(agent.actor, trial["gain"])
    return trial


def try_walk_launch(agent, dev, args, run, stop, update):
    """Test a walking start before deciding whether to use it for general PPO."""
    from .walk_launch import distill_launch
    from .physical_validation import PhysicalValidation

    teacher_env = MarkerSimulator(dev, 32, args.backend, args.seed, args.noise)
    screen = PhysicalValidation(dev, args, args.seed + 12037)
    existing = screen.evaluate(agent.actor)["candidates"][0]  # deployed gain
    try:
        candidate = distill_launch(agent.actor, teacher_env, args.seed + 73488, should_stop=stop.exists)
    except InterruptedError:
        return False
    trial = screen.evaluate(candidate)["candidates"][0]
    # Use separate, noisy, full-length trials and matched standing controls.
    # Two transient contacts while falling cannot beat the walking success test.
    skill = NAMES.index("walk")
    seed = args.seed + 23917
    walk = evaluate(candidate, teacher_env, skill, 0., seed, args.energy)
    stand = evaluate(candidate, teacher_env, skill, 0., seed, args.energy, stand_commands=True)
    steps = walk["two_touchdowns"] >= .5 and walk["two_touchdowns"] > stand["two_touchdowns"]
    selected = steps and trial["score"] > existing["score"]
    meta = dict(update=update, walk=walk, standing_commands=stand, selected=selected,
                candidate_score=trial["score"], incumbent_score=existing["score"])
    if steps:
        save(dict(schema=MARKER_SCHEMA, kind="walking_launch", actor=candidate.state_dict(), **meta),
             run / "walking-launch.pt")
    write_progress(run, dict(phase="walking_launch", **meta))
    if selected:
        agent.actor.load_state_dict(candidate.state_dict())
    return selected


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
    args.walk_launch_pending = (getattr(args, "walk_launch", False) or
                                (args.resume and data.get("settings", {}).get("walk_launch_pending", False)))
    if args.walk_launch_pending and not marker:
        raise ValueError("--walk-launch requires a marker policy")
    mode = ("markers" if marker else "base") if args.cmd == "train" else "full" if args.full else "adapter"
    requested_handoff = getattr(args, "calibrate_handoff", False)
    if requested_handoff and (not args.resume or not marker):
        raise ValueError("--calibrate-handoff requires a resumed marker run")
    course = course_for(mode)
    warming, newly_pretrained = plan_pretraining(args, data, marker)
    saved_gait = {}
    if marker:
        if args.gait_supervision_every is None:
            saved_settings = data.get("settings", {}) if args.resume else {}
            args.gait_supervision_every = saved_settings.get("gait_supervision_every", 32)
        # Recollect after a warm-up, handoff or launch changes the deployed policy.
        if args.resume and not (newly_pretrained or requested_handoff or args.walk_launch_pending):
            saved_gait = data.get("gait_supervision", {})
    first = 0
    if args.resume:
        if mode != data["course"]["mode"]:
            raise ValueError("Resume with the original mode")
        agent.critic.load_state_dict(data["critic"])
        course.restore(data["course"])
        if marker and (data.get("upgraded_marker_inputs") or (newly_pretrained and not warming)
                       or ((requested_handoff or args.walk_launch_pending) and course.complete)):
            course.recheck()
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
        if args.resume:
            torch.set_rng_state(data["torch_rng"])
            if env.shared and "cuda_rng" in data:
                torch.cuda.set_rng_state(data["cuda_rng"], env.place)
        critic_optimizer = data.get("ppo_critic_optimizer")
        if newly_pretrained:
            if args.resume and not warming:
                critic_optimizer = critic_optimizer_state(data["optimizer"])
            if not pretrain(agent, env, args, run, course, rng, stop, data if warming else {},
                            ppo_update=first, critic_optimizer=critic_optimizer):
                return
            print("Checking pretrained commands in full Hotfish trials.", flush=True)
        if args.lr is None:
            args.lr = 5e-8 if marker else 1e-5
        if marker:
            agent.actor.enable_balance()
        opt = ppo.optimizer(agent, args.lr)
        if newly_pretrained and critic_optimizer is not None:
            ppo.restore_optimizer(opt, critic_optimizer)
        elif args.resume and not newly_pretrained:
            ppo.restore_optimizer(opt, data["optimizer"])
        handoff = data.get("settings", {}).get("handoff") if args.resume and not newly_pretrained else None
        if requested_handoff or newly_pretrained or (not args.resume and data.get("kind") == "pretrained"):
            previous_handoff = handoff
            handoff = calibrate_handoff(agent, dev, args)
            if previous_handoff is not None:
                handoff["previous_gain"] = previous_handoff["gain"]
            if handoff["gain"] != 1.:
                course.recheck()
                # A scaled head starts a new policy distribution. Keep critic moments.
                for parameter in ppo.actor_parameters(opt):
                    opt.state.pop(parameter, None)
            args.handoff = handoff
            save_training(agent, opt, course, first, args, rng, env, latest)
            write_progress(run, dict(phase="physical_handoff", update=first, **handoff))
            if stop.exists():
                return
        args.handoff = handoff
        if args.walk_launch_pending:
            # Keep the deployed actor resumable if a stop interrupts the optional fit.
            save_training(agent, opt, course, first, args, rng, env, latest)
            if try_walk_launch(agent, dev, args, run, stop, first):
                course.recheck()
                for parameter in ppo.actor_parameters(opt):
                    opt.state.pop(parameter, None)
                args.handoff = None
            if stop.exists():
                return
            args.walk_launch_pending = False
            save_training(agent, opt, course, first, args, rng, env, latest)
        gait_replay = None
        gait_update = None
        if marker and args.gait_supervision_every:
            from .walk_rehearsal import RecruitmentReplay
            from .walk_supervision import collect_shared_gait

            if saved_gait.get("version") != RecruitmentReplay.version:
                saved_gait = {}
            standing = saved_gait.get("standing")
            seed_path = run / "standing-replay.pt"
            if standing is None and saved_gait and seed_path.is_file():
                # Bootstrap older shared runs from a previously verified actor.
                # Subsequent resumes use only the checkpoint's own replay.
                standing = torch.load(seed_path, map_location="cpu", weights_only=True)
            gait_replay = RecruitmentReplay(env, saved_gait.get("examples"), standing)
            gait_update = saved_gait.get("update")

        trajectory = None
        if marker:
            from .pretrain import DEFAULT_ENERGY_WEIGHT, MarkerWindows, TrajectoryTeacher

            agent.actor.use_shared_exploration()
            args.trajectory_version = 1
            if args.resume and data["settings"].get("trajectory_version") != args.trajectory_version:
                # Do not carry the previous noisy actor direction into a new
                # objective. Keep the critic and step counter. Start smaller
                # because the same action change now costs much more KL.
                for parameter in ppo.actor_parameters(opt):
                    opt.state.pop(parameter, None)
                group = opt.param_groups[0]
                group["lr"] = min(group["lr"], 5.e-8)
            weight = args.pretrain_energy
            if weight is None:
                weight = data.get("settings", {}).get("trajectory_energy")
            args.trajectory_energy = DEFAULT_ENERGY_WEIGHT if weight is None else weight
            print("Calibrating trajectory supervision for all eight actions.", flush=True)
            probe = simulator_for(agent)(dev, len(NAMES), args.backend, args.seed + 4193, args.noise)
            trajectory = TrajectoryTeacher(MarkerWindows(probe), args.seed, args.trajectory_energy)
            del probe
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
            completed = step - 1
            gait_report = None
            if gait_replay is not None and (gait_update is None or
                                            completed - gait_update >= args.gait_supervision_every):
                draw = args.seed + 93041 + completed
                try:
                    examples, gait_report = collect_shared_gait(
                        agent.actor, env, args, draw, stop.exists, standing=gait_replay.standing, level=level)
                except InterruptedError:
                    save_training(agent, opt, course, completed, args, rng, env, latest,
                                  gait_supervision=gait_replay.checkpoint(gait_update))
                    return
                if examples is not None:
                    gait_replay.add(examples, draw)
                gait_update = completed
            if trajectory is not None:
                trajectory.begin(step, level)
            batch, stats = ppo.collect(agent, env, course, rng, args.steps, args.energy,
                                       trajectory=trajectory)
            train_info = ppo.update(agent, opt, batch, args.epochs, args.mini,
                                    trajectory=trajectory,
                                    supervised_loss=gait_replay.loss if gait_replay else None)
            if gait_replay is not None:
                train_info["supervised_examples_in_replay"] = len(gait_replay)
                train_info["standing_examples_in_replay"] = len(gait_replay.standing)
            if gait_report is not None:
                train_info["gait_collection"] = gait_report
            row = dict(
                update=step,
                skill=NAMES[skill],
                level=level,
                stage=stage,
                samples_s=env.n * args.steps / (time.monotonic() - start),
                **stats,
                **train_info,
            )
            if marker:
                clip = skill * len(LEVELS) + course.level_index
                row["trial_ticks"] = int(env.lengths[clip])
            if step % args.eval_every == 0:
                if evaluator is None:
                    evaluator = simulator_for(agent)(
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
                        name = "base" if mode in ("base", "markers") else "reach"
                        save(portable(agent, name, **info), run / (name + ".pt"))
                    else:
                        env.reset(ids, *course.sample(env.n, rng))
            phase = {} if gait_replay is None else dict(
                gait_supervision=gait_replay.checkpoint(gait_update))
            save_training(agent, opt, course, step, args, rng, env, latest, **phase)
            write_progress(run, row)
            if course.complete or stop.exists():
                break
    finally:
        dev.wait_idle()
