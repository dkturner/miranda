"""Train and validate a walking specialist in the existing marker run."""
import copy
import json
import os
from itertools import count
from pathlib import Path

import numpy as np
import torch
from filelock import FileLock
from hotfish import direct

from . import ppo
from .course import NAMES
from .dashboard import trainer_session
from .marker_policy import MarkerAgent, SCHEMA
from .marker_world import MarkerSimulator
from .runner import checkpoint_agent, critic_optimizer_state, evaluate, load, portable, save, write_progress
from .tasks import WALK
from .walk_metrics import landing_tier, preserves_form, walking_score
from .walk_practice import WalkPractice
from .walk_settings import DEFAULT_WALK_ENERGY, read_energy, set_energy
from .walk_rehearsal import GaitReplay


VALIDATION_VERSION = 8
GAIT_SUPERVISION_VERSION = 1


@torch.no_grad()
def retention(actor, env, seed):
    """Full unassisted level-zero trials for the seven other commands, in parallel."""
    skills = np.array([i for i in range(len(NAMES)) if i != WALK])
    result = {}
    for start in range(0, len(skills), env.n):
        group = skills[start:start + env.n]
        result.update(_retention_group(actor, env, seed + start, group))
    return result


def _retention_group(actor, env, seed, skills):
    trials = np.resize(skills, env.n)
    env.seed(seed)
    ids = np.arange(env.n)
    env.reset(ids, trials, np.zeros(env.n))
    live = torch.ones(env.n, device=env.place, dtype=torch.bool)
    passed, survived, error = (env.origin.new_zeros(env.n) for _ in range(3))
    for _ in range(int(env.task.horizon.max())):
        _, fell, done, ok = env.step(actor(env.observe()))
        stop = live & (done | fell)
        passed += (stop & ok).float()
        survived += (stop & done & ~fell).float()
        error = torch.where(stop, env.error_sum / env.task.age.clamp_min(1), error)
        live &= ~stop
        if not live.any():
            break
        ended = ids[(done | fell).cpu().numpy()]
        if len(ended):
            env.reset(ended, np.zeros(len(ended), int), np.zeros(len(ended)))
    if live.any():
        raise RuntimeError("A retention trial exceeded its clip horizon")
    return {NAMES[k]: dict(lanes=int((trials == k).sum()), success=float(passed[trials == k].mean()),
                           completed=float(survived[trials == k].mean()),
                           marker_error_m=float(error[trials == k].mean())) for k in skills}


def assessment(actor, env, seed, energy):
    walk = evaluate(actor, env, WALK, 0., seed, energy, walk_objective=True)
    stand = evaluate(actor, env, WALK, 0., seed, energy, stand_commands=True, walk_objective=True)
    return dict(walk=walk, standing_commands=stand, score=walking_score(walk, stand))


def load_demo_report(path):
    """Load the plan and the physical conditions used for its recorded validation."""
    with Path(path).open(encoding="utf-8") as source:
        report = json.load(source)
    if not isinstance(report, dict) or not isinstance(report.get("teacher_plan"), list) or not report["teacher_plan"]:
        raise ValueError("--replay-demo requires a report containing teacher_plan")
    seed = report.get("validation_seed")
    lanes = report.get("validation_lanes")
    noise = report.get("actuation_noise")
    if type(seed) is not int or seed < 0:
        raise ValueError("--replay-demo needs the recorded nonnegative validation_seed")
    if type(lanes) is not int or lanes < 1:
        raise ValueError("--replay-demo needs the recorded positive validation_lanes")
    if type(noise) not in (float, int) or not np.isfinite(noise) or noise < 0:
        raise ValueError("--replay-demo needs the recorded finite, nonnegative actuation_noise")
    return report


def lower_tier_sweeps(misses, result, champion):
    actual = landing_tier(result["walk"], result["standing_commands"])
    target = landing_tier(champion["walk"], champion["standing_commands"])
    return misses + 1 if actual < target else 0


def recover_champion(agent, opt, path):
    """Restore the validated actor and any PPO state recorded alongside it."""
    state = load(path, agent)
    full = "critic" in state and "optimizer" in state
    if full:
        agent.critic.load_state_dict(state["critic"])
        opt.load_state_dict(state["optimizer"])
    else:
        for parameter in opt.param_groups[0]["params"]:
            opt.state.pop(parameter, None)
    return dict(champion_update=state["update"], restored_ppo_state=full)


def train_walk(args):
    run = Path(args.run)
    run.mkdir(exist_ok=True, parents=True)
    with FileLock(run / ".trainer.lock", timeout=0), trainer_session(run) as stop:
        dev = direct.Device()
        try:
            _train(args, run, stop, dev)
        finally:
            dev.wait_idle()


def _train(args, run, stop, dev):
    current_path = run / "walking-practice.pt"
    best_path = run / "walking.pt"
    launch_path = run / "walking-launch.pt"
    resume = current_path.exists()
    replay = load_demo_report(args.replay_demo) if args.replay_demo else None
    supplied_plan = None
    if args.demo_plan:
        with Path(args.demo_plan).open(encoding="utf-8") as source:
            supplied_plan = json.load(source)
        if isinstance(supplied_plan, dict):
            supplied_plan = supplied_plan.get("teacher_plan")
        if not isinstance(supplied_plan, list) or not supplied_plan:
            raise ValueError("--demo-plan expects a JSON command trajectory or a report containing teacher_plan")
    if not resume and not launch_path.exists():
        raise FileNotFoundError(f"Expected {launch_path}. Create the launch actor with train --resume --walk-launch first.")
    torch.manual_seed(args.seed)
    agent, data = checkpoint_agent(current_path if resume else launch_path)
    if not isinstance(agent, MarkerAgent):
        raise ValueError("Walking practice requires a marker policy")
    update = data["update"] if resume else 0
    seed = data["practice_seed"] if resume else args.seed
    noise = .005
    override = getattr(args, "energy", None)
    energy = (set_energy(run, override) if override is not None else
              read_energy(run, data.get("walk_energy", DEFAULT_WALK_ENERGY)))
    env = MarkerSimulator(dev, args.lanes, args.backend, seed, noise)
    check_env = MarkerSimulator(dev, args.eval_lanes, args.backend, seed, noise)
    agent.to(env.place)
    launch = copy.deepcopy(agent.actor).eval().requires_grad_(False)
    opt = ppo.optimizer(agent, 3.e-6)
    demo = None
    recovery = data.get("recovery", {}) if resume else {}
    misses = 0
    if resume:
        agent.critic.load_state_dict(data["critic"])
        opt.load_state_dict(data["optimizer"])
        launch.load_state_dict(data["launch_actor"])
        torch.set_rng_state(data["torch_rng"])
        if env.shared and "cuda_rng" in data:
            torch.cuda.set_rng_state(data["cuda_rng"], env.place)
        demo = data.get("demonstrations")
    interval = getattr(args, "gait_supervision_every", 0)
    supervised = data.get("gait_supervision", {}) if resume else {}
    if interval and supervised.get("version") != GAIT_SUPERVISION_VERSION:
        supervised = {}
    replay_bank = GaitReplay(env, supervised.get("examples")) if interval else None
    supervised_update = supervised.get("update")
    supervised_price = supervised.get("energy")
    del data

    def checkpoint():
        state = portable(agent, "walking_practice", update=update, practice_seed=seed, walk_energy=energy,
                         critic=agent.critic.state_dict(), optimizer=opt.state_dict(),
                         launch_actor=launch.state_dict(), demonstrations=demo,
                         recovery=dict(misses=misses, comparison=[selection_seed, check_env.n, best["score"]]),
                         torch_rng=torch.get_rng_state())
        if replay_bank is not None:
            state["gait_supervision"] = dict(version=GAIT_SUPERVISION_VERSION, update=supervised_update,
                                             energy=supervised_price, examples=replay_bank.examples)
        elif supervised:
            state["gait_supervision"] = supervised
        if env.shared:
            state["cuda_rng"] = torch.cuda.get_rng_state(env.place)
        save(state, current_path)

    selection_seed = seed + 70871
    def measure(actor):
        return assessment(actor, check_env, selection_seed, energy)

    # The saved selection seed and rule version identify comparable trials.
    validation_version = VALIDATION_VERSION
    if best_path.exists():
        champion, meta = checkpoint_agent(best_path)
        champion.to(env.place)
        if (meta.get("validation_version") == validation_version and
                meta.get("validation_seed") == selection_seed and meta.get("walk_energy") == energy and meta["validation"]["walk"]["lanes"] == check_env.n):
            best = meta["validation"]
            if recovery.get("comparison") == [selection_seed, check_env.n, best["score"]]:
                misses = recovery["misses"]
        else:
            best = measure(champion.actor)
            meta.update(validation=best, validation_version=validation_version, validation_seed=selection_seed, walk_energy=energy,
                        retention=retention(champion.actor, check_env, selection_seed+1))
            save(meta, best_path)
        del champion, meta
    else:
        best = measure(agent.actor)
        base_retention = retention(agent.actor, check_env, selection_seed + 1)
        save(portable(agent, "walking", update=update, validation=best, validation_version=validation_version, walk_energy=energy, validation_seed=selection_seed,
                      retention=base_retention, critic=agent.critic.state_dict(), optimizer=opt.state_dict()), best_path)
        write_progress(run, dict(phase="walk_baseline", update=update, validation=best, retention=base_retention))
    checkpoint()

    def refresh_energy():
        nonlocal energy, best, misses
        configured = read_energy(run, energy)
        if configured == energy:
            return False
        energy = configured
        champion, meta = checkpoint_agent(best_path)
        previous = best
        best = measure(champion.actor.to(env.place))
        meta.update(validation=best, walk_energy=energy, validation_version=validation_version,
                    validation_seed=selection_seed)
        save(meta, best_path)
        misses = 0
        checkpoint()
        write_progress(run, dict(phase="walk_energy_changed", update=update, walk_energy=energy,
                                 validation=best, previous_score=previous["score"]))
        return True

    def improves(result, previous):
        return (result["score"] > previous["score"] and preserves_form(result["walk"], previous["walk"]) and
                landing_tier(result["walk"], result["standing_commands"]) >=
                landing_tier(previous["walk"], previous["standing_commands"]))

    def publish_if_improved(actor, result):
        nonlocal best, misses
        if not improves(result, best):
            return False
        retained = retention(actor, check_env, selection_seed + 1)
        optimizer = opt.state_dict()
        if actor is not agent.actor:
            # A newly fitted demonstration actor has no PPO moments yet.
            optimizer = critic_optimizer_state(optimizer)
        save(dict(schema=SCHEMA, kind="walking", actor=actor.state_dict(),
                  update=update, validation=result, validation_version=validation_version, walk_energy=energy, validation_seed=selection_seed,
                  retention=retained, critic=agent.critic.state_dict(), optimizer=optimizer), best_path)
        best = result
        misses = 0
        return True

    def adopt(actor, result):
        selected = publish_if_improved(actor, result)
        if selected:
            agent.actor.load_state_dict(actor.state_dict())
            for parameter in opt.param_groups[0]["params"]:
                opt.state.pop(parameter, None)
        return selected

    def confirmed(candidate, result, row):
        if not improves(result, best):
            return False
        confirmation_seed = selection_seed + 5021
        reference, metadata = checkpoint_agent(best_path)
        del metadata
        control = assessment(reference.actor.to(env.place), check_env, confirmation_seed, energy)
        confirm = assessment(candidate, check_env, confirmation_seed, energy)
        row.update(confirmation=confirm, incumbent_confirmation=control)
        return improves(confirm, control)

    def challenge(candidate, phase, source=None):
        result = measure(candidate)
        row = dict(phase=phase, update=update, validation=result)
        if source is not None:
            row["source"] = Path(source).name
        selected = confirmed(candidate, result, row) and adopt(candidate, result)
        row["selected"] = selected
        checkpoint()
        row["walk_energy"] = energy
        write_progress(run, row)
        return selected

    for proposal in getattr(args, "try_actor", None) or ():
        if stop.exists():
            return
        challenger, _ = checkpoint_agent(proposal)
        if not isinstance(challenger, MarkerAgent):
            raise ValueError("--try-actor needs a marker policy")
        challenge(challenger.actor.to(env.place), "walk_candidate", proposal)
        del challenger

    generations = args.demo_generations
    if generations is None:
        generations = 8 if replay is None and (demo is None or supplied_plan is not None) else 0
    if stop.exists():
        return
    if generations or replay is not None:
        from .walk_transfer import distill_walk_transfer, replay_walk_demonstration
        if replay is not None:
            teacher_lanes, teacher_noise = replay["validation_lanes"], replay["actuation_noise"]
            teacher_seed = replay["validation_seed"]
            print(f"Replaying saved walking plan on {teacher_lanes} lanes with seed {teacher_seed} "
                  f"and actuation noise {teacher_noise:g}.", flush=True)
        else:
            teacher_lanes, teacher_noise = max(8, env.n), noise
            teacher_seed = seed + 74201 + update
            print(f"Searching {generations} generations of unassisted Hotfish walks.", flush=True)
        teacher_env = (env if env.n == teacher_lanes and env.noise == teacher_noise else
                       MarkerSimulator(dev, teacher_lanes, args.backend, teacher_seed, teacher_noise))
        # Teach the strongest unassisted actor. The latest PPO iterate can
        # have lost a launch that its validated predecessor already performs.
        with torch.random.fork_rng(devices=[]):
            mentor, metadata = checkpoint_agent(best_path)
        mentor.to(env.place)
        teacher_start = metadata["update"]
        del metadata
        try:
            if replay is not None:
                candidate, report = replay_walk_demonstration(mentor.actor, teacher_env, replay["teacher_plan"],
                                                              teacher_seed, should_stop=stop.exists, energy=energy)
                report["replayed_from"] = str(args.replay_demo)
            else:
                initial = supplied_plan if supplied_plan is not None else (demo or {}).get("teacher_plan")
                candidate, report = distill_walk_transfer(mentor.actor, teacher_env, teacher_seed,
                                                          generations=generations, should_stop=stop.exists,
                                                          initial_plan=initial, energy=energy)
                report["search_seed"] = teacher_seed
            report["source_update"] = teacher_start
            del mentor
        except InterruptedError:
            return
        if candidate is not None:
            result = measure(candidate)
            report["student_validation"] = result
            report["selected"] = confirmed(candidate, result, report) and adopt(candidate, result)
        demo = report
        checkpoint()
        report_path = run / "walking-teacher.json"
        tmp = report_path.with_suffix(".writing")
        tmp.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, report_path)
        write_progress(run, dict(phase="walk_demonstrations", update=update,
                                 **{key: value for key, value in report.items() if key != "teacher_plan"}))
    search = getattr(args, "gait_search", 0)
    search_every = getattr(args, "gait_search_every", 32)

    def search_feedback(*, refit=False):
        from .walk_prior_training import fit_teacher, tune
        start, metadata = checkpoint_agent(best_path)
        del metadata
        search_env = env if env.n >= 8 else MarkerSimulator(dev, 8, args.backend, seed, noise)
        actor = start.actor.to(env.place)
        if actor.prior is not None and (actor.prior.memory is None or refit):
            # Compare a physically refitted prior with an older selected actor.
            # Either one may supply the stronger starting point for PPO.
            fresh = copy.deepcopy(actor)
            fresh.prior, report = fit_teacher(fresh, search_env, seed+update+2399, stop.exists)
            write_progress(run, dict(phase="walk_feedback_fit", update=update, **report))
            if challenge(fresh, "walk_refit_candidate"):
                actor = fresh
        candidate, report = tune(actor, search_env, seed+update+3211, search, stop.exists, energy=energy)
        write_progress(run, dict(phase="walk_feedback_search", update=update, walk_energy=energy, **report))
        challenge(candidate, "walk_feedback_candidate")

    if search:
        try:
            search_feedback()
        except InterruptedError:
            return
    rounds = getattr(args, "imitation_rounds", 0)
    if rounds:
        if not demo or "teacher_plan" not in demo:
            raise ValueError("Walking imitation needs a saved physical plan. Use --demo-generations to search for one.")
        from .walk_imitation import refine
        start, _ = checkpoint_agent(best_path)
        try:
            candidate, history = refine(start.actor.to(env.place), env, demo["teacher_plan"], seed+update+1439,
                                        rounds=rounds, fit_steps=400, screen=measure, stop=stop.exists)
        except InterruptedError:
            return
        write_progress(run, dict(phase="walk_imitation", update=update, rounds=history))
        if candidate is not None:
            challenge(candidate, "walk_imitation_candidate")
        del start, candidate
    def supervise_if_due():
        nonlocal supervised_update, supervised_price
        if replay_bank is None:
            return False
        if (supervised_update is not None and supervised_price == energy
                and update - supervised_update < interval):
            return False
        from .walk_supervision import refine_gait
        print(f"Supervising gait at walking update {update} with muscle cost {energy:g} points/kJ.", flush=True)
        # Keep PPO's sampling stream independent of supervised collection/fitting.
        devices = [env.place] if env.shared else []
        with torch.random.fork_rng(devices=devices):
            mentor, metadata = checkpoint_agent(best_path)
            del metadata
            draw = seed + 93041 + update
            mentor.actor.to(env.place)
            collection_env = env if env.n >= 4 else MarkerSimulator(dev, 8, args.backend, draw, noise)

            def screen(actor):
                # The selected checkpoint has already run these exact validation
                # starts at this energy price. All fitted actors get fresh trials.
                return best if actor is mentor.actor else measure(actor)

            candidate, report, examples = refine_gait(mentor.actor, collection_env, draw, fit_steps=96,
                                                      screen=screen, stop=stop.exists, energy=energy)
        del mentor
        if supervised_price != energy:
            replay_bank.clear()
        if examples is not None:
            replay_bank.add(examples, draw)
        supervised_update, supervised_price = update, energy
        selected = candidate is not None and challenge(candidate, "walk_supervised_candidate")
        checkpoint()
        write_progress(run, dict(phase="walk_supervision", update=update, walk_energy=energy,
                                 seed=draw, replay_examples=len(replay_bank), selected=selected, report=report))
        return True

    try:
        supervise_if_due()
    except InterruptedError:
        return
    practice = WalkPractice(env, launch, seed + update)
    print(f"Walking specialist on {env.place}, {env.n} lanes, {env.inputs} inputs, starting at update {update}.", flush=True)
    last = None if args.updates is None else update + args.updates
    for next_update in count(update + 1):
        if stop.exists():
            break
        price_changed = refresh_energy()
        try:
            collected_examples = supervise_if_due()
        except InterruptedError:
            return
        if price_changed or collected_examples:
            # Supervision uses the rollout lanes for independent physical trials.
            practice = WalkPractice(env, launch, seed + next_update)
        update = next_update
        batch, stats = practice.collect(agent, args.steps, energy)
        if replay_bank is not None and len(replay_bank):
            info = ppo.update(agent, opt, batch, supervised_loss=replay_bank.loss)
            info["supervised_examples_in_replay"] = len(replay_bank)
        else:
            info = ppo.update(agent, opt, batch)
        row = dict(phase="walk_ppo", update=update, walk_energy=energy, **stats, **info)
        if update % args.eval_every == 0 or update == last or stop.exists():
            summary = measure(agent.actor)
            row["validation"] = summary
            row["improved"] = confirmed(agent.actor, summary, row) and publish_if_improved(agent.actor, summary)
            if update % args.eval_every == 0:
                misses = lower_tier_sweeps(misses, summary, best)
                row["lower_tier_sweeps"] = misses
                if misses >= 2:
                    row["recovery"] = recover_champion(agent, opt, best_path)
                    misses = 0
                    practice = WalkPractice(env, launch, seed + update)

        checkpoint()
        write_progress(run, row)
        if update == last or stop.exists():
            break
        if search and search_every and update % search_every == 0:
            try:
                search_feedback(refit=True)
            except InterruptedError:
                return
            # The search used the rollout world for independent from-rest trials.
            practice = WalkPractice(env, launch, seed + update)
