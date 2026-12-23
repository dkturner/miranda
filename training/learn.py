"""Train a shared population of goal-conditioned posture controllers with PPO."""
import json
import os
import signal
import time
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from functools import lru_cache
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from filelock import FileLock, Timeout
from hotfish import direct

from .body import Body, TARGETS, control_world, DEFAULT_DURATION_SECONDS, MIN_DURATION_SECONDS, MAX_DURATION_SECONDS
from .cohort import COHORT_SIZE, champion_fields, evolve, member, next_member, rank, recruitment_offsets
from .collection import Collector
from .settings import PPOSettings
from .ppo import Policy, rollout, update
from .muscles import LEGACY_SPINE_LIMITS


LOSS_WINDOW = 100
DEFAULT_ENERGY_WEIGHT = 0.5  # loss points per kilojoule
ENERGY_WEIGHT_STEP = 0.25
MAX_ENERGY_WEIGHT = 10.
DEFAULT_NOISE_PERCENT = 1.
NOISE_STEP_PERCENT = .5
MAX_NOISE_PERCENT = 10.
EVALUATION_NOISE_SEED = 713
EVALUATION_LEANS = ((.018, -.012), (-.024, .013))


class PauseControl:
    def __init__(self, ctx):
        self.requested = ctx.Event()
        self.acknowledged = ctx.Event()

    def wait(self, stop, service=None):
        if self.requested.is_set():
            self.acknowledged.set()
            try:
                while self.requested.is_set() and not stop.wait(.05):
                    if service is not None:
                        service()
            finally:
                self.acknowledged.clear()
        else:
            self.acknowledged.clear()
        return not stop.is_set()


@contextmanager
def atomic_output(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = NamedTemporaryFile(dir=path.parent, delete=False)
    try:
        with temp:
            yield temp
            temp.flush()
            os.fsync(temp.fileno())
        os.replace(temp.name, path)
    finally:
        Path(temp.name).unlink(missing_ok=True)


def read_setting(path, fallback, maximum, minimum=0):
    try:
        value = json.loads(path.read_text())
    except FileNotFoundError:
        value = fallback
    if type(value) not in (int, float) or not minimum <= value <= maximum:
        raise ValueError(f"{path.name} must contain a number between {minimum} and {maximum}")
    return float(value)


def energy_weight(path, fallback):
    return read_setting(path.with_name("energy-weight.json"), fallback, MAX_ENERGY_WEIGHT)


def actuation_noise(path, fallback):
    return read_setting(path.with_name("actuation-noise.json"), fallback, MAX_NOISE_PERCENT)


def run_duration(path, fallback=DEFAULT_DURATION_SECONDS):
    setting = path.with_name("duration-seconds.json")
    value = read_setting(setting, fallback, MAX_DURATION_SECONDS, MIN_DURATION_SECONDS)
    if not value.is_integer():
        raise ValueError(f"{setting.name} must contain a whole number of seconds")
    return int(value)


def set_run_duration(path, seconds):
    write_setting(path.with_name("duration-seconds.json"), seconds)


def set_energy_weight(path, value):
    write_setting(path.with_name("energy-weight.json"), value)


def set_actuation_noise(path, value):
    write_setting(path.with_name("actuation-noise.json"), value)


def write_setting(path, value):
    with atomic_output(path) as stream:
        stream.write(json.dumps(value).encode())


def save(path, state):
    with atomic_output(path) as stream:
        torch.save(state, stream)


def load(path, policy, task="standing"):
    state = torch.load(path, weights_only=True, map_location="cpu")
    return validate_cohort(state, policy, path)


def upgrade_shoulder_policy(state, policy):
    """Extend only the known 32-action standing layout, including its Adam moments."""
    from .control import SHOULDERS

    layout = policy.layout
    added = len(SHOULDERS)
    impedance = dict(layout["impedance"])
    del impedance["shoulder_joints"]
    for key in ("action_blocks", "ranges", "time_constants_s", "max_rates"):
        impedance[key] = impedance[key][:-1]
    old = dict(layout, version=7, impedance=impedance, inputs=layout["inputs"]-added,
               actions=layout["actions"][:-added], observations=layout["observations"][:-added])
    if state["layout"] != old:
        return

    def extend(value, shape, fill):
        if value.shape == shape:
            return value
        result = value.new_full(shape, fill)
        result[tuple(slice(n) for n in value.shape)] = value
        return result

    def extend_network(saved, template):
        for name, target in template.items():
            fill = -2.5 if name == "log_std" else int(name.endswith((".variance", ".continuous")))
            saved[name] = extend(saved[name], target.shape, fill)

    for entry in state["members"]:
        extend_network(entry["policy"], policy.state_dict())
        extend_network(entry["best"], policy.actor.state_dict())
        optimizer = entry["optimizer"]
        if optimizer:
            for index, parameter in zip(optimizer["param_groups"][0]["params"], policy.parameters(), strict=True):
                for key, value in optimizer["state"].get(index, {}).items():
                    if key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                        optimizer["state"][index][key] = extend(value, parameter.shape, 0)
    state["best"] = next(entry["best"] for entry in state["members"] if entry["id"] == state["champion_id"])
    state["layout"] = layout


def validate_cohort(state, policy, path):
    layout = policy.layout
    saved_layout = state.get("layout", {})
    if state.get("format") == "cohort-muscles-v1" and saved_layout.get("version") == 7 and layout.get("version") == 8:
        upgrade_shoulder_policy(state, policy)
    if state.get("format") == "cohort-muscles-v1" and "impedance" not in layout and saved_layout != layout:
        # Allow only the known spine and reward revisions. Scores under the old
        # objective cannot be reconstructed from the saved episode totals.
        previous = dict(layout)
        if layout.get("rewards") == {"standing": 2, "crouch": 2} and saved_layout.get("rewards") == {"standing": 1, "crouch": 1}:
            previous["rewards"] = saved_layout["rewards"]
        if "shared_spine_pivot" in layout and "shared_spine_pivot" not in saved_layout:
            del previous["shared_spine_pivot"]
            previous["hinges"] = [dict(h, limits=LEGACY_SPINE_LIMITS.get(h["name"], h["limits"])) for h in layout["hinges"]]
        if previous == saved_layout:
            state.update(layout=layout, evaluations=[None]*len(state["members"]), champion_eval=None,
                         seconds=0., score=-1., mean_hold_j=None, mean_work_j=None, mean_stand_s=None,
                         mean_action_seconds={}, muscle_reports={}, ppo_metrics={}, ppo_loss=None,
                         loss_history=[], loss_noise=[], loss_tasks=[], loss_durations=[], loss_weights=[])
    if state.get("format") != "cohort-muscles-v1" or state.get("layout") != layout:
        raise ValueError(f"Incompatible motor dynamics or policy schema in {path}. Use a fresh --run-dir.")
    return state


def initialize_cohort(env, task, path, old_crouch, config=None):
    sources = [path.with_name("controller.pt"), path.with_name("controller.npz")]
    if old_crouch is not None:
        sources.extend((old_crouch, old_crouch.with_suffix(".npz")))
    for source in sources:
        if source.exists():
            raise ValueError(f"Prior actuator experiment at {source}. Use a fresh --run-dir.")
    count = config.members if config else COHORT_SIZE
    policy = Policy(env, config)
    state = dict(format="cohort-muscles-v1", task=task, layout=policy.layout, generation=0, best_generation=0,
                 members=[], evaluations=[None]*count, next_id=count+1, cursor=0,
                 pool_updates=0, protected_id=None, champion_id=1, champion_eval=None,
                 seconds=0., score=-1., loss_history=[], loss_weights=[], mean_work_j=None,
                 mean_hold_j=None, holding_since=1, energy_weight=0. if config and config.stance else DEFAULT_ENERGY_WEIGHT)
    for slot in range(count):
        if slot:
            policy = Policy(env, config)
            if not (config and config.stance):
                with torch.no_grad():
                    policy.actor[-1].bias.add_(torch.randn_like(policy.actor[-1].bias), alpha=.06)
        state["members"].append(member(slot+1, policy, state["generation"]))
    state["best"] = next(m["best"] for m in state["members"] if m["id"] == state["champion_id"])
    return state


@lru_cache(maxsize=16)
def selection_leans(generation, seed):
    epoch = generation // 10
    rng = np.random.default_rng(np.random.SeedSequence([seed, epoch, 713]))
    return EVALUATION_LEANS + tuple(map(tuple, rng.uniform(-.045,.045,(2,2)).tolist()))


def trial_means(trials, starts=None):
    # Each row is one policy's two evaluation starts, in the same order for
    # standalone reassessment and the regular incumbent/challenger comparison.
    values = torch.stack((trials.duration, trials.reward, trials.work_j + trials.hold_j), dim=-1)
    return values.reshape(-1, starts or len(EVALUATION_LEANS), 3).mean(dim=1).tolist()


def assessment(means, weight, noise, duration):
    seconds, reward, energy_j = means
    return dict(seconds=seconds, reward=reward, energy_j=energy_j, score=reward-weight*energy_j/1000,
                energy_weight=weight, noise_percent=noise, duration_seconds=duration, grounded_start=True)


def action_series(actions):
    if isinstance(actions, str):
        actions = (actions,)
    if not isinstance(actions, (tuple, list)) or not actions or any(not isinstance(key, str) or key not in TARGETS for key in actions):
        raise ValueError(f"Select at least one training action from {', '.join(TARGETS)}")
    return tuple(key for key in TARGETS if key in actions)


def training_actions(path):
    try:
        stored = json.loads(path.with_name("training-actions.json").read_text())
    except FileNotFoundError:
        stored = list(TARGETS)
    return action_series(stored)


def series_assessment(rows, weight, noise, duration):
    recovery = rows.get("recovery")
    rows = {k:v for k,v in rows.items() if k != "recovery"}
    details = {key: assessment(row, weight, noise, duration) for key, row in rows.items()}
    combined = assessment(np.mean(list(rows.values()), axis=0).tolist(), weight, noise, duration)
    if len(rows) > 1:
        combined["score"] = sum(item["score"]/TARGETS[key].max_reward_per_second
                                for key, item in details.items()) / len(rows)
    # Task reward and effort must count even when lifetimes differ by a tick.
    # Bound the effort deduction so an immediate fall cannot earn a better
    # value than completing the same movement economically.
    values = [v["seconds"] + max(-.5*v["seconds"], v["score"]/TARGETS[k].max_reward_per_second)
              for k, v in details.items()]
    # The harmonic mean keeps a strong action from hiding failure on another.
    combined["selection_value"] = len(values)/sum(1/v for v in values) if min(values) > 0 else 0.
    if recovery is not None:
        combined["recovery"] = recovery
    combined["by_action"] = details
    return combined


def evaluate_series(worlds, policy, tilts, weight, ready, champion, generator, noise, duration, groups=1, interval=4):
    trials = {}
    recovery = None
    starts = len(tilts)//(2 if policy is not None else groups)
    for key, world in worlds.items():
        noise_seed = 92817 if getattr(world,"stance",None) is not None else EVALUATION_NOISE_SEED
        extra = None
        if starts > len(EVALUATION_LEANS):
            extra = (len(EVALUATION_LEANS), torch.Generator(device=world.place).manual_seed(noise_seed+1))
        sampled = rollout(world, policy, tilts, weight, ready, champion=champion, noise_groups=groups,
                          generator=generator.manual_seed(noise_seed),
                          noise_percent=noise, duration_seconds=duration, interval=interval, extra_noise=extra)
        if sampled is None:
            return None
        trials[key] = trial_means(sampled[0], starts)
        if getattr(world,"stance",None) is not None:
            recovery = sampled[0].muscle_report
    if recovery is not None:
        trials["recovery"] = recovery
    return [dict(zip(trials, row)) for row in zip(*trials.values(), strict=True)]


def cohort_paths(run_dir=None):
    if run_dir is None:
        base = Path("training/runs/ppo-v3")
        crouch = base / "targets" / "crouch"
    else:
        base = Path(run_dir)
        crouch = base / "targets" / "crouch"
    return base.resolve() / "cohort.pt", crouch.resolve() / "controller.pt"


def training_worker(*args):
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    train(*args)


def train(bind, path, num_envs, seed, generations, stop, pause=None, backend="auto", task="standing", old_crouch=None, first_generation=None, config=None, compile_control=True):
    if path.name == "controller.pt":
        raise ValueError(f"Prior controller path {path}. Use a fresh --run-dir for muscle training.")
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        # Also exclude older trainers still running against this directory.
        with FileLock(str(path.with_name("controller.npz.lock")), timeout=0):
            run_ppo(bind, path, num_envs, seed, generations, stop, pause, backend, task, old_crouch, first_generation, config, compile_control)
    except Timeout as error:
        raise RuntimeError(f"Another trainer is writing to {path.parent}") from error


def training_device(device, backend):
    if backend != "cpu" and torch.cuda.is_available():
        ordinal = device.cuda_sharing.device_index
        if ordinal is not None:
            return torch.device("cuda", ordinal)
    if backend == "cuda":
        raise RuntimeError(f"PyTorch CUDA / Hotfish sharing unavailable on {device.adapter.name}: "
                           f"{device.cuda_sharing.unavailable_reason or 'no matching CUDA device'}")
    return torch.device("cpu")


def run_ppo(bind, path, num_envs, seed, generations, stop, pause, backend, task, old_crouch, first_generation, config, compile_control=True):
    persisted = torch.load(path, weights_only=True, map_location="cpu") if path.exists() else None
    config = config or PPOSettings(**(persisted or {}).get("ppo_settings", {}))
    device = direct.Device()
    place = training_device(device, backend)
    if place.type == "cpu":
        torch.set_num_threads(1)
    torch.manual_seed(seed)
    generator = torch.Generator(device=place).manual_seed(seed)
    evaluation_rng = torch.Generator(device=place)
    champion_rng = torch.Generator(device=place)
    rng = np.random.default_rng(seed)
    body = Body(bind, braced=config.stance)
    actions = action_series(task)
    if config.stance and actions != ("standing",):
        raise ValueError("Impedance-v1 trains standing only")
    task = "+".join(actions)
    lane_count = max(num_envs, len(actions))
    quotas = {key: lane_count//len(actions) + int(i < lane_count%len(actions)) for i,key in enumerate(actions)}
    worlds = {key: control_world(key, device, body, n, place, compile_control=compile_control) for key,n in quotas.items()}
    def starts_at(generation):
        if config.stance:
            selection_rng = np.random.default_rng(np.random.SeedSequence([seed,generation//10,25157]))
            return tuple(map(tuple,selection_rng.uniform(-.035,.035,(6,2)).tolist()))*2
        return selection_leans(generation,seed)
    assess = {key: control_world(key, device, body, 2*len(starts_at(0)), place, compile_control=compile_control) for key in actions}
    first_world = worlds[actions[0]]
    policy = Policy(first_world, config).to(place)
    if persisted is not None:
        state = validate_cohort(persisted, policy, path)
        if "ppo_settings" not in state or PPOSettings(**state["ppo_settings"]) != config:
            raise ValueError("PPO settings differ from saved cohort. Use a fresh --run-dir.")
    else:
        state = initialize_cohort(first_world, task, path, old_crouch, config)
        state["ppo_settings"] = asdict(config)
    count = len(state["members"])
    previous_actions = state.get("actions", [state["task"]])
    if list(actions) != previous_actions:
        # Reserve the outgoing champion only when removing an action.
        departing = set(previous_actions).difference(actions)
        state["protected_id"] = state["champion_id"] if count > 1 and departing and state["champion_eval"] else None
        state.update(task=task, evaluations=[None]*count, champion_eval=None,
                     seconds=0., score=-1., mean_hold_j=None, mean_work_j=None, mean_stand_s=None, mean_action_seconds={})
    state.update(actions=list(actions), ppo_settings=asdict(config), training_seed=seed, num_envs=num_envs, lane_quotas=quotas,
                 resume_boundary="fresh episodes")
    if "tilt_rng" in state:
        rng.bit_generator.state = json.loads(state["tilt_rng"])
        if state["rng_backend"] == place.type:
            generator.set_state(state["torch_rng"])
        else:
            generator.manual_seed(seed + state["generation"])

    elites = [deepcopy(policy.actor) for _ in state["members"]]
    for actor, entry in zip(elites, state["members"]):
        actor.load_state_dict(entry["best"])
    champion_worlds = {}
    collectors = {}
    reusable_worlds = worlds.copy()

    assessment_wall = 0.
    def timed_assess(*args, **kwargs):
        nonlocal assessment_wall
        start = time.perf_counter()
        result = evaluate_series(*args, **kwargs)
        assessment_wall += time.perf_counter() - start
        return result

    def archive_update():
        row = state.get("last_update")
        if row:
            dest = path.parent / "history" / f"{row['generation']:08d}.json"
            if not dest.exists():
                dest.parent.mkdir(exist_ok=True)
                with atomic_output(dest) as stream:
                    stream.write((json.dumps(row, allow_nan=False)+"\n").encode())

    def pool_actor(obs):
        return torch.cat([actor(chunk) for actor, chunk in zip(elites, obs.chunk(len(elites)))])

    def checkpoint():
        state.update(torch_rng=generator.get_state(), rng_backend=place.type,
                     tilt_rng=json.dumps(rng.bit_generator.state))
        save(path, state)

    selected = None
    next_poll = 0.

    def settings(force=False):
        nonlocal selected, next_poll
        now = time.monotonic()
        if force or now >= next_poll:
            selected = (energy_weight(path, state["energy_weight"]),
                        actuation_noise(path, state.get("noise_percent", DEFAULT_NOISE_PERCENT)),
                        run_duration(path, state.get("duration_seconds", DEFAULT_DURATION_SECONDS)))
            next_poll = now + .15
        return selected

    def refresh_champion(persist=True):
        while not stop.is_set():
            weight, noise, duration = settings()
            previous = state["evaluations"]
            starts = starts_at(state["generation"])
            if state.get("selection_leans") == starts and all(item and item.get("by_action", {}).keys() == worlds.keys()
                   and (item["noise_percent"], item["duration_seconds"]) == (noise, duration)
                   for item in previous):
                if all(item["energy_weight"] == weight and "selection_value" in item for item in previous):
                    return
                means = [{key: (v["seconds"], v["reward"], v["energy_j"]) for key, v in item["by_action"].items()}
                         for item in previous]
                for row,item in zip(means,previous):
                    if "recovery" in item:
                        row["recovery"] = item["recovery"]
            else:
                if not champion_worlds:
                    champion_worlds.update({key: control_world(key, device, body, len(elites)*len(starts), place, compile_control=compile_control)
                                            for key in actions})

                def keep_trial():
                    if pause is not None:
                        if pause.requested.is_set():
                            pause.acknowledged.set()
                        else:
                            pause.acknowledged.clear()
                    return not stop.is_set() and settings()[1:] == (noise, duration)

                means = timed_assess(champion_worlds, None, starts*len(elites), weight, keep_trial,
                                        pool_actor, champion_rng, noise, duration, groups=len(elites), interval=config.interval)
                if means is None:
                    continue

            weight, latest_noise, latest_duration = settings(force=True)
            if (latest_noise, latest_duration) != (noise, duration):
                continue
            results = [series_assessment(row, weight, noise, duration) for row in means]
            state.update(evaluations=results, selection_leans=starts, duration_seconds=duration,
                         **champion_fields(state["members"], results, state["champion_id"]))
            # Member weights, optimizer and RNG here are the last committed
            # generation. Training works on private copies between checkpoints.
            if persist:
                save(path, state)
            print(f"Pool generation {state['generation']} | {task} champion #{state['champion_id']} | "
                  f"{state['seconds']:.2f}/{duration} s | {state['score']:.3f} pts", flush=True)
            return

    search_worlds = {}
    search_rng = torch.Generator(device=place)

    def propose(incumbent, outgoing):
        # Screen offspring on independent starts. The usual full assessment
        # against the cohort still runs before the new member can be champion.
        offsets = recruitment_offsets(incumbent.layout["joints"], generator, place)
        groups = len(offsets)
        tilts = rng.uniform(-.035, .035, (2, 2)).tolist()
        if not search_worlds:
            search_worlds.update({key: control_world(key, device, body, groups*len(tilts), place, compile_control=compile_control) for key in actions})
        bias = offsets.repeat_interleave(len(tilts), dim=0)
        weight, noise, duration = settings(force=True)

        def keep_trial():
            return (not stop.is_set() and (pause is None or not pause.requested.is_set())
                    and settings() == (weight, noise, duration))

        rows = timed_assess(search_worlds, None, tilts*groups, weight, keep_trial,
                               lambda obs: incumbent.actor(obs) + bias, search_rng, noise, duration,
                               groups=groups, interval=config.interval)
        if rows is None:
            return None
        results = [series_assessment(row, weight, noise, duration) for row in rows]
        winner = max(range(groups), key=lambda i: rank(results[i]))
        if not winner or rank(results[winner])[0] - rank(results[0])[0] < .05:
            return None
        # Check the proposed child again on the longer, rotating selection suite
        # before discarding the outgoing member. Include the incumbent so the
        # trial uses the same paired noise as other champion comparisons.
        starts = state["selection_leans"]
        def compare(obs):
            parent, child = incumbent.actor(obs).chunk(2)
            return torch.cat((parent, child + offsets[winner]))
        validation = timed_assess(assess, None, starts*2, weight, keep_trial, compare,
                                     search_rng, noise, duration, groups=2, interval=config.interval)
        if validation is None or settings(force=True) != (weight, noise, duration):
            return None
        if (outgoing["energy_weight"], outgoing["noise_percent"], outgoing["duration_seconds"]) != (weight, noise, duration):
            return None
        child = series_assessment(validation[1], weight, noise, duration)
        return offsets[winner] if rank(child)[0] > rank(outgoing)[0] + .05 else None

    def ready():
        refresh_champion()
        return not stop.is_set() and (pause is None or pause.wait(stop, refresh_champion))

    checkpoint()
    initial = state["generation"]
    if first_generation is not None:
        if first_generation.value < 0:
            first_generation.value = initial
        initial = first_generation.value
    target = None if generations is None else initial + generations
    print(f"PPO on {place}; Hotfish on {device.adapter.name}; {config.block_steps} decisions per lane, quotas {quotas} ({task}). "
          f"Starting at generation {state['generation']}.", flush=True)
    archive_update()
    while target is None or state["generation"] < target:
        update_start = time.perf_counter()
        assessment_start = assessment_wall
        if not ready():
            break
        weight, noise, duration = settings(force=True)
        slot = next_member(state)
        learner = state["members"][slot]
        policy.load_state_dict(learner["policy"])
        optimizer = torch.optim.Adam(policy.parameters(), lr=3e-4, eps=1e-5)
        if learner["optimizer"] is not None:
            optimizer.load_state_dict(deepcopy(learner["optimizer"]))
        started = time.perf_counter()
        samples = {}
        # Lanes continue across policy blocks. Every action in the block is
        # drawn from this learner before any optimizer step.
        for key in actions:
            identity = (learner["id"], key)
            if identity not in collectors:
                world = reusable_worlds.pop(key, None)
                if world is None:
                    world = control_world(key, device, body, quotas[key], place, compile_control=compile_control)
                collectors[identity] = Collector(world, rng.uniform(-.035, .035, (world.batch, 2)),
                                                 horizon=config.episode_decisions)
            sample = collectors[identity].collect(policy, generator, rng, weight, noise, ready)
            if sample is None:
                break
            samples[key] = sample
        collection_seconds = time.perf_counter()-started
        if len(samples) != len(actions):
            continue
        batches = [collected for _, collected in samples.values()]
        batch = tuple(torch.cat(tensors) for tensors in zip(*batches, strict=True))
        started = time.perf_counter()
        ppo_loss = update(policy, optimizer, batch, generator, ready)
        optimization_seconds = time.perf_counter()-started
        if ppo_loss is None:
            break
        # Keep this generation's rollout statistics under its original settings.
        # Rank both actors under the latest requested settings, even after a pause.
        while not stop.is_set():
            eval_weight, eval_noise, eval_duration = settings(force=True)
            evaluated = timed_assess(assess, policy, state["selection_leans"]*2, eval_weight,
                                        lambda: ready() and settings()[1:] == (eval_noise, eval_duration),
                                        elites[slot], evaluation_rng, eval_noise, eval_duration, interval=config.interval)
            eval_weight, latest_noise, latest_duration = settings(force=True)
            if evaluated is not None and (latest_noise, latest_duration) == (eval_noise, eval_duration):
                break
        if stop.is_set():
            break
        candidates = [series_assessment(row, eval_weight, eval_noise, eval_duration) for row in evaluated]
        generation = state["generation"] + 1
        if config.stance:
            from .control import improves_recovery
            improved = improves_recovery(candidates[1], candidates[0])
        else:
            improved = rank(candidates[1]) > rank(candidates[0])
        if improved:
            elites[slot].load_state_dict(policy.actor.state_dict())
            learner.update(best=deepcopy(policy.actor.state_dict()), best_generation=generation)
        learner.update(policy=deepcopy(policy.state_dict()), optimizer=optimizer.state_dict(),
                       updates=learner["updates"]+1)
        results = state["evaluations"]
        # A setting can change after the last physics step. Refresh all other
        # scores before ranking this candidate with the rest of the cohort.
        if not all(r and (r["energy_weight"], r["noise_percent"], r["duration_seconds"])
                   == (eval_weight, eval_noise, eval_duration) for r in results):
            results = [None]*len(elites)
        results[slot] = candidates[int(improved)]
        state.update(evaluations=results, cursor=(slot+1) % len(elites), pool_updates=state["pool_updates"]+1)
        if all(results):
            state.update(champion_fields(state["members"], results, state["champion_id"]))
        else:
            state["champion_eval"] = None
        losses = []
        for key, (episodes, _) in samples.items():
            maximum = TARGETS[key].max_reward_per_second
            span = config.block_steps*config.interval/60
            gap = maximum - episodes.fitness(weight).mean().item()/span
            losses.append(gap / maximum if len(actions) > 1 else gap)
        loss = sum(losses) / len(losses)
        times = {key: (ep.muscle_report["completed_seconds"]/ep.muscle_report["resets"]
                       if ep.muscle_report["resets"] else None) for key,(ep,_) in samples.items()}
        reports = [ep.muscle_report for ep,_ in samples.values()]
        resets = sum(r["resets"] for r in reports)
        avg_seconds = sum(r["completed_seconds"] for r in reports)/resets if resets else None
        mean_work = sum(ep.work_j.mean().item() for ep, _ in samples.values()) / len(actions)
        mean_hold = sum(ep.hold_j.mean().item() for ep, _ in samples.values()) / len(actions)
        prior_noise = state.get("loss_noise", [0.] * len(state["loss_history"]))
        prior_durations = state.get("loss_durations", [DEFAULT_DURATION_SECONDS] * len(state["loss_history"]))
        state.update(generation=generation, ppo_metrics=dict(policy.update_metrics, samples=len(batch[0]),
                     collection_seconds=collection_seconds, optimization_seconds=optimization_seconds,
                     decisions_per_second=len(batch[0])/collection_seconds), muscle_reports={key: ep.muscle_report for key, (ep, _) in samples.items()},
                     loss_tasks=(state.get("loss_tasks", []) + [task])[-LOSS_WINDOW:],
                     mean_stand_s=avg_seconds, mean_action_seconds=times, noise_percent=noise,
                     duration_seconds=eval_duration, loss_durations=(prior_durations + [duration])[-LOSS_WINDOW:],
                     loss_noise=(prior_noise + [noise])[-LOSS_WINDOW:],
                     mean_hold_j=mean_hold,
                     energy_weight=weight, mean_work_j=mean_work, ppo_loss=ppo_loss,
                     loss_history=(state["loss_history"] + [loss])[-LOSS_WINDOW:],
                     loss_weights=(state["loss_weights"] + [weight])[-LOSS_WINDOW:])
        if count > 1 and all(results):
            evolve(state, policy, generator, propose)
            live_ids = {entry["id"] for entry in state["members"]}
            for identity in [k for k in collectors if k[0] not in live_ids]:
                reusable_worlds[identity[1]] = collectors.pop(identity).env
            for i, result in enumerate(results):
                if result is None:
                    elites[i].load_state_dict(state["members"][i]["best"])
        refresh_champion(persist=False)
        elapsed = time.perf_counter() - update_start
        state["last_update"] = dict(generation=generation, dynamics=policy.layout["dynamics"], member=learner["id"],
            updates=learner["updates"], actions=list(actions), samples=len(batch[0]), optimized_return={
                k:ep.muscle_report.get("optimized_reward_sum") for k,(ep,_) in samples.items()},
            residual_bound_fraction={k:ep.muscle_report.get("residual_bound_fraction") for k,(ep,_) in samples.items()},
            episode_seconds=times, failure_causes={k:ep.muscle_report.get("failure_causes",{}) for k,(ep,_) in samples.items()},
            work_J=mean_work, holding_J=mean_hold, energy_weight=weight, noise_percent=noise,
            ppo=policy.update_metrics, candidate_assessment=candidates[1], promoted=improved,
            muscle_reports=state["muscle_reports"], assessment=state["champion_eval"], evaluation_leans=state["selection_leans"],
            training_seed=seed, evaluation_noise_seed=92817 if config.stance else EVALUATION_NOISE_SEED,
            evaluation_extra_noise_seed=92818 if config.stance else EVALUATION_NOISE_SEED+1, collection_seconds=collection_seconds,
            optimization_seconds=optimization_seconds, assessment_seconds=assessment_wall-assessment_start,
            update_seconds=elapsed, decisions_per_second=len(batch[0])/elapsed)
        checkpoint()
        archive_update()
        print(f"Generation {generation:5d} | trained #{learner['id']} | {task} champion #{state['champion_id']} | "
              f"{state['seconds']:.2f}/{eval_duration} s | PPO loss {ppo_loss:.4f} | "
              f"{len(batch[0])} decisions | champion score {state['score']:.3f}", flush=True)
    device.wait_idle()
