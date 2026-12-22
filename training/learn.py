"""Train a shared population of goal-conditioned posture controllers with PPO."""
import json
import os
import signal
import time
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from tempfile import NamedTemporaryFile
from types import SimpleNamespace

import numpy as np
import torch
from filelock import FileLock, Timeout
from hotfish import direct

from .body import Body, GOAL_FIELDS, TARGETS, DEFAULT_DURATION_SECONDS, MIN_DURATION_SECONDS, MAX_DURATION_SECONDS
from .cohort import COHORT_SIZE, champion_fields, evolve, member, next_member, rank
from .ppo import Policy, rollout, update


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


def previous_channels(policy):
    """Column/row positions of the pre-adduction rig in the current networks."""
    names = policy.layout["joints"]
    inputs, outputs = policy.actor[0].in_features, policy.actor[-1].out_features
    joint = [not name.startswith("shoulder01.") for name in names]
    if all(joint):
        return torch.arange(inputs), torch.arange(outputs)
    muscle = [keep for keep in joint for _ in range(2)]
    # Match Standing.observe: root motion, joint angles/rates, contacts and
    # endpoints, activations, goal, muscle strain and tension.
    mask = [True]*11 + joint*2 + [True]*14 + muscle + [True]*len(policy.layout["goals"]) + muscle*2
    if len(mask) != inputs or len(muscle) != outputs:
        raise ValueError("Unexpected standing observation or actuator layout")
    return torch.tensor(mask).nonzero().flatten(), torch.tensor(muscle).nonzero().flatten()


def previous_layout(policy, version=1):
    columns, rows = previous_channels(policy)
    layout = dict(policy.layout, version=version, inputs=len(columns),
                  joints=[n for n in policy.layout["joints"] if not n.startswith("shoulder01.")])
    if version == 1:
        layout.pop("muscle_feedback")
        layout["inputs"] -= 2*len(rows)
    return layout


def expand_weights(old, template, indices, dim, fill=0.):
    # New observations have zero influence and new shoulder outputs start at
    # equal, low antagonist excitation. Original channels retain their order.
    result = torch.full(template.shape, fill, dtype=old.dtype)
    result.index_copy_(dim, indices, old)
    return result


def expand_actor(weights, actor, cols, rows, prefix=""):
    weights[prefix+"0.weight"] = expand_weights(weights[prefix+"0.weight"], actor[0].weight, cols, 1)
    weights[prefix+"2.weight"] = expand_weights(weights[prefix+"2.weight"], actor[2].weight, rows, 0)
    weights[prefix+"2.bias"] = expand_weights(weights[prefix+"2.bias"], actor[2].bias, rows, 0, -1.)


def load(path, policy, task="standing"):
    state = torch.load(path, weights_only=True, map_location="cpu")
    if state.get("format") == "cohort-1":
        if state["layout"] != policy.layout:
            raise ValueError(f"Incompatible cohort controller in {path}")
        return state
    if state.get("task", "standing") != task:
        raise ValueError(f"Checkpoint in {path} belongs to a different training target")
    target = policy
    if (task == "standing" and state.get("format") in ("ppo-1", "ppo-2", "ppo-3")
            and policy.layout["goals"] == [*GOAL_FIELDS, "crouch"]
            and state.get("layout", {}).get("goals") == list(GOAL_FIELDS)):
        policy = old_standing_policy(target)
    if state.get("format") in ("ppo-1", "ppo-2"):
        version = int(state["format"][-1])
        if state["layout"] != previous_layout(policy, version):
            raise ValueError(f"Incompatible standing controller in {path}")
        cols, rows = previous_channels(policy)
        cols = cols[:state["layout"]["inputs"]]
        weights = state["policy"]
        expand_actor(weights, policy.actor, cols, rows, "actor.")
        expand_actor(state["best"], policy.actor, cols, rows)
        weights["critic.0.weight"] = expand_weights(weights["critic.0.weight"], policy.critic[0].weight, cols, 1)
        weights["log_std"] = expand_weights(weights["log_std"], policy.log_std, rows, 0, -.9)
        state.update(format="ppo-3", layout=policy.layout, optimizer=None, champion_eval=None,
                     seconds=-1., score=0., mean_work_j=None, mean_hold_j=None, loss_history=[],
                     loss_weights=[], loss_noise=[], mean_stand_s=None, migrated_from=version,
                     holding_since=state.get("generation", 0)+1)
    if state.get("format") != "ppo-3" or state.get("layout") != policy.layout:
        raise ValueError(f"Incompatible PPO controller in {path}")
    if policy is not target:
        add_crouch_input(state, policy)
        state["layout"] = target.layout
    return state


def import_legacy(path, policy, state):
    with np.load(path, allow_pickle=False) as old:
        layout = json.loads(str(old["layout"]))
        if layout != previous_layout(policy):
            raise ValueError(f"Incompatible standing controller in {path}")
        flat = torch.from_numpy(old["best"])
        cols, rows = previous_channels(policy)
        inputs, hidden, outputs = layout["inputs"], layout["hidden"], len(rows)
        a, b, c, d = flat.split((inputs*hidden, hidden, hidden*outputs, outputs))
        if not flat.isfinite().all():
            raise ValueError(f"Non-finite legacy champion in {path}")
        weights = {"0.weight": a.reshape(inputs, hidden).T, "0.bias": b,
                   "2.weight": c.reshape(hidden, outputs).T, "2.bias": d}
        expand_actor(weights, policy.actor, cols[:inputs], rows)
        policy.actor.load_state_dict(weights)
        for key in ("generation", "best_generation", "seconds", "score", "mean_work_j", "energy_weight"):
            if key in old:
                state[key] = old[key].item()
        state["loss_history"] = old["loss_history"].tolist() if "loss_history" in old else []
        state["loss_weights"] = old["loss_weights"].tolist() if "loss_weights" in old else [0.]*len(state["loss_history"])


def old_standing_policy(policy):
    # Only the architecture is needed to validate or expand an older checkpoint.
    layout = policy.layout
    body = SimpleNamespace(joints=[(name, 0, 0) for name in layout["joints"]],
                           actions=policy.actor[-1].out_features)
    legacy_env = SimpleNamespace(body=body, goal_fields=GOAL_FIELDS,
                                 observe=lambda: torch.empty(1, layout["inputs"]-1))
    return Policy(legacy_env)


def add_crouch_input(source, old_policy):
    width = old_policy.actor[0].in_features
    column = width - 2*old_policy.actor[-1].out_features

    def widen(matrix):
        return torch.cat((matrix[:, :column], matrix.new_zeros(matrix.shape[0], 1), matrix[:, column:]), dim=1)

    for name in ("actor.0.weight", "critic.0.weight"):
        source["policy"][name] = widen(source["policy"][name])
    source["best"]["0.weight"] = widen(source["best"]["0.weight"])
    optimizer = source.get("optimizer")
    if optimizer:
        ids = optimizer["param_groups"][0]["params"]
        for param_id, (name, _) in zip(ids, old_policy.named_parameters(), strict=True):
            if name in ("actor.0.weight", "critic.0.weight"):
                moments = optimizer["state"].get(param_id, {})
                for key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                    if key in moments:
                        moments[key] = widen(moments[key])


def initialize_cohort(env, task, path, old_crouch):
    policy = Policy(env)
    state = dict(format="cohort-1", task=task, layout=policy.layout, generation=0, best_generation=0,
                 members=[], evaluations=[None]*COHORT_SIZE, next_id=COHORT_SIZE+1, cursor=0,
                 pool_updates=0, protected_id=None, champion_id=1, champion_eval=None,
                 seconds=0., score=-1., loss_history=[], loss_weights=[], mean_work_j=None,
                 mean_hold_j=None, holding_since=1, energy_weight=DEFAULT_ENERGY_WEIGHT)
    sources = [("standing", path.with_name("controller.pt")), ("crouch", old_crouch)]
    for origin, source_path in sources:
        if source_path is None or source_path == path:
            continue
        npz = source_path.with_suffix(".npz")
        if not source_path.exists() and (origin != "standing" or not npz.exists()):
            continue
        if source_path.exists():
            source = load(source_path, policy, origin)
        else:
            source = dict(generation=0, best_generation=0, optimizer=None)
            old = old_standing_policy(policy)
            import_legacy(npz, old, source)
            source.update(policy=old.state_dict(), best=old.actor.state_dict())
            add_crouch_input(source, old)
        policy.load_state_dict(source["policy"])
        entry = member(len(state["members"])+1, policy, source["generation"])
        entry.update(best=source["best"], optimizer=source["optimizer"], best_generation=source["best_generation"])
        state["members"].append(entry)
        if source["generation"] >= state["generation"]:
            for key in ("generation", "loss_history", "loss_weights", "loss_noise", "loss_durations",
                        "holding_since", "energy_weight", "noise_percent", "duration_seconds",
                        "torch_rng", "tilt_rng", "rng_backend"):
                if key in source:
                    state[key] = source[key]
            state["loss_tasks"] = [origin]*len(state["loss_history"])
            state.update(champion_id=entry["id"], best_generation=entry["best_generation"])
        print(f"Imported {origin} learner and champion into model #{entry['id']} from {source_path.parent}", flush=True)
    imported = list(state["members"])
    while len(state["members"]) < COHORT_SIZE:
        slot = len(state["members"])
        parent = imported[slot % len(imported)] if imported else None
        policy = Policy(env)
        if parent is not None:
            policy.load_state_dict(parent["policy"])
            policy.actor.load_state_dict(parent["best"])
        if slot:
            with torch.no_grad():
                policy.actor[-1].bias.add_(torch.randn_like(policy.actor[-1].bias), alpha=.06)
        state["members"].append(member(slot+1, policy, state["generation"], parent["id"] if parent else None))
    state["best"] = next(m["best"] for m in state["members"] if m["id"] == state["champion_id"])
    return state


def trial_means(trials):
    # Each row is one policy's two evaluation starts, in the same order for
    # standalone reassessment and the regular incumbent/challenger comparison.
    values = torch.stack((trials.duration, trials.reward, trials.work_j + trials.hold_j), dim=-1)
    return values.reshape(-1, len(EVALUATION_LEANS), 3).mean(dim=1).tolist()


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
    details = {key: assessment(row, weight, noise, duration) for key, row in rows.items()}
    combined = assessment(np.mean(list(rows.values()), axis=0).tolist(), weight, noise, duration)
    if len(rows) > 1:
        combined["score"] = sum(item["score"]/TARGETS[key].max_reward_per_second
                                for key, item in details.items()) / len(rows)
    combined["by_action"] = details
    return combined


def evaluate_series(worlds, policy, tilts, weight, ready, champion, generator, noise, duration, groups=1):
    trials = {}
    for key, world in worlds.items():
        sampled = rollout(world, policy, tilts, weight, ready, champion=champion, noise_groups=groups,
                          generator=generator.manual_seed(EVALUATION_NOISE_SEED),
                          noise_percent=noise, duration_seconds=duration)
        if sampled is None:
            return None
        trials[key] = trial_means(sampled[0])
    return [dict(zip(trials, row)) for row in zip(*trials.values(), strict=True)]


def cohort_paths(run_dir=None):
    if run_dir is None:
        base = Path("training/runs/standing")
        crouch = base.parent / "crouch"
    else:
        base = Path(run_dir)
        crouch = base / "targets" / "crouch"
    return base.resolve() / "cohort.pt", crouch.resolve() / "controller.pt"


def legacy_run_paths(path, task):
    # Previously the preview handed a spawned trainer its target's controller.pt.
    directory = path.resolve().parent
    default, default_crouch = cohort_paths()
    if directory == default.parent or (task == "crouch" and directory == default_crouch.parent):
        return default, default_crouch
    if task == "crouch" and directory.name == "crouch" and directory.parent.name == "targets":
        directory = directory.parent.parent
    return cohort_paths(directory)


def training_worker(*args):
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    train(*args)


def train(bind, path, num_envs, seed, generations, stop, pause=None, backend="auto", task="standing", old_crouch=None, first_generation=None):
    if path.name == "controller.pt":
        path, inferred_crouch = legacy_run_paths(path, task)
        if old_crouch is None:
            old_crouch = inferred_crouch
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        # Also exclude older trainers still running against this directory.
        with FileLock(str(path.with_name("controller.npz.lock")), timeout=0):
            run_ppo(bind, path, num_envs, seed, generations, stop, pause, backend, task, old_crouch, first_generation)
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


def run_ppo(bind, path, num_envs, seed, generations, stop, pause, backend, task, old_crouch, first_generation):
    device = direct.Device()
    place = training_device(device, backend)
    if place.type == "cpu":
        torch.set_num_threads(1)
    torch.manual_seed(seed)
    generator = torch.Generator(device=place).manual_seed(seed)
    evaluation_rng = torch.Generator(device=place)
    champion_rng = torch.Generator(device=place)
    rng = np.random.default_rng(seed)
    body = Body(bind)
    actions = action_series(task)
    task = "+".join(actions)
    per_action = (num_envs + len(actions)-1) // len(actions)
    worlds = {key: TARGETS[key](device, body, per_action, place) for key in actions}
    assess = {key: TARGETS[key](device, body, 2*len(EVALUATION_LEANS), place) for key in actions}
    first_world = worlds[actions[0]]
    policy = Policy(first_world).to(place)
    if path.exists():
        state = load(path, policy, actions[0])
    else:
        state = initialize_cohort(first_world, task, path, old_crouch)
    previous_actions = state.get("actions", [state["task"]])
    if list(actions) != previous_actions:
        # Reserve the outgoing champion only when removing an action.
        departing = set(previous_actions).difference(actions)
        state["protected_id"] = state["champion_id"] if departing and state["champion_eval"] else None
        state.update(task=task, evaluations=[None]*COHORT_SIZE, champion_eval=None,
                     seconds=0., score=-1., mean_hold_j=None, mean_work_j=None, mean_stand_s=None, mean_action_seconds={})
    state["actions"] = list(actions)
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

    def refresh_champion():
        while not stop.is_set():
            weight, noise, duration = settings()
            previous = state["evaluations"]
            if all(item and item.get("by_action", {}).keys() == worlds.keys()
                   and (item["noise_percent"], item["duration_seconds"]) == (noise, duration)
                   for item in previous):
                if all(item["energy_weight"] == weight for item in previous):
                    return
                means = [{key: (v["seconds"], v["reward"], v["energy_j"]) for key, v in item["by_action"].items()}
                         for item in previous]
            else:
                if not champion_worlds:
                    champion_worlds.update({key: TARGETS[key](device, body, len(elites)*len(EVALUATION_LEANS), place)
                                            for key in actions})

                def keep_trial():
                    if pause is not None:
                        if pause.requested.is_set():
                            pause.acknowledged.set()
                        else:
                            pause.acknowledged.clear()
                    return not stop.is_set() and settings()[1:] == (noise, duration)

                means = evaluate_series(champion_worlds, None, EVALUATION_LEANS*len(elites), weight, keep_trial,
                                        pool_actor, champion_rng, noise, duration, groups=len(elites))
                if means is None:
                    continue

            weight, latest_noise, latest_duration = settings(force=True)
            if (latest_noise, latest_duration) != (noise, duration):
                continue
            results = [series_assessment(row, weight, noise, duration) for row in means]
            state.update(evaluations=results, duration_seconds=duration,
                         **champion_fields(state["members"], results, state["champion_id"]))
            # Member weights, optimizer and RNG here are the last committed
            # generation. Training works on private copies between checkpoints.
            save(path, state)
            print(f"Pool generation {state['generation']} | {task} champion #{state['champion_id']} | "
                  f"{state['seconds']:.2f}/{duration} s | {state['score']:.3f} pts", flush=True)
            return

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
    print(f"PPO on {place}; Hotfish on {device.adapter.name}; {per_action} episodes per action ({task}). "
          f"Starting at generation {state['generation']}.", flush=True)
    while (target is None or state["generation"] < target) and ready():
        weight, noise, duration = settings(force=True)
        slot = next_member(state)
        learner = state["members"][slot]
        policy.load_state_dict(learner["policy"])
        optimizer = torch.optim.Adam(policy.parameters(), lr=3e-4, eps=1e-5)
        if learner["optimizer"] is not None:
            optimizer.load_state_dict(deepcopy(learner["optimizer"]))
        samples = {}
        for key, world in worlds.items():
            sample = rollout(world, policy, rng.uniform(-.035, .035, (per_action, 2)), weight,
                             lambda: ready() and settings()[2] == duration,
                             generator=generator, noise_percent=noise, duration_seconds=duration)
            if sample is None:
                break
            samples[key] = sample
        if len(samples) != len(actions):
            continue
        batches = [collected for _, collected in samples.values()]
        batch = tuple(torch.cat(tensors) for tensors in zip(*batches, strict=True))
        ppo_loss = update(policy, optimizer, batch, generator, ready)
        if ppo_loss is None:
            break
        # Keep this generation's rollout statistics under its original settings.
        # Rank both actors under the latest requested settings, even after a pause.
        while not stop.is_set():
            eval_weight, eval_noise, eval_duration = settings(force=True)
            evaluated = evaluate_series(assess, policy, EVALUATION_LEANS*2, eval_weight,
                                        lambda: ready() and settings()[1:] == (eval_noise, eval_duration),
                                        elites[slot], evaluation_rng, eval_noise, eval_duration)
            eval_weight, latest_noise, latest_duration = settings(force=True)
            if evaluated is not None and (latest_noise, latest_duration) == (eval_noise, eval_duration):
                break
        if stop.is_set():
            break
        candidates = [series_assessment(row, eval_weight, eval_noise, eval_duration) for row in evaluated]
        generation = state["generation"] + 1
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
            gap = duration * maximum - episodes.fitness(weight).mean().item()
            losses.append(gap / maximum if len(actions) > 1 else gap)
        loss = sum(losses) / len(losses)
        times = {key: ep.duration.mean().item() for key, (ep, _) in samples.items()}
        mean_work = sum(ep.work_j.mean().item() for ep, _ in samples.values()) / len(actions)
        mean_hold = sum(ep.hold_j.mean().item() for ep, _ in samples.values()) / len(actions)
        prior_noise = state.get("loss_noise", [0.] * len(state["loss_history"]))
        prior_durations = state.get("loss_durations", [DEFAULT_DURATION_SECONDS] * len(state["loss_history"]))
        state.update(generation=generation,
                     loss_tasks=(state.get("loss_tasks", []) + [task])[-LOSS_WINDOW:],
                     mean_stand_s=sum(times.values()) / len(times), mean_action_seconds=times, noise_percent=noise,
                     duration_seconds=eval_duration, loss_durations=(prior_durations + [duration])[-LOSS_WINDOW:],
                     loss_noise=(prior_noise + [noise])[-LOSS_WINDOW:],
                     mean_hold_j=mean_hold,
                     energy_weight=weight, mean_work_j=mean_work, ppo_loss=ppo_loss,
                     loss_history=(state["loss_history"] + [loss])[-LOSS_WINDOW:],
                     loss_weights=(state["loss_weights"] + [weight])[-LOSS_WINDOW:])
        if all(results):
            evolve(state, policy, generator)
            for i, result in enumerate(results):
                if result is None:
                    elites[i].load_state_dict(state["members"][i]["best"])
        checkpoint()
        refresh_champion()
        print(f"Generation {generation:5d} | trained #{learner['id']} | {task} champion #{state['champion_id']} | "
              f"{state['seconds']:.2f}/{eval_duration} s | PPO loss {ppo_loss:.4f} | "
              f"mean balanced {state['mean_stand_s']:.2f} s | champion score {state['score']:.3f}", flush=True)
    device.wait_idle()
