"""Train a Torch actor-critic with PPO and retain the best evaluated standing policy."""
import json
import os
import signal
import shutil
import time
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from filelock import FileLock, Timeout
from hotfish import direct

from .body import Body, Standing, DEFAULT_DURATION_SECONDS, MIN_DURATION_SECONDS, MAX_DURATION_SECONDS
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


def load(path, policy):
    state = torch.load(path, weights_only=True, map_location="cpu")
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


def trial_means(trials):
    # Each row is one policy's two evaluation starts, in the same order for
    # standalone reassessment and the regular incumbent/challenger comparison.
    values = torch.stack((trials.duration, trials.reward, trials.work_j + trials.hold_j), dim=-1)
    return values.reshape(-1, len(EVALUATION_LEANS), 3).mean(dim=1).tolist()


def assessment(means, weight, noise, duration):
    seconds, reward, energy_j = means
    return dict(seconds=seconds, reward=reward, energy_j=energy_j, score=reward-weight*energy_j/1000,
                energy_weight=weight, noise_percent=noise, duration_seconds=duration)


def training_worker(*args):
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    train(*args)


def train(bind, path, num_envs, seed, generations, stop, pause=None, backend="auto"):
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        # Also exclude older trainers still running against this directory.
        with FileLock(str(path.with_name("controller.npz.lock")), timeout=0):
            run_ppo(bind, path, num_envs, seed, generations, stop, pause, backend)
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


def run_ppo(bind, path, num_envs, seed, generations, stop, pause, backend):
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
    env = Standing(device, body, num_envs, place)
    assess = Standing(device, body, 2*len(EVALUATION_LEANS), place)
    champion_world = None
    policy = Policy(env).to(place)
    optimizer = torch.optim.Adam(policy.parameters(), lr=3e-4, eps=1e-5)
    champion = deepcopy(policy.actor)
    state = dict(format="ppo-3", layout=policy.layout, generation=0, best_generation=0, score=-1.,
                 seconds=0., loss_history=[], loss_weights=[], mean_work_j=None, mean_hold_j=None, holding_since=1,
                 energy_weight=DEFAULT_ENERGY_WEIGHT)
    if path.exists():
        state = load(path, policy)
        policy.load_state_dict(state["policy"])
        if state["optimizer"] is None:
            backup = path.with_name(f"controller-v{state.pop('migrated_from')}.pt")
            if not backup.exists():
                with path.open("rb") as original, atomic_output(backup) as stream:
                    shutil.copyfileobj(original, stream)
            print(f"Extended the policy for the articulated shoulders. Previous checkpoint: {backup}", flush=True)
        else:
            optimizer.load_state_dict(state["optimizer"])
        champion.load_state_dict(state["best"])
        rng.bit_generator.state = json.loads(state["tilt_rng"])
        if state["rng_backend"] == place.type:
            generator.set_state(state["torch_rng"])
        else:
            generator.manual_seed(seed + state["generation"])
    else:
        legacy = path.with_name("controller.npz")
        if legacy.exists():
            import_legacy(legacy, policy, state)
            state.update(seconds=-1., mean_work_j=None, loss_history=[], loss_weights=[])
            print(f"Initialized PPO from the champion in {legacy.name}.", flush=True)
        champion.load_state_dict(policy.actor.state_dict())

    def checkpoint():
        state.update(policy=policy.state_dict(), optimizer=optimizer.state_dict(), best=champion.state_dict(),
                     torch_rng=generator.get_state(), rng_backend=place.type,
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
        nonlocal champion_world
        while not stop.is_set():
            weight, noise, duration = settings()
            previous = state.get("champion_eval")
            if (previous and previous["noise_percent"] == noise
                    and previous.get("duration_seconds", DEFAULT_DURATION_SECONDS) == duration):
                if previous["energy_weight"] == weight:
                    return
                means = previous["seconds"], previous["reward"], previous["energy_j"]
            else:
                if champion_world is None:
                    champion_world = Standing(device, body, len(EVALUATION_LEANS), place)

                def keep_trial():
                    if pause is not None:
                        if pause.requested.is_set():
                            pause.acknowledged.set()
                        else:
                            pause.acknowledged.clear()
                    return not stop.is_set() and settings()[1:] == (noise, duration)

                sampled = rollout(champion_world, None, EVALUATION_LEANS, weight, keep_trial,
                                  champion=champion, generator=champion_rng.manual_seed(EVALUATION_NOISE_SEED),
                                  noise_percent=noise, duration_seconds=duration)
                if sampled is None:
                    continue
                means, = trial_means(sampled[0])

            weight, latest_noise, latest_duration = settings(force=True)
            if (latest_noise, latest_duration) != (noise, duration):
                continue
            current = assessment(means, weight, noise, duration)
            changes = dict(champion_eval=current, duration_seconds=duration, seconds=current["seconds"], score=current["score"])
            # The learner may be mid-minibatch. Only amend the last committed
            # checkpoint, so resuming can never pick up a partial PPO update.
            committed = torch.load(path, weights_only=True, map_location="cpu")
            committed.update(changes)
            save(path, committed)
            state.update(changes)
            print(f"Champion {state['best_generation']} reassessed | {current['seconds']:.2f}/{duration} s | "
                  f"{current['score']:.3f} pts at {weight:g} pts/kJ, {noise:g}% noise", flush=True)
            return

    def ready():
        refresh_champion()
        return not stop.is_set() and (pause is None or pause.wait(stop, refresh_champion))

    if not path.exists() or state.get("optimizer") is None:
        checkpoint()
    target = None if generations is None else state["generation"] + generations
    print(f"PPO on {place}; Hotfish on {device.adapter.name}; {num_envs} parallel environments. "
          f"Starting at generation {state['generation']}.", flush=True)
    while (target is None or state["generation"] < target) and ready():
        weight, noise, duration = settings(force=True)
        sample = rollout(env, policy, rng.uniform(-.035, .035, (num_envs, 2)), weight,
                         lambda: ready() and settings()[2] == duration,
                         generator=generator, noise_percent=noise, duration_seconds=duration)
        if sample is None:
            continue
        episodes, batch = sample
        ppo_loss = update(policy, optimizer, batch, generator, ready)
        if ppo_loss is None:
            break
        # Keep this generation's rollout statistics under its original settings.
        # Rank both actors under the latest requested settings, even after a pause.
        while not stop.is_set():
            eval_weight, eval_noise, eval_duration = settings(force=True)
            evaluated = rollout(assess, policy, EVALUATION_LEANS*2, eval_weight,
                                lambda: ready() and settings()[1:] == (eval_noise, eval_duration),
                                champion=champion, generator=evaluation_rng.manual_seed(EVALUATION_NOISE_SEED),
                                noise_percent=eval_noise, duration_seconds=eval_duration)
            eval_weight, latest_noise, latest_duration = settings(force=True)
            if evaluated is not None and (latest_noise, latest_duration) == (eval_noise, eval_duration):
                break
        if stop.is_set():
            break
        candidates = [assessment(means, eval_weight, eval_noise, eval_duration) for means in trial_means(evaluated[0])]
        generation = state["generation"] + 1
        winner = int((candidates[1]["seconds"], candidates[1]["score"]) >
                     (candidates[0]["seconds"], candidates[0]["score"]))
        best = candidates[winner]
        if winner:
            champion.load_state_dict(policy.actor.state_dict())
            state["best_generation"] = generation
        loss = duration - episodes.fitness(weight).mean().item()
        prior_noise = state.get("loss_noise", [0.] * len(state["loss_history"]))
        prior_durations = state.get("loss_durations", [DEFAULT_DURATION_SECONDS] * len(state["loss_history"]))
        state.update(generation=generation, champion_eval=best, score=best["score"], seconds=best["seconds"],
                     mean_stand_s=episodes.duration.mean().item(), noise_percent=noise,
                     duration_seconds=eval_duration, loss_durations=(prior_durations + [duration])[-LOSS_WINDOW:],
                     loss_noise=(prior_noise + [noise])[-LOSS_WINDOW:],
                     mean_hold_j=episodes.hold_j.mean().item(),
                     energy_weight=weight, mean_work_j=episodes.work_j.mean().item(), ppo_loss=ppo_loss,
                     loss_history=(state["loss_history"] + [loss])[-LOSS_WINDOW:],
                     loss_weights=(state["loss_weights"] + [weight])[-LOSS_WINDOW:])
        checkpoint()
        print(f"Generation {generation:5d} | champion {state['best_generation']:5d} | "
              f"standing {best['seconds']:.2f}/{eval_duration} s | PPO loss {ppo_loss:.4f} | "
              f"training stand {state['mean_stand_s']:.2f} s | noise {noise:g}% | champion score {best['score']:.3f} ({eval_weight:g} pts/kJ, {eval_noise:g}% noise) | "
              f"move {state['mean_work_j']:.1f} J + hold {state['mean_hold_j']:.1f} J", flush=True)
    device.wait_idle()
