"""Search physical muscle trajectories that sustain the easy walking clip."""
import copy
import numpy as np
import torch

from .course import LEVELS, NAMES
from .tasks import WALK
from .gait import RAMP_SECONDS
from .walk_metrics import Pace, effort_cost_rate, qualified
from .walk_settings import DEFAULT_WALK_ENERGY
from .walk_launch import _WalkingTeacher, _action_error


class _Transfer:
    """Smooth left/right corrections to the nominal teacher's muscle differential."""
    interval = 24
    def __init__(self, env):
        self.env = env
        self.teacher = _WalkingTeacher(env)
        self.joints = [env.rig.index(name + side) for side in (".L", ".R")
                       for name in ("upperleg01", "lowerleg01", "foot", "hip_abduction", "ankle_roll")]
        self.drive_indices = [self.env.j + j for j in self.joints]
        self.scale = np.r_[np.tile([.27, .25, .30, .20, .22], 2), [.28, .32, .24, .22]]
        self.spine = env.rig.index("spine05")
        clip = WALK * len(LEVELS)
        self.ref_speed = torch.diff(env.clips[clip, :, env.pelvis_site, 1]) * (-1 / env.dt)
        self.side = env.origin.new_tensor([1., -1.])
        self.horizon = int(env.lengths[clip])
        self.knots = int(np.ceil(self.horizon / self.interval)) + 1

    def action(self, tick, plan):
        knot, remainder = divmod(tick, self.interval)
        u = remainder / self.interval
        correction = torch.lerp(plan[:, knot], plan[:, knot + 1], u*u*(3-2*u))
        raw = self.teacher(tick)
        raw[:, self.drive_indices] += correction[:, :len(self.joints)]
        # Reactive corrections use the measured load-bearing foot. Search can
        # advance the swing thigh while the other ankle and trunk brake the pelvis.
        env = self.env
        load = env.load.sum(2)
        support = load / load.sum(1, keepdim=True).clamp_min(1.)
        slip = (env.state["speed"] - self.ref_speed[tick] +
                2. * (env.state["forward"] - env.target_forward())).clamp(-1.5, 1.5)
        lateral = (env.vel[:,0,0] + 2. * env.state["lateral"]).clamp(-1.5, 1.5)
        hip_angle, ankle_drive, trunk_drive, lateral_drive = correction[:, len(self.joints):].unbind(1)
        raw[:, self.teacher.hip] += (hip_angle * slip)[:,None] * (1 - support)
        raw[:, [env.j + j for j in self.teacher.ankle]] += (ankle_drive * slip)[:,None] * support
        raw[:, env.j + self.spine] += trunk_drive * slip
        raw[:, [env.j + j for j in self.teacher.abduct]] += (lateral_drive * lateral)[:,None] * self.side
        return raw


def _support_state(env):
    # Front extent of each rotated sole slab projected onto the forward axis.
    soles = env.poses[:,env.feet]
    x, y, z, w = soles[...,3:].unbind(-1)
    row = torch.stack((2*(x*y + w*z), 1-2*(x*x + z*z), 2*(y*z - w*x)), -1)
    extent = (row.abs() * env.half[env.feet]).sum(-1)
    edge = -soles[...,1] + extent
    front = torch.where(env.load > 3., edge, -torch.inf).amax(2)
    # When the landing foot momentarily unloads, measure overhang against
    # the remaining support. A hovering toe cannot extend the support base.
    front = torch.where(front.isfinite(), front, front.amax(1, keepdim=True))
    centre = -(env.poses[:,0,1] + env.com_relative[:,1])
    overhang = centre[:,None] - front
    load = env.load.sum(2) / (9.81 * env.mass.sum())
    return load, overhang


def transfer_segments(history, dt):
    """Verify short support transfers independently of the four-second verdict.

    Rows contain live, surviving steps, last strike side, forward and target,
    normalised height, torso up, left/right loading and fore-aft overhang.
    """
    nt, n, _ = history.shape
    after, before = max(1, round(.40 / dt)), round(.30 / dt)
    mask = torch.zeros_like(history[:,:,0], dtype=torch.bool)
    counts = torch.zeros_like(history[0,:,0])
    proximity = torch.zeros_like(counts)
    times = torch.arange(nt, device=history.device)[:,None]
    lane = torch.arange(n, device=history.device)
    for step in (3,4):
        reached = history[:,:,1] >= step
        first = reached.int().argmax(0)
        end = first + after
        held_index = (first[None] + torch.arange(after+1, device=history.device)[:,None]).clamp_max(nt-1)
        window = history[held_index,lane]
        side = (window[0,:,2] < 0).long()
        load = window[:,:,7:9][:,lane,side]
        overhang = window[:,:,9:11][:,lane,side]
        speed_error = ((window[-1,:,3] - window[0,:,3]) -
                       (window[-1,:,4] - window[0,:,4])) / (dt * after)
        # The newly landed leg carries substantial body weight for most of the
        # hold and at its end. Exclude low, pitched or runaway catches.
        accepted = (reached.any(0) & (first >= before) & (end < nt) & window[-1,:,0].bool() &
                    (window[:,:,5].amin(0) >= .80) & (window[:,:,6].amin(0) >= .80) &
                    (window[-1,:,5] >= window[0,:,5] - .07) &
                    ((load >= .35).float().mean(0) >= .60) &
                    (load[-max(1,after//5):].mean(0) >= .25) &
                    (overhang.amax(0) <= .18) & (overhang[-1] <= .12) &
                    (speed_error.abs() <= .15))
        # Grade near misses continuously for search; this never admits a
        # sample. Only a completed, still-live hold can earn this shaping term.
        held = reached.any(0) & (first >= before) & (end < nt) & window[-1,:,0].bool()
        deficit = ((.80-window[:,:,5].amin(0)).clamp_min(0) * 6 +
                   (.80-window[:,:,6].amin(0)).clamp_min(0) * 4 +
                   (.60-(load>=.35).float().mean(0)).clamp_min(0) * 3 +
                   (overhang.amax(0)-.18).clamp_min(0) * 6 +
                   (speed_error.abs()-.15).clamp_min(0) * 3)
        proximity += torch.where(held, 1 / (1 + deficit), 0.)
        counts += accepted
        mask |= accepted & (times >= first-before) & (times <= end)
    return counts, mask, proximity


@torch.no_grad()
def _trial(env, controller, plans, horizon, seed, stop, record=False, *, energy=DEFAULT_WALK_ENERGY):
    n = env.n
    env.seed(seed)
    env.reset(np.arange(n), np.full(n, WALK), np.zeros(n))
    env.enable_walk_motion()
    plans = torch.as_tensor(plans, device=env.place, dtype=env.origin.dtype)
    live = torch.ones(n, dtype=torch.bool, device=env.place)
    survive = env.origin.new_zeros(n)
    steps, distance, tracking, upright = (torch.zeros_like(survive) for _ in range(4))
    joules, excess_distance, measured_seconds = (torch.zeros_like(survive) for _ in range(3))
    pace = Pace(survive, env.dt, RAMP_SECONDS)
    target = env.target_forward()
    xs, ys, standing, transfers = [], [], [], []
    for tick in range(horizon):
        if stop is not None and stop():
            raise InterruptedError("Walking demonstration search interrupted")
        raw = controller.action(tick, plans)
        if record:
            xs.append(env.observe())
            ys.append(raw)
            original = env.clip_ids.clone()
            try:
                env.clip_ids.zero_()
                standing.append(env.observe())
            finally:
                env.clip_ids.copy_(original)
        _, failed, done, _ = env.step(raw)
        # A valid first fall tick costs effort too. Exclude that lane's later
        # ticks and discard invalid solver readings from the rate calculation.
        measured = live & ~env.bad
        joules += torch.where(measured, env.last_energy, 0.)
        excess_distance += torch.where(measured, env.last_upper_body_excess * env.dt, 0.)
        measured_seconds += measured * env.dt
        alive = live & ~failed
        requested = env.target_forward()
        target = torch.where(alive, requested, target)
        pace.step(tick+1, env.state["forward"], requested, alive)
        # All terms use achieved state from unassisted physics.
        tracking += torch.where(alive, (env.state["forward"] - target).abs(), 0.)
        posture = (env.state["height"] / env.rig.height).clamp_max(1.) + env.state["up"].clamp(0, 1)
        upright += torch.where(alive, posture, 0.)
        distance = torch.where(alive, env.state["forward"], distance)
        steps = torch.where(alive, env.task.step_count, steps)
        load, overhang = _support_state(env)
        transfers.append(torch.stack((alive.float(), steps, env.task._history["last_support"].clone(),
                                      env.state["forward"], requested, env.state["height"]/env.rig.height,
                                      env.state["up"], *load.unbind(1), *overhang.unbind(1)), 1))
        survive += alive.float()
        live = alive
        if not live.any():
            break
    divisor = survive.clamp_min(1)
    elapsed = survive * env.dt
    speed, requested_speed, speed_err = pace.results()
    finished = live & (survive == controller.horizon)
    ok = qualified(finished, steps, distance, target, speed, requested_speed, speed_err)
    local_counts, local_mask, proximity = transfer_segments(torch.stack(transfers), env.dt)
    # Preserve command tracking while extending how far through the clip a plan
    # survives. Penalise leaning/falling forward to collect a distance bonus.
    step_credit = steps.clamp_max(4)
    rank = (elapsed + .40 * step_credit + .15 * finished * step_credit + .55 * local_counts + .45 * proximity + .24 * upright / divisor - .55 * speed_err -
            .50 * tracking / divisor - .60 * (distance-target).abs() + 2. * ok)
    duration = measured_seconds.clamp_min(env.dt)
    power = joules / duration
    excess_speed = excess_distance / duration
    effort = effort_cost_rate(power, excess_speed, energy)
    rank -= effort
    rank = torch.nan_to_num(rank, nan=-1.e6, posinf=-1.e6, neginf=-1.e6)
    metrics = torch.stack((rank, elapsed, steps, distance, speed_err, ok.float(), speed, requested_speed, local_counts,
                           power, excess_speed, effort),
                          -1).cpu().numpy()
    # Only complete successes or explicitly qualified local intervals can
    # label the student. Prefer complete demonstrations when available.
    samples = None
    if record:
        keep = ok.expand_as(local_mask) if ok.any() else local_mask
        if keep.any():
            samples = tuple(torch.stack(rows)[keep] for rows in (xs, ys, standing))
    return metrics, samples


def _initial_parameters(controller, initial_plan):
    shape = (controller.knots, len(controller.scale))
    initial = np.zeros(shape) if initial_plan is None else np.asarray(initial_plan, dtype=float)
    if initial.shape == (controller.knots, len(controller.joints)):
        initial = np.pad(initial, ((0,0), (0, len(controller.scale) - len(controller.joints))))
    if initial.shape != shape or not np.isfinite(initial).all():
        raise ValueError("Incompatible walking demonstration plan")
    return initial


def _search(env, controller, seed, generations, should_stop, initial_plan=None, *, energy):
    rng = np.random.default_rng(seed)
    n = env.n
    initial = _initial_parameters(controller, initial_plan)
    elite_count = max(2, n // 8)
    elites = np.repeat(initial[None], elite_count, axis=0)
    history = []
    start_seconds = 1.3
    achieved_ticks = 0
    if initial_plan is not None:
        # Spend resumed search near the outstanding transfer. A better launch
        # must still reproduce all downstream footfalls from rest.
        initial_trials = np.repeat(initial[None], n, axis=0)
        previous, _ = _trial(env, controller, initial_trials, controller.horizon, seed+571, should_stop, energy=energy)
        start_seconds = max(start_seconds, float(np.median(previous[:,1])) + .20)
        achieved_ticks = int(np.median(previous[:,1]) / env.dt)
    for generation in range(generations):
        # Optimise overlapping intervals, keeping several routes into the next
        # stance. Re-evaluate all candidates from an actual reset each time.
        phase = generation / max(generations-1, 1)
        horizon = min(controller.horizon, round((start_seconds + (4.8 - start_seconds) * phase) / env.dt))
        plans = elites[rng.integers(elite_count, size=n)].copy()
        end = min(controller.knots, 2 + horizon // controller.interval)
        previous = max(1, achieved_ticks // controller.interval)
        first = max(0, min(end-5, previous-2))
        # Keep small corrections near an already viable contact alongside broad
        # changes. Perturbing every joint maximally can erase the entire launch.
        amplitude = rng.uniform(.12, 1.25, (n,1,1))
        active = rng.uniform(size=(n,1,len(controller.scale))) < .72
        change = rng.normal(size=plans[:,first:end].shape) * controller.scale
        plans[:,first:end] += amplitude * active * change
        plans = plans.clip(-1.5, 1.5)
        plans[:elite_count] = elites
        if initial_plan is not None:
            plans[elite_count] = initial
        stats, _ = _trial(env, controller, plans, horizon, seed+100+generation, should_stop, energy=energy)
        top = np.argsort(stats[:,0])[::-1][:elite_count]
        if horizon == controller.horizon and elite_count >= 3:
            # Retain at least one alternative with genuine sustained stepping
            # even when a faster fall has a better intermediate score.
            complete = stats[:,1] >= horizon * env.dt - .5 * env.dt
            four = stats[:,2] >= 4
            if (complete & four).any():
                ids = np.flatnonzero(complete & four)
                alternative = ids[np.argmin(stats[ids,4] + abs(stats[ids,6] - stats[ids,7]) + stats[ids,11])]
            elif four.any():
                ids = np.flatnonzero(four)
                alternative = ids[np.argmax(stats[ids,1] - .25 * stats[ids,4] - stats[ids,11])]
            else:
                alternative = int(np.lexsort((stats[:,11], -stats[:,1]))[0])
            if alternative not in top:
                top[-1] = alternative
        elites = plans[top]
        history.append(stats[top[0]].tolist())
        achieved_ticks = round(stats[top[0],1] / env.dt)
        print(f"Walking search {generation+1}/{generations}: {stats[top[0],1]:.2f}s, "
              f"{stats[top[0],2]:.0f} landings, speed RMSE {stats[top[0],4]:.2f} m/s", flush=True)
    if initial_plan is not None:
        elites[-1] = initial
    return elites, history


@torch.no_grad()
def _rehearse(actor, env, seed, should_stop):
    """Keep the incumbent's launch and other skills as separate self-labels."""
    lanes = np.arange(env.n)
    env.seed(seed)
    env.reset(lanes, lanes % len(NAMES), np.zeros(env.n))
    live = torch.ones(env.n, device=env.place, dtype=torch.bool)
    inputs, targets = [], []
    for _ in range(max(1, round(.75 / env.dt))):
        if should_stop is not None and should_stop():
            raise InterruptedError("Walking demonstration fitting interrupted")
        observed = env.observe()
        actions = actor(observed)
        _, failed, done, _ = env.step(actions)
        live &= ~failed
        if not live.any():
            break
        inputs.append(observed[live])
        targets.append(actions[live])
        if done is not None:
            live &= ~done
    if not inputs:
        raise RuntimeError("Incumbent produced no healthy rehearsal states")
    return torch.cat(inputs), torch.cat(targets)


def distill_walk_transfer(actor, env, seed=74201, *, generations=8, updates=200,
                          should_stop=None, initial_plan=None, energy=DEFAULT_WALK_ENERGY):
    """Return a separate candidate or None, and the best physically replayed plan.

    Validation uses fresh resets and repeats each candidate on multiple lanes.
    Full walks and supported local transfers have independent acceptance tests.
    """
    if env.n < 8 or generations < 1 or updates < 1:
        raise ValueError("Expected at least eight search lanes and positive search and fitting budgets")
    if should_stop is not None and should_stop():
        raise InterruptedError("Walking demonstration search interrupted")
    controller = _Transfer(env)
    plans, history = _search(env, controller, seed, generations, should_stop, initial_plan, energy=energy)
    indices = np.arange(env.n) % len(plans)
    stats, _ = _trial(env, controller, plans[indices], controller.horizon, seed+8151, should_stop, energy=energy)
    ranks = [(stats[indices == k, 5].mean(), stats[indices == k, 8].mean(), stats[indices == k, 0].mean()) for k in range(len(plans))]
    best = max(range(len(plans)), key=ranks.__getitem__)
    chosen = plans[best]

    def validate_plan(plan):
        replay = np.repeat(plan[None], env.n, axis=0)
        return _trial(env, controller, replay, controller.horizon, seed+19031, should_stop, record=True, energy=energy)

    def utility(outcomes):
        return (outcomes[:,5].mean(), (outcomes[:,8] > 0).mean(),
                outcomes[:,8].mean(), outcomes[:,0].mean())

    outcomes, samples = validate_plan(chosen)
    prior = _initial_parameters(controller, initial_plan) if initial_plan is not None else None
    if prior is not None and not np.array_equal(prior, chosen):
        original, original_samples = validate_plan(prior)
        if utility(original) >= utility(outcomes):
            chosen, outcomes, samples = prior, original, original_samples
    report = dict(search_history=history,
                  kept_prior_plan=prior is not None and np.array_equal(chosen, prior))
    return _fit_replays(actor, env, controller, chosen, seed+19031, outcomes, samples, report,
                        updates, should_stop, energy)


def replay_walk_demonstration(actor, env, plan, seed, *, updates=200, should_stop=None, energy=DEFAULT_WALK_ENERGY):
    """Recreate a saved plan on an explicit disturbance batch, then fit its qualified examples."""
    controller = _Transfer(env)
    plan = _initial_parameters(controller, plan)
    runs = np.repeat(plan[None], env.n, axis=0)
    outcomes, samples = _trial(env, controller, runs, controller.horizon, seed, should_stop, record=True, energy=energy)
    return _fit_replays(actor, env, controller, plan, seed, outcomes, samples, {}, updates, should_stop, energy)


def _fit_replays(actor, env, controller, plan, seed, outcomes, samples, report, updates, should_stop, energy):
    count = int(outcomes[:,5].sum())
    report.update(teacher_plan=plan.tolist(), validation_lanes=env.n, validation_seed=seed,
                  actuation_noise=float(env.noise), walk_energy=energy,
                  power_proxy=float(outcomes[:,9].mean()), upper_body_excess_m_s=float(outcomes[:,10].mean()),
                  effort_cost_per_s=float(outcomes[:,11].mean()),
                  full_trials=int((outcomes[:,1] >= controller.horizon * env.dt - .5 * env.dt).sum()),
                  three_landings=int((outcomes[:,2] >= 3).sum()), four_landings=int((outcomes[:,2] >= 4).sum()),
                  qualified_transfers=int(outcomes[:,8].sum()),
                  local_validation_lanes=int((outcomes[:,8] > 0).sum()),
                  successes=count, mean_seconds=float(outcomes[:,1].mean()),
                  mean_steps=float(outcomes[:,2].mean()), mean_distance_m=float(outcomes[:,3].mean()),
                  mean_speed_rmse_m_s=float(outcomes[:,4].mean()), post_ramp_speed_m_s=float(outcomes[:,6].mean()),
                  requested_speed_m_s=float(outcomes[:,7].mean()))
    trajectories = []
    source = "none"
    total = 0
    batches = []
    runs = np.repeat(plan[None], env.n, axis=0)
    # Sparse samples justify up to three extra pre-specified disturbance draws.
    # These are training replays only; the primary validation above stays fixed.
    for i in range(4):
        draw = seed + i * 3017
        if i:
            outcomes, samples = _trial(env, controller, runs, controller.horizon, draw, should_stop, record=True, energy=energy)
        full = int(outcomes[:,5].sum())
        local = int(outcomes[:,8].sum())
        frames = len(samples[0]) if samples is not None else 0
        batches.append(dict(seed=draw, full=full, transfers=local, frames=frames))
        if samples is not None:
            if full and source != "full":
                trajectories.clear()
                total = 0
                source = "full"
            elif source == "none":
                source = "transfer"
            if full or source == "transfer":
                trajectories.append(samples)
                total += frames
            if total >= 256:
                break
    report.update(demonstration_source=source, demonstration_frames=total, training_replays=batches)
    if not trajectories:
        return None, report
    samples = tuple(torch.cat(items) for items in zip(*trajectories, strict=True))
    x, y, standing = samples
    retain_x, retain_y = _rehearse(actor, env, seed+21001, should_stop)
    report["incumbent_rehearsal_frames"] = len(retain_x)
    candidate = copy.deepcopy(actor)
    opt = torch.optim.AdamW(candidate.feedback.parameters(), lr=3e-5)
    rng = torch.Generator(device=env.place).manual_seed(seed)
    for _ in range(updates):
        if should_stop is not None and should_stop():
            raise InterruptedError("Walking demonstration fitting interrupted")
        rows = torch.randint(len(x), (256,), device=env.place, generator=rng)
        keep = torch.randint(len(retain_x), (128,), device=env.place, generator=rng)
        opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            original = actor(standing[rows])
        loss = (_action_error(candidate(x[rows]), y[rows]) +
                .25 * _action_error(candidate(standing[rows]), original) +
                .50 * _action_error(candidate(retain_x[keep]), retain_y[keep]))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(candidate.feedback.parameters(), 1., error_if_nonfinite=True)
        opt.step()
    return candidate, report
