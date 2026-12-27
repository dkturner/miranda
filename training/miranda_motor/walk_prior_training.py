"""Fit and physically tune a marker-conditioned walking prior on the live rig."""
import copy

import numpy as np
import torch

from .course import LEVELS
from .gait import RAMP_SECONDS
from .tasks import WALK
from .walk_metrics import Pace, WalkingForm, qualified, effort_cost_rate
from .walk_settings import DEFAULT_WALK_ENERGY
from .walk_prior import WalkPrior
from .walk_memory import WalkMemory
from .walk_cycle import CyclicStepTeacher
from .walk_transfer import _support_state, transfer_segments


def demonstration_mask(history, heading, lateral, dt, *, pelvis_up, completed, recovery_lanes):
    """Select commands whose observed physical outcome remains upright and supported."""
    _, transfers, _ = transfer_segments(history, dt)
    # A reset following the first fall supplies no observations for this trial.
    live = history[:, :, 0].bool().cummin(0).values
    height, torso_up = history[:, :, 5:7].unbind(2)
    upright = live & (height >= .82) & (torso_up >= .82) & (pelvis_up >= .82)
    # Inputs precede each recorded outcome by one tick. Both sides of the
    # labelled action must be usable, including after a brief loss of posture.
    pre_upright = torch.cat((torch.ones_like(upright[:1]), upright[:-1]))
    loaded = history[:, :, 7:9].sum(2) >= .25
    straight = (heading.abs() <= np.deg2rad(35.)) & (lateral.abs() <= .20)
    nt = len(live)
    hold = max(1, round(.18 / dt))
    if nt <= hold:
        empty = torch.zeros_like(live)
        return empty, empty

    # Require an actual follow-through. At a completed clip endpoint the last
    # full observed window provides the evidence for the remaining few labels.
    ticks = torch.arange(nt, device=live.device)
    windows = (ticks + hold < nt)[:, None] | completed
    start = ticks.clamp_max(nt - 1 - hold)
    def window(field):
        return field.unfold(0, hold + 1, 1)[start]
    h = window(height)
    supported = (window(loaded).float().mean(-1) >= .5)
    settled = (window(upright).all(-1) & supported &
               (h.amin(-1) >= h[..., 0] - .06))
    # Independently verified transfers and the last second of complete
    # recovery trials may be off the intended line. They still need to
    # demonstrate a healthy physical outcome over the same window.
    late_recovery = (ticks[:, None] * dt >= 3.) & completed & recovery_lanes & loaded
    clean = pre_upright & upright & windows & settled
    keep = clean & (window(straight).all(-1) | transfers | late_recovery)
    return keep, keep & transfers


@torch.no_grad()
def cycle_examples(env, seed, stop):
    teacher = CyclicStepTeacher(env, profile="mixed")
    ids = np.arange(env.n)
    env.seed(seed)
    env.reset(ids, np.full(env.n, WALK), np.zeros(env.n))
    live = torch.ones_like(env.task.age, dtype=torch.bool)
    steps = torch.zeros_like(env.task.step_count)
    inputs, targets, history, heading, lateral, pelvis_up = [], [], [], [], [], []
    for tick in range(teacher.ticks):
        if stop():
            raise InterruptedError
        inputs.append(env.observe())
        command = teacher.action(tick)
        targets.append(command)
        _, failed, done, _ = env.step(command)
        live = live & ~failed
        steps = torch.where(live, env.task.step_count, steps)
        load, overhang = _support_state(env)
        history.append(torch.stack((live.float(), steps, env.task._history["last_support"],
                                    env.state["forward"], env.target_forward(),
                                    env.state["height"] / env.rig.height, env.state["up"],
                                    *load.unbind(1), *overhang.unbind(1)), 1))
        pelvis_up.append(env.state["pelvis_up"])
        heading.append(env.state["yaw"])
        lateral.append(env.state["lateral"])
        live = live & ~done
        if not live.any():
            break
        ended = ids[(failed | done).cpu().numpy()]
        if len(ended):
            env.reset(ended, np.full(len(ended), WALK), np.zeros(len(ended)))
    history = torch.stack(history)
    completed = history[-1, :, 0].bool() & (len(history) == teacher.ticks)
    keep, transfers = demonstration_mask(history, torch.stack(heading), torch.stack(lateral), env.dt,
                                        pelvis_up=torch.stack(pelvis_up), completed=completed,
                                        recovery_lanes=teacher.recovery_lanes)
    return torch.stack(inputs)[keep], torch.stack(targets)[keep], keep.nonzero()[:,0], int(transfers.sum())


@torch.no_grad()
def fit_teacher(actor, env, seed, stop):
    """Fit the prior from the repeated stepping teacher and verified right-foot launches."""
    from .walk_imitation import launch_examples
    x, y, ticks, transfer_frames = cycle_examples(env, seed, stop)
    cycle_frames = len(x)
    launch = launch_examples(actor, env, seed + 313, stop)
    launch_frames = 0
    if launch is not None:
        launch_x, launch_y = launch[:2]
        launch_frames = len(launch_x)
        x = torch.cat((x, launch_x))
        y = torch.cat((y, launch_y))
    if not len(x):
        raise RuntimeError("Walking prior received no physically admissible demonstrations")
    frames = env.lookahead_clips[WALK*len(LEVELS)]
    count = CyclicStepTeacher.ticks
    times = torch.arange(count, device=env.place)[:,None] + env.lookahead_ticks
    target = frames[times.clamp_max(count)]
    motion = (target[:,1:] - target[:,:1]).reshape(count, 6, 3)
    width = WalkPrior.readout_width(count, env.j)
    prior = WalkPrior.create(env, actor, motion, env.origin.new_zeros((width, env.actions)),
                             env.origin.new_zeros(16))
    prior.fit(x, y)
    if cycle_frames:
        prior.memory = WalkMemory.fit(x[:cycle_frames], y[:cycle_frames], ticks)
    return prior, dict(teacher_frames=len(x), cycle_frames=cycle_frames,
                       transfer_frames=transfer_frames, launch_frames=launch_frames)


@torch.no_grad()
def score_population(actor, env, proposals, seed, stop, energy=DEFAULT_WALK_ENERGY):
    """One from-rest Hotfish trial per set of feedback gains."""
    ids = np.arange(env.n)
    env.seed(seed)
    env.reset(ids, np.full(env.n, WALK), np.zeros(env.n))
    env.enable_walk_motion()
    parameters = env.origin.new_tensor(proposals)
    z = env.origin.new_zeros(env.n)
    live = torch.ones_like(z, dtype=torch.bool)
    seconds, steps, sustained, distance, target = (z.clone() for _ in range(5))
    joules, excess_distance, elapsed = (z.clone() for _ in range(3))
    second_lead = torch.full_like(z, -.10)
    pace = Pace(z, env.dt, RAMP_SECONDS)
    form = WalkingForm(z)
    for tick in range(1, int(env.task.horizon.max())+1):
        if stop():
            raise InterruptedError
        obs = env.observe()
        hidden = actor.features(obs)
        action = actor.feedback[-1](hidden) + actor.prior.correction(obs, hidden, parameters)
        _, fall, _, _ = env.step(action)
        # Include the last physical tick exactly once, as in evaluation.
        joules += torch.where(live, env.last_energy, 0.)
        excess_distance += torch.where(live, env.last_upper_body_excess * env.dt, 0.)
        elapsed += live * env.dt
        live &= ~fall
        seconds += live * env.dt
        second = live & (env.task.step_count == 2) & (steps < 2)
        support = env.task._history["last_support"]
        left, right = env.state["foot_forward"].unbind(1)
        second_lead = torch.where(second, support * (left - right), second_lead)
        steps = torch.where(live, env.task.step_count, steps)
        sustained += (live & (steps >= 3)) * env.dt
        distance = torch.where(live, env.state["forward"], distance)
        target = torch.where(live, env.target_forward(), target)
        pace.step(tick, distance, target, live)
        form.step(env.state, env.load.sum(2), live)
        form.landing(env.state, steps, env.task._history["last_support"], seconds, live)
        if not live.any():
            break
    speed, goal, rmse = pace.results()
    passed = qualified(live, steps, distance, target, speed, goal, rmse)
    motion = form.results(passed, (speed, goal, rmse))
    advances = motion["advancing_placements"]
    score = (seconds + .40*steps.clamp(max=5) + .40*sustained + .85*advances + live
             + motion["paced_two_advancing"] + motion["paced_three_advancing"] + 2*passed + 2*motion["straight_walk"] - .45*rmse - .48*(distance-target).abs()
             - (motion["heading_rms_deg"]/45.).clamp_max(3) - 1.8*motion["lateral_rms_m"].clamp_max(1.)
             - .35*motion["stance_slip_m_s"].clamp_max(2.))
    # Give the approaching foot a continuous placement signal before it
    # crosses the advancing-step threshold. Clamp excessive lunges.
    score += .48 * (second_lead/.10).clamp(-1, 1)
    duration = elapsed.clamp_min(env.dt)
    score -= effort_cost_rate(joules/duration, excess_distance/duration, energy)
    return torch.stack((score, steps, advances, passed), 1).nan_to_num(nan=-100).cpu().numpy()


def tune(actor, env, seed, generations, stop, energy=DEFAULT_WALK_ENERGY):
    if generations < 1 or env.n < 8:
        raise ValueError("Walking feedback search requires at least eight lanes and one generation")
    candidate = copy.deepcopy(actor)
    report = dict(teacher_frames=0)
    if candidate.prior is None:
        candidate.prior, report = fit_teacher(candidate, env, seed, stop)
    initial = candidate.prior.search_parameters().detach().cpu().numpy()
    rng = np.random.default_rng(seed)
    n = env.n
    keep = min(6, max(2, n//8))
    elites = np.tile(initial, (keep,1))
    gains = [.25,.20,.35,.35,.35,.45,.20,.20,1.10,.36,.63,1.,1.,.42,.43,.85]
    # Both legs, reference then differential channels, for each smooth window.
    local = [.18,.18,.16,.11,.10]*2 + [.28,.22,.24,.16,.15]*2
    effort_scales = [.045, .045, .012, .09, .06, .022]
    scales = np.r_[gains, np.tile(local, candidate.prior.phase_windows.shape[1]), effort_scales]
    selected = initial.copy()
    history = []
    for gen in range(generations):
        proposals = elites[rng.integers(keep, size=n)].copy()
        radius = rng.uniform(.17, 1.45, (n,1)) * (1. if gen < 6 else .65)
        perturbation = rng.normal(size=proposals.shape) * scales * radius * (rng.random(proposals.shape) < .56)
        region = rng.random(n)
        perturbation[region < .45,:16] = 0.  # Preserve launch feedback while exploring later moves.
        perturbation[(region > .65) & (region <= .82),16:] = 0.
        # Explore upper-body damping and release without perturbing foot placement.
        perturbation[region > .82,:-6] = 0.
        proposals += perturbation
        proposals[:keep] = elites
        proposals[keep] = selected
        if gen == 0:
            # Try modest relaxation alone and together with measured joint-rate damping.
            for row, offset in enumerate(((0,0,0,.15,0,.035), (.05,.05,.015,.15,0,.035)), keep+1):
                proposals[row] = initial
                proposals[row,-6:] += offset
        proposals[:,-6:] = np.clip(proposals[:,-6:], 0., [.5,.5,.5,1.,1.,1.])
        outcomes = score_population(candidate, env, proposals, seed+101+gen, stop, energy)
        ordered = list(np.argsort(-outcomes[:,0]))
        chosen = ordered[:max(1, keep-2)]
        # Preserve trial branches that advance through a third support exchange.
        for eligible in ((outcomes[:,1] >= 3) & (outcomes[:,2] >= 1), outcomes[:,1] >= 3):
            if len(chosen) >= keep:
                break
            available = [i for i in ordered if i not in chosen]
            chosen.append(next((i for i in available if eligible[i]), available[0]))
        elites = proposals[chosen]
        if gen % 2 == 1 or gen+1 == generations:
            options = np.vstack((selected, elites))
            indices = np.arange(n) % len(options)
            replay = score_population(candidate, env, options[indices], seed+71229, stop, energy)
            grade = np.array([replay[indices==i,0].mean() + .8*(replay[indices==i,1]>=3).mean()
                              for i in range(len(options))])
            selected = options[grade.argmax()].copy()
            elites[-1] = selected
        entry = dict(generation=gen+1, three_landings=int((outcomes[:,1]>=3).sum()),
                     two_advancing=int((outcomes[:,2]>=2).sum()), controlled_walks=int(outcomes[:,3].sum()))
        history.append(entry)
        print(f"Walking feedback search {gen+1}/{generations}: {entry['two_advancing']}/{n} with two "
              f"advancing placements, {entry['controlled_walks']}/{n} controlled walks.", flush=True)
    candidate.prior.set_search_parameters(selected)
    return candidate, dict(**report, seed=seed, search=history)
