"""Teach the marker policy transitions into later steps on its own physical states."""
import copy

import numpy as np
import torch

from .course import NAMES
from .tasks import WALK
from .walk_cycle import CyclicStepTeacher
from .walk_metrics import preserves_form
from .walk_launch import _action_error
from .walk_transfer import _Transfer, _initial_parameters


def prepare_inputs(actor, inputs):
    """Condition the first layer for fitting while preserving the incumbent function."""
    offset = inputs.mean(0)
    scale = inputs.std(0, unbiased=False).clamp(.025, 3.)
    first = actor.feedback[0]
    with torch.no_grad():
        first.bias.add_(first.weight @ offset)
        first.weight.mul_(scale)
    return offset, scale


def portable_inputs(actor, offset, scale):
    """Fold the input scaling into a copy for ordinary evaluation and deployment."""
    result = copy.deepcopy(actor)
    first = result.feedback[0]
    with torch.no_grad():
        first.weight.div_(scale)
        first.bias.sub_(first.weight @ offset)
    return result


@torch.no_grad()
def rehearsal(actor, env, seed, stop):
    ids = np.arange(env.n)
    skills = np.resize([k for k in range(len(NAMES)) if k != WALK], env.n)
    env.seed(seed)
    env.reset(ids, skills, np.zeros(env.n))
    xs, ys = [], []
    for _ in range(round(1.5 / env.dt)):
        if stop():
            raise InterruptedError
        obs = env.observe()
        action = actor(obs)
        xs.append(obs)
        ys.append(action)
        _, failed, done, _ = env.step(action)
        ended = ids[(failed | done).cpu().numpy()]
        env.reset(ended, skills[ended], np.zeros(len(ended)))
    return torch.cat(xs), torch.cat(ys)


@torch.no_grad()
def collect(actor, incumbent, env, teacher, seed, share, stop):
    ids = np.arange(env.n)
    env.seed(seed)
    env.reset(ids, np.full(env.n, WALK), np.zeros(env.n))
    live = torch.ones_like(env.task.skill, dtype=torch.bool)
    observations, labels, standing, healthy, steps = [], [], [], [], []
    for tick in range(teacher.ticks):
        if stop():
            raise InterruptedError
        obs = env.observe()
        expert = teacher.action(tick)
        motor = expert if share == 1 else torch.lerp(actor(obs), expert, share)
        clips = env.clip_ids.clone()
        try:
            env.clip_ids.zero_()
            control = env.observe()
        finally:
            env.clip_ids.copy_(clips)
        _, failed, done, _ = env.step(motor)
        live = live & ~failed
        observations.append(obs)
        labels.append(expert)
        standing.append(control)
        # Save the actual count and posture for this step before any lane resets.
        healthy.append(live & (env.state["up"] > .82) & (env.state["height"] > .80 * env.rig.height)
                       & (env.state["yaw"].abs() < .59) & (env.state["lateral"].abs() < .20))
        steps.append(torch.where(live, env.task.step_count, -1))
        live = live & ~done
        if not live.any():
            break
        ended = ids[(failed | done).cpu().numpy()]
        env.reset(ended, np.full(len(ended), WALK), np.zeros(len(ended)))

    # An approach is labelled only when it leads to a real landing with a
    # short upright recovery. Do not imitate the collapse that follows it.
    # A third landing is a progression example even if the full trial fails.
    good = torch.stack(healthy)
    count = torch.stack(steps)
    hold = max(1, round(.18 / env.dt))
    if len(count) <= hold:
        return None
    supported = good.unfold(0, hold+1, 1).all(-1)
    reached = (count[:-hold] >= 2) & supported
    advanced = (count[:-hold] >= 3) & supported
    # Give the approaches that reach a third landing first choice on each
    # teacher batch. Student roll-ins can still need second-step corrections.
    successful = advanced if advanced.any() else reached
    terminal = torch.arange(len(successful), device=env.place)[:, None]
    last = torch.where(successful, terminal + hold, -1).amax(0)
    # Once a lane first loses healthy posture late in an episode, a subsequent
    # rebound does not furnish labels for that bad state.
    keep = good & (torch.arange(len(good), device=env.place)[:, None] <= last)
    if not keep.any():
        return None
    x = torch.stack(observations)[keep]
    y = torch.stack(labels)[keep]
    control = torch.stack(standing)[keep]
    # Pay particular attention to the decisions around the second load transfer.
    late = count[keep] >= 1
    return x, y, control, incumbent(control), late, int((last >= 0).sum()), int(advanced.any(0).sum())


@torch.no_grad()
def local_examples(actor, incumbent, env, teacher, plan, seed, share, stop):
    """Collect corrections that keep an initially sound physical stride on track."""
    ids = np.arange(env.n)
    env.seed(seed)
    rng = np.random.default_rng(seed)
    parts = []
    # Stagger the windows across the clip so the last swings also provide
    # training states, even when the unassisted actor falls during launch.
    width = round(.42 / env.dt)
    horizon = teacher.horizon
    edges = np.linspace(round(.55 / env.dt), horizon - width - 1, 4).astype(int)
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        start = int(rng.integers(lo, hi))
        env.reset(ids, np.full(env.n, WALK), np.zeros(env.n), stride_frames=np.full(env.n, start))
        xs, ys, controls, healthy = [], [], [], []
        live = torch.ones(env.n, device=env.place, dtype=torch.bool)
        for tick in range(start, start + width):
            if stop():
                raise InterruptedError
            x = env.observe()
            y = teacher.action(tick, plan)
            raw = y if share == 1. else torch.lerp(actor(x), y, share)
            clips = env.clip_ids.clone()
            try:
                env.clip_ids.zero_()
                control = env.observe()
            finally:
                env.clip_ids.copy_(clips)
            _, failed, done, _ = env.step(raw)
            live &= ~(failed | done)
            position = env.positions()
            target = env.targets(env.task.age)
            foot_error = (position[:,env.foot_sites] - target[:,env.foot_sites]).norm(dim=-1).mean(1)
            pelvis_error = (position[:,env.pelvis_site] - target[:,env.pelvis_site]).norm(dim=1)
            healthy.append(live & (env.state["yaw"].abs() < .32) & (pelvis_error < .09)
                           & (foot_error < .105) & (env.state["up"] > .93))
            xs.append(x)
            ys.append(y)
            controls.append(control)
            if not live.any():
                break
            ended = ids[(failed | done).cpu().numpy()]
            env.reset(ended, np.full(len(ended), WALK), np.zeros(len(ended)))
        # Verify each labelled command over the following .12 s. Hits near
        # the end of a window cannot receive credit for an unobserved future.
        hold = max(2, round(.12 / env.dt))
        if len(healthy) < hold:
            continue
        keep = torch.stack(healthy).unfold(0, hold, 1).all(-1)
        if keep.any():
            values = [torch.stack(items)[:len(keep)][keep] for items in (xs, ys, controls)]
            parts.append(values)
    if not parts:
        return None
    x, y, controls = (torch.cat(items) for items in zip(*parts, strict=True))
    return x, y, controls, incumbent(controls), torch.ones(len(x), device=env.place, dtype=torch.bool)


@torch.no_grad()
def launch_examples(incumbent, env, seed, stop):
    """Imitate the short right-foot launch only in lanes that actually pass the left."""
    from .walk_first_step import FirstStepTeacher
    ids = np.arange(env.n)
    env.seed(seed)
    env.reset(ids, np.full(env.n, WALK), np.zeros(env.n))
    teacher = FirstStepTeacher(env)
    live = torch.ones_like(env.task.age, dtype=torch.bool)
    passed = torch.zeros_like(live)
    xs, ys, controls = [], [], []
    for tick in range(teacher.ticks):
        if stop():
            raise InterruptedError
        xs.append(env.observe())
        cmd = teacher.action(tick)
        ys.append(cmd)
        clips = env.clip_ids.clone()
        try:
            env.clip_ids.zero_()
            controls.append(env.observe())
        finally:
            env.clip_ids.copy_(clips)
        previous = env.task.step_count.clone()
        _, failed, _, _ = env.step(cmd)
        live &= ~failed
        lead = env.state["foot_forward"][:,1] - env.state["foot_forward"][:,0]
        good = ((env.task.step_count > previous) & (env.task._history["last_support"] == -1)
                & (lead >= .045) & (env.state["yaw"].abs() < .60) & (env.state["lateral"].abs() < .20))
        passed |= good & live
    keep = live & passed & (env.state["up"] > .88)
    if not keep.any():
        return None
    x, y, controls = (torch.stack(items)[:,keep].flatten(0,1) for items in (xs, ys, controls))
    return x, y, controls, incumbent(controls), torch.zeros(len(x), device=env.place, dtype=torch.bool)


def refine(actor, env, plan, seed, *, rounds, fit_steps, screen, stop):
    """Visit the student's states, fit corrections, physically screen every round."""
    if rounds < 1 or fit_steps < 1:
        raise ValueError("Expected positive walking imitation budgets")
    teacher = _Transfer(env)
    cycle = CyclicStepTeacher(env)
    knots = _initial_parameters(teacher, plan)
    command = torch.as_tensor(knots, device=env.place, dtype=env.origin.dtype).expand(env.n, -1, -1)
    rehearsal_x, rehearsal_y = rehearsal(actor, env, seed, stop)
    learner = copy.deepcopy(actor)
    deployed = actor
    rng = torch.Generator(device=env.place).manual_seed(seed + 1)
    launch = launch_examples(actor, env, seed+2, stop)
    data = [] if launch is None else [launch]
    baseline = screen(actor)
    best_score = baseline["score"]
    best = None
    history = []
    for i in range(rounds):
        share = (1., .85, .55, .30, .10, 0.)[min(i, 5)]
        samples = collect(deployed, actor, env, cycle, seed+10+i, share, stop)
        if samples is not None:
            data.append(samples[:5])
        local = local_examples(deployed, actor, env, teacher, command, seed+611+i, share, stop)
        if local is not None:
            data.append(local)
        if not data:
            continue
        x, y, control, control_y, late = (torch.cat([batch[k] for batch in data]) for k in range(5))
        late_rows = late.nonzero().flatten()
        if not len(history):
            offset, scale = prepare_inputs(learner, torch.cat((x, control, rehearsal_x)))
            opt = torch.optim.AdamW(learner.feedback.parameters(), lr=8.e-5, weight_decay=0.)
        for _ in range(fit_steps):
            if stop():
                raise InterruptedError
            def draw(n, size):
                return torch.randint(n, (size,), generator=rng, device=env.place)
            rows = draw(len(x), 224)
            if len(late_rows):
                rows = torch.cat((rows, late_rows[draw(len(late_rows), 160)]))
            ref, other = draw(len(control), 96), draw(len(rehearsal_x), 128)
            batch_x = torch.cat((x[rows], control[ref], rehearsal_x[other]))
            conditioned = (batch_x-offset)/scale
            if learner.prior is None:
                pred = learner(conditioned)
            else:
                hidden = learner.features(conditioned)
                pred = learner.feedback[-1](hidden) + learner.prior.correction(batch_x, hidden)
            walk, stay, skills = pred.split((len(rows), len(ref), len(other)))
            loss = (_action_error(walk, y[rows]) + .30*_action_error(stay, control_y[ref])
                    + .45*_action_error(skills, rehearsal_y[other]))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(learner.feedback.parameters(), 1., error_if_nonfinite=True)
            opt.step()
        deployed = portable_inputs(learner, offset, scale)
        result = screen(deployed)
        row = dict(round=i+1, teacher_share=share, examples=0 if samples is None else len(samples[0]),
                   stable_stride_examples=0 if local is None else len(local[0]),
                   lanes=0 if samples is None else samples[-2], three_step_approaches=0 if samples is None else samples[-1],
                   loss=float(loss.detach()), validation=result)
        history.append(row)
        print(f"Walking imitation {i+1}/{rounds}: {row['examples']} new labels, "
              f"{result['walk']['three_touchdowns']:.0%} three landings, "
              f"{result['walk']['seconds']:.2f} s from rest", flush=True)
        if result["score"] > best_score and preserves_form(result["walk"], baseline["walk"]):
            best_score, best = result["score"], deployed
    return best, history
