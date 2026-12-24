"""Paired fixed-horizon evaluation of the legacy teacher and standalone student."""

import math

import numpy as np
import torch


def validation_starts(n, seed):
    """Generate independent, reproducible pitch and lateral initial disturbances."""
    if n < 1:
        raise ValueError("validation requires at least one lane")
    return np.random.default_rng(seed).uniform(-0.035, 0.035, size=(n, 2))


@torch.no_grad()
def evaluate(env, model, tilts, ticks, noise, seed, pushes=False, *, cold_teacher=False, arm_posture=False):
    """Run one trial per lane at 60 Hz. Pass model=None only for the teacher.

    By default the teacher gets its original activation preload. Specify
    cold_teacher=True to match the autonomous student’s zero initial activation.
    Reuse identical starts and noise seeds to compare policies. No lanes reset
    after a fall, so the noise drawn for other lanes stays aligned. The caller
    owns the evaluation world. Its final state is left in place.

    Durations and rewards count successful ticks up to the first failure.
    Arm cost and COM error average over those ticks. Survivor energies are mean
    joules per completed trial, with zero as a finite sentinel for no survivors.
    Check survivors before comparing energy. The schedule switch requests pushes
    but does not by itself demonstrate an impulse or a successful recovery.
    """
    tilts = np.asarray(tilts, dtype=np.float64)
    n = env.batch
    if n < 1 or tilts.shape != (n, 2) or not np.isfinite(tilts).all():
        raise ValueError("expected one finite pair of initial disturbances per lane")
    if ticks < 1 or int(ticks) != ticks or not 0 <= noise <= 100:
        raise ValueError("expected a positive tick count and noise in [0, 100] percent")
    ticks = int(ticks)
    rng = torch.Generator(device=env.place).manual_seed(int(seed))
    names = [h.name for h in env.body.hinges]
    arms = torch.tensor(
        [
            names.index(f"{joint}.{side}")
            for side in ("L", "R")
            for joint in ("shoulder01", "upperarm01", "lowerarm01")
        ],
        device=env.place,
    )
    alive = torch.ones(n, device=env.place, dtype=torch.bool)
    invalid = torch.zeros_like(alive)
    credited = torch.zeros_like(alive, dtype=torch.long)
    totals = torch.zeros((5, n), device=env.place)
    if arm_posture:
        from .body import rotate
        upper = torch.tensor([env.body.names.index("upperarm01." + side) for side in ("L", "R")], device=env.place)
        arm_totals = torch.zeros(2, n, device=env.place)
    walking = getattr(env, "actions", None) == ["walking"]
    if walking:
        tracking_credit = torch.zeros(n, device=env.place)
    prior_pushes = env.stance.pushes.enabled
    prior_training = model.training if model is not None else False
    try:
        if model is not None:
            model.eval()
        env.stance.pushes.enabled = bool(pushes)
        if model is None and cold_teacher:
            env.reset(tilts.copy(), cold=True)
        else:
            env.reset(tilts.copy())
        for tick in range(1, ticks + 1):
            if model is None:
                reward, fall = env.teacher_act(noise, rng)
            else:
                mean, _value = model(env.observe())
                reward, fall = env.act(mean, noise, rng)
            arm_w = env.muscle_diagnostics[:, :, 5].index_select(1, arms).sum(1)
            metrics = torch.stack(
                (reward, env.stance.last_measures["error"], arm_w, env.hold_j, env.work_j)
            )
            valid = env.valid & metrics.isfinite().all(0)
            invalid |= alive & ~valid
            alive &= valid & ~fall
            credited += alive
            if walking:
                distance = -env.walk_velocity[1] * tick / 60
                fraction = (1. - env.stance.last_measures["error"] / distance).clamp(0., 1.)
                tracking_credit += torch.where(alive, fraction, 0.)
            totals += torch.where(alive, metrics, 0.0)
            if arm_posture:
                down = -rotate(env.poses[:, upper, 3:], env.z_axis)[:, :, 2]
                angle = down.clamp(-1., 1.).acos().rad2deg().mean(1)
                common = env.stance.c.index_select(1, arms).mean(1)
                arm_totals += torch.where(alive, torch.stack((angle, common)), 0.)
    finally:
        env.stance.pushes.enabled = prior_pushes
        if model is not None:
            model.train(prior_training)

    # Synchronise only after all physics ticks. Use double for final reductions.
    survivors, bad, frames = torch.stack((alive.sum(), invalid.sum(), credited.sum())).tolist()
    reward, error, arm_w = totals[:3].sum(1, dtype=torch.float64).tolist()
    hold, work = (
        torch.where(alive, totals[3:], 0.0).sum(1, dtype=torch.float64) / max(1, survivors)
    ).tolist()
    if not all(map(math.isfinite, (reward, error, arm_w, hold, work))):
        raise FloatingPointError("evaluation accumulator overflow")
    posture = {}
    if arm_posture:
        angle, drive = (arm_totals.sum(1, dtype=torch.float64) / max(1, frames)).tolist()
        posture = dict(upper_arm_degrees_from_vertical=angle, arm_common_drive=drive)
    tracking = {"com_error_m": error / max(1, frames)}
    if walking:
        # A finisher must stay upright and end within 20% of the commanded distance.
        distance = -env.walk_velocity[1] * ticks / 60
        final_error = env.stance.last_measures["error"]
        tracking = dict(pelvis_tracking_error_m=error / max(1, frames),
                        walk_tracking_fraction=float(tracking_credit.mean() / ticks),
                        walk_completions=int((alive & (final_error <= .2 * distance)).sum()))
    return {
        **posture, **tracking,
        "lanes": n,
        "ticks": ticks,
        "seed": int(seed),
        "pushes_requested": bool(pushes),
        "teacher_cold": bool(model is None and cold_teacher),
        "noise_percent": float(noise),
        "survivors": survivors,
        "invalid": bad,
        "survival_rate": survivors / n,
        "mean_seconds": frames / (60 * n),
        "mean_reward": reward / n,
        "arm_active_w": arm_w / max(1, frames),
        "survivor_hold_j": hold,
        "survivor_work_j": work,
        "survivor_energy_j": hold + work,
    }
