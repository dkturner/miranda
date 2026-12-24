"""Imitate a short, physically simulated walking launch using marker observations."""
import copy

import numpy as np
import torch

from .clips import labels
from .course import NAMES
from .gait import nominal_speed, stride_hz
from .tasks import WALK


class _WalkingTeacher:
    """Training-only joint-space feedback fitted on level-zero physical trials."""
    def __init__(self, env):
        self.env = env
        _, command = labels(env.rig, WALK, 0.)
        self.command = command.to(env.origin)
        self.angles = self.command[:, :env.j] * env.pairs.span
        def joints(name):
            return [env.rig.index(name + side) for side in (".L", ".R")]
        self.ankle = joints("foot")
        self.roll = joints("ankle_roll")
        self.hip = joints("upperleg01")
        self.knee = joints("lowerleg01")
        self.abduct = joints("hip_abduction")
        self.side = env.origin.new_tensor([1., -1.])
        ticks = np.arange(len(self.command))
        hz = stride_hz(nominal_speed(0., False))
        self.scalar_sway = np.cos(2*np.pi*(ticks * env.dt * hz - .315))
        self.sway = env.origin.new_tensor(self.scalar_sway)[:, None]
        self.sway_offset = env.origin.new_tensor(.08078 * self.scalar_sway * np.minimum(ticks/25., 1.))[:, None]

    def __call__(self, tick):
        env = self.env
        angles = self.angles[tick].expand(env.n, -1).clone()
        angles[:, self.hip + self.knee + self.ankle] *= 1.5317
        _, statics, _ = self.command[tick].chunk(3, dim=-1)
        drive = 1.5538 * statics + 1.9165 * (angles - env.joint[:, :, 0])
        pelvis_error = env.poses[:, 0, :3] - env.targets(env.task.age + 1)[:, env.pelvis_site]
        if torch.is_tensor(tick):
            sway = self.sway[tick]
            lateral = pelvis_error[:, 0] - self.sway_offset[tick].squeeze(-1)
        else:
            sway = self.scalar_sway[tick]
            lateral = pelvis_error[:, 0] - .08078 * sway * min(tick / 25., 1.)
        drive[:, self.ankle] -= .9397 * (6.*(pelvis_error[:, 1] + .007) + 1.9*env.vel[:, 0, 1])[:, None]
        drive[:, self.roll] += .8709 * (7.*lateral + 2.6*env.vel[:, 0, 0])[:, None] * self.side
        drive[:, self.abduct] -= .387 * sway * self.side
        swing = (self.angles[tick][..., self.knee] - .1).clamp_min(0.)
        drive[:, self.hip] -= .6521 * swing
        drive[:, self.ankle] += .5511 * swing
        angles[:, self.abduct] *= 1.8917
        return torch.cat((angles / env.pairs.span, drive, torch.zeros_like(drive)), 1)


def _action_error(prediction, target):
    # Differential channels act through tanh in Pairs, including its saturation.
    reference, differential, common = prediction.chunk(3, -1)
    goal, drive, activation = target.chunk(3, -1)
    return ((reference - goal).square().mean() +
            2.*(differential.tanh() - drive.tanh()).square().mean() +
            (common - activation).square().mean())


def distill_launch(actor, env, seed=74201, *, updates_per_round=225, should_stop=None):
    """Return an independent candidate actor. All teacher actions are confined to these rollouts.

    Rehearse the existing nonwalking skills and standing commands observed in
    the same walking states. Only the ordinary marker observation enters the
    learner. The caller selects the resulting candidate with unassisted trials.
    """
    if should_stop is not None and should_stop():
        raise InterruptedError("Walking launch pretraining interrupted")
    precision = torch.get_float32_matmul_precision()
    try:
        if torch.device(env.place).type == "cuda":
            torch.set_float32_matmul_precision("high")
        return _fit(actor, env, seed, updates_per_round, should_stop)
    finally:
        torch.set_float32_matmul_precision(precision)


def _fit(actor, env, seed, updates_per_round, should_stop):
    if updates_per_round < 1:
        raise ValueError("Expected at least one supervision update per round")

    def check_stop():
        if should_stop is not None and should_stop():
            raise InterruptedError("Walking launch pretraining interrupted")

    check_stop()
    candidate = copy.deepcopy(actor)
    optimizer = torch.optim.AdamW(candidate.feedback.parameters(), lr=5e-5)
    rng = torch.Generator(device=env.place).manual_seed(seed)
    lanes = np.arange(env.n)
    teacher = _WalkingTeacher(env)
    rehearsal, demonstrations, standing_controls = [], [], []
    with torch.no_grad():
        env.seed(seed)
        for offset in range(0, len(NAMES), env.n):
            skills = (lanes + offset) % len(NAMES)
            env.reset(lanes, skills, np.zeros(env.n))
            for _ in range(110):
                check_stop()
                observation = env.observe()
                action = actor(observation)
                _, failed, done, _ = env.step(action)
                keep = (env.command_skill != WALK) & ~failed
                if keep.any():
                    rehearsal.append((observation[keep], action[keep]))
                reset = lanes[(failed | done).cpu().numpy()]
                env.reset(reset, skills[reset], np.zeros(len(reset)))
    if not rehearsal:
        raise RuntimeError("Walking launch rehearsal produced no surviving nonwalking states")

    for bout, teacher_share in enumerate((1., .85, .55, .25, .10)):
        with torch.no_grad():
            env.seed(seed + bout + 10)
            env.reset(lanes, np.full(env.n, WALK), np.zeros(env.n))
            live = torch.ones(env.n, dtype=torch.bool, device=env.place)
            for tick in range(round(1.9 / env.dt)):
                check_stop()
                observation = env.observe()
                expert = teacher(tick)
                mixed = teacher_share * expert + (1. - teacher_share) * candidate(observation)
                original = env.clip_ids.clone()
                try:
                    env.clip_ids.zero_()
                    stand = env.observe()
                finally:
                    env.clip_ids.copy_(original)
                _, failed, done, _ = env.step(mixed)
                keep = live & ~failed
                if keep.any():
                    demonstrations.append((observation[keep], expert[keep]))
                    standing_controls.append((stand[keep], actor(stand[keep])))
                live &= ~(failed | done)
                if not live.any():
                    break
                reset = lanes[(failed | done).cpu().numpy()]
                env.reset(reset, np.full(len(reset), WALK), np.zeros(len(reset)))
            if not demonstrations:
                raise RuntimeError("Walking teacher produced no surviving demonstration states")
            datasets = [tuple(map(torch.cat, zip(*group)))
                        for group in (demonstrations, standing_controls, rehearsal)]
        with torch.enable_grad():
            for _ in range(updates_per_round):
                check_stop()
                observations, actions = [], []
                for (inputs, targets), batch in zip(datasets, (192, 64, 64), strict=True):
                    rows = torch.randint(len(inputs), (batch,), device=env.place, generator=rng)
                    observations.append(inputs[rows])
                    actions.append(targets[rows])
                loss = _action_error(candidate(torch.cat(observations)), torch.cat(actions))
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(candidate.feedback.parameters(), 1.)
                optimizer.step()
    return candidate
