"""Select marker controllers on matched, unassisted Hotfish trials."""
import numpy as np
import torch

from . import ppo
from .course import NAMES
from .marker_world import MarkerSimulator
from .tasks import WALK


def scale_commands(raw, gain):
    reference, differential, common = raw.chunk(3, dim=-1)
    return torch.cat((gain * reference, gain * differential, common), dim=-1)


@torch.no_grad()
def scale_head(actor, gain):
    head = actor.feedback[-1]
    joint_channels = 2 * (head.out_features // 3)
    head.weight[:joint_channels].mul_(gain)
    head.bias[:joint_channels].mul_(gain)


def target_score(forward, requested, scale, alive):
    """Survival-weighted forward displacement accuracy against the given command."""
    fit = (1 - (forward - requested).abs() / scale.clamp_min(.01)).clamp(0, 1)
    return torch.where(alive, fit, 0.)


def stepping_score(steps, forward, target, alive):
    """Two advancing landings and forward travel through the end of the screen."""
    fraction = (forward / target.clamp_min(.01)).clamp(0, 1)
    return torch.where(alive, (steps / 2).clamp(0, 1) * fraction, 0.)


class PhysicalValidation:
    """Test every family and compare walking vs standing commands on identical walking starts."""
    def __init__(self, device, args, seed):
        self.gains = (1., .4, .1, .025, .01)
        self.seed, self.energy = seed, args.energy
        self.families = np.arange(len(NAMES))
        self.walk = np.full(4, WALK)
        self.lanes = len(self.families) + 2 * len(self.walk)
        self.env = MarkerSimulator(device, self.lanes * len(self.gains), args.backend, seed, noise=0.)

    @torch.no_grad()
    def evaluate(self, actor):
        env = self.env
        control = []
        nfamily, nwalk = len(self.families), len(self.walk)
        for group in range(len(self.gains)):
            offset = group * self.lanes
            for skills, start, seed in ((self.families, 0, self.seed),
                                        (self.walk, nfamily, self.seed + 1),
                                        (self.walk, nfamily + nwalk, self.seed + 1)):
                ids = np.arange(len(skills)) + start + offset
                env.seed(seed)
                env.reset(ids, skills, np.zeros(len(skills)))
            control.extend(ids.tolist())
        control = torch.as_tensor(control, device=env.place)
        scale = env.origin.new_tensor(self.gains).repeat_interleave(self.lanes)[:, None]
        live = torch.ones(env.n, device=env.place, dtype=torch.bool)
        score = torch.zeros_like(scale[:, 0])
        strikes, progress, walk_fit, stand_fit, stepping = (torch.zeros_like(score) for _ in range(5))
        alive_at_one = torch.zeros_like(live)
        end_tick = round(2 / env.dt)
        for tick in range(1, end_tick + 1):
            original = env.clip_ids[control]
            env.clip_ids[control] = 0  # stand markers for the control actor only
            obs = env.observe()
            env.clip_ids[control] = original
            rate, failed, done, ok = env.step(scale_commands(actor(obs), scale))
            score += live * ppo.reward(env, rate, failed, ok, self.energy)
            survived = live & ~failed
            strikes = torch.where(survived, env.task.step_count, strikes)
            if tick == round(1 / env.dt):
                alive_at_one = survived
                target = env.target_forward()
                progress = torch.where(survived, env.state["forward"], 0.)
                walk_fit = target_score(progress, target, target, survived)
                stand_fit = target_score(progress, torch.zeros_like(target), target, survived)
            if tick == end_tick:
                stepping = stepping_score(strikes, env.state["forward"], env.target_forward(), survived)
            ended = failed | done
            live &= ~ended
            if not live.any():
                break
            reset = ended.nonzero().flatten().cpu().numpy()
            if len(reset):
                env.reset(reset, np.zeros(len(reset), int), np.zeros(len(reset)))
        rows = []
        for i, gain in enumerate(self.gains):
            start = i * self.lanes
            family = slice(start, start + nfamily)
            walk = slice(family.stop, family.stop + nwalk)
            stand = slice(walk.stop, walk.stop + nwalk)
            # Rank matched actors on all motions, physical progress, command
            # sensitivity and supported stepping. A forward fall earns no step.
            all_return = float(score[family].mean())
            tracking = float(walk_fit[walk].mean())
            # A matched pair earns this term only if its walk trial advances as
            # requested and its stand trial stays alive near its starting position.
            command_pair = float((walk_fit[walk] * stand_fit[stand]).mean())
            step_score = float(stepping[walk].mean())
            rank = all_return + .5 * tracking + .5 * command_pair + .30 * step_score
            rows.append(dict(gain=gain, score=rank, mean_return=all_return,
                             walk_m_1s=float(progress[walk].mean()),
                             stand_command_m_1s=float(progress[stand].mean()), steps=float(strikes[walk].mean()),
                             walk_survival_1s=float(alive_at_one[walk].float().mean()),
                             stand_survival_1s=float(alive_at_one[stand].float().mean()),
                             walk_fit=tracking, stand_fit=float(stand_fit[stand].mean()),
                             paired_command_score=command_pair, sustained_steps=step_score))
        best = max(rows, key=lambda row: row["score"])
        return dict(gain=best["gain"], score=best["score"], trials_per_gain=self.lanes, candidates=rows)
