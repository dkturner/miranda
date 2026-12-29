"""Find examples of advancing swings from the current actor in batched AVBD."""
import numpy as np
import torch

from .marker_world import MarkerSimulator
from .tasks import WALK


class WalkExamples:
    def __init__(self, walk):
        self.seed = walk.seed
        env = walk.env
        self.env = MarkerSimulator(env.device, 256, env.place.type, self.seed, noise=0.)
        self.legs = [env.rig.index(name + side) for side in (".L", ".R")
                     for name in ("hip_abduction", "upperleg01", "lowerleg01", "foot", "ankle_roll")]
        self.joints = [env.rig.index(name) for name in ("spine05", "spine_roll", "spine_twist")] + self.legs

    def changes(self, offsets, begin, rng):
        # Correlate adjacent references over the muscle response time.
        # Each group tries four scales, from fine adjustments to a new swing.
        n = self.env.n
        scale = .025 * 2 ** (torch.arange(n, device=offsets.device) % 4)
        amplitudes = torch.randn(n, 9, len(self.joints), generator=rng).to(offsets)
        centers = begin + 5 + 10 * torch.arange(9, device=offsets.device)
        ticks = torch.arange(len(offsets), device=offsets.device)
        kernel = torch.exp(-.5 * ((ticks[:, None] - centers) / 4).square())
        kernel[:begin] = 0.
        delta = offsets.new_zeros(n, *offsets.shape)
        delta[:, :, self.joints] = kernel @ (amplitudes * scale[:, None, None])
        delta[0] = 0.
        return delta

    @torch.no_grad()
    def propose(self, actor, begin, iteration, stop):
        # Refine the best support adjustment with a second sweep later in
        # the step. The control lane keeps the first sweep's solution.
        rng = torch.Generator().manual_seed(self.seed + iteration)
        change = torch.zeros_like(actor.swing_offsets)
        for start in (begin, begin + 10):
            delta = self.changes(actor.swing_offsets, start, rng) + change
            order = self.screen(actor, delta, stop)
            if order is None:
                return None
            change = delta[order[0]].clone()
        # The best batched action can miss contact when fitted to the
        # bounded policy. Keep a shortlist for genuine single-lane replay.
        return delta[order[:4]]

    def screen(self, actor, delta, stop):
        env = self.env
        env.seed(self.seed)
        env.reset(np.arange(env.n), [WALK]*env.n, [0.]*env.n, same_start=True)
        live = torch.ones(env.n, device=env.place, dtype=torch.bool)
        steps = torch.zeros_like(env.task.step_count)
        score = env.origin.new_zeros(env.n)
        for tick in range(len(actor.swing_offsets)):
            if stop():
                return None
            action = actor(env.observe()) + delta[:, tick]
            _, failed, _, _ = env.step(action)
            error = (env.positions() - env.clips[env.clip_ids, tick + 1]).norm(dim=-1).mean(1)
            steps = torch.where(live, env.task.step_count, steps)
            score += (.6 - error) * live
            live &= ~failed
            if not live.any():
                break
        # A batch winner is only a proposal. A fresh single-lane rollout of
        # the trained actor decides whether to retain the change.
        return (score + 15 * steps).argsort(descending=True)
