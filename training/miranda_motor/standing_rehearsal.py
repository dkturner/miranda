"""Full-body imitation of successful standing trials in the shared policy."""
import numpy as np
import torch

from .tasks import STAND


class StandingReplay:
    # Keep complete trajectories, including the initial transition into the hold.
    # Separate banks prevent a harder level from displacing easier standing.
    capacity_per_level = 16

    def __init__(self, device, saved=None):
        self.levels = {level: tuple(t.to(device) for t in tensors)
                       for level, tensors in (saved or {}).items()}

    def __len__(self):
        return sum(obs.shape[0] * obs.shape[1] for _, obs, _ in self.levels.values())

    @torch.no_grad()
    def collect(self, actor, env, level, seed, stop):
        """Run on dedicated training lanes. Never train on validation starts."""
        env.seed(seed)
        ids = np.arange(env.n)
        env.reset(ids, [STAND] * env.n, [level] * env.n)
        live = torch.ones(env.n, dtype=torch.bool, device=env.place)
        observations, actions = [], []
        horizon = int(env.task.horizon[0])
        for tick in range(horizon):
            if stop():
                raise InterruptedError
            obs = env.observe()
            action = actor(obs)
            observations.append(obs)
            actions.append(action)
            _, failed, done, ok = env.step(action)
            live &= ~failed
            if tick + 1 == horizon:
                live &= done & ok
                break
            live &= ~done
            if not live.any():
                break
            # Reset fallen bodies for solver safety. They remain disqualified.
            reset = ids[(failed | done).cpu().numpy()]
            if len(reset):
                env.reset(reset, [STAND] * len(reset), [level] * len(reset))

        successes = int(live.sum())
        if successes:
            final = (env.positions() - env.targets(env.task.age)).norm(dim=-1).amax(1)
            # Rank passes by both measures used in the standing verdict.
            score = env.error_sum / horizon / .08 + final / .12
            fresh = (score[live], torch.stack(observations, 1)[live], torch.stack(actions, 1)[live])
            if level in self.levels:
                fresh = tuple(torch.cat((a, b)) for a, b in zip(self.levels[level], fresh, strict=True))
            keep = fresh[0].argsort()[:self.capacity_per_level]
            self.levels[level] = tuple(t[keep] for t in fresh)
        return dict(level=level, seed=seed, trials=env.n, successes=successes, frames=len(self))

    def loss(self, actor):
        # Sample each unlocked level equally, regardless of clip length.
        losses = []
        for _, obs, action in self.levels.values():
            x, y = obs.flatten(0, 1), action.flatten(0, 1)
            ids = torch.randint(len(x), (96 // len(self.levels),), device=x.device)
            error = actor(x[ids]) - y[ids]
            losses.append(error.square().sum(1).mean())
        return 5. * torch.stack(losses).mean()
