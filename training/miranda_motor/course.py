"""Mastery depends on fresh physics trials, with retention checks after promotion."""

import numpy as np

from .tasks import SKILLS

NAMES = (*SKILLS, "reach")
LEVELS = (0.0, 0.5, 1.0)


class Course:
    def __init__(self, mode="base"):
        if mode not in ("base", "adapter", "full"):
            raise ValueError(mode)
        self.mode = mode
        self.stage = 0
        self.streak = 0
        self.replay = 0.25
        self.best = -1.0e9

    @property
    def stages(self):
        return 15 if self.mode == "base" else 3

    @property
    def complete(self):
        return self.stage >= self.stages

    @property
    def current(self):
        i = min(self.stage, self.stages - 1)
        return (i // 3 if self.mode == "base" else 5, LEVELS[i % 3])

    def checks(self):
        skill, d = self.current
        if self.stage == self.stages - 1:
            # Final certification covers every command knot using ONE actor.
            return [(skill, d)] + [
                (i, l) for i in range(skill + 1) for l in LEVELS if (i, l) != (skill, d)
            ]
        return [(skill, d)] + [(i, 1.0) for i in range(skill)]

    def sample(self, n, rng, ids=None):
        # Reserve by lane, not by episode. A 20-tick fall and a 360-tick
        # standing trial must not change the number of new-task samples.
        ids = np.arange(n) if ids is None else np.asarray(ids)
        skill, d = self.current
        skills = np.full(len(ids), skill)
        levels = np.full(len(ids), d)
        if skill and self.mode != "adapter":
            old = ids < min(n - 1, max(1, round(n * self.replay)))
            skills[old] = rng.integers(0, skill, old.sum())
            levels[old] = 1.0
        if self.stage == self.stages - 1:
            # Allocate dedicated lanes to every type of earlier episode,
            # including the simple variants of the current task.
            old = ids < min(n - 1, round(n * 0.6))
            mix = self.checks()[1:]
            if self.mode == "adapter":
                mix = [(s, v) for s, v in mix if s == 5]
            prior = np.asarray(mix)[rng.integers(0, len(mix), old.sum())]
            skills[old], levels[old] = prior.T
        return skills, levels

    def record(self, results):
        """results ordered like checks(), one dict per task at the tested level."""
        if len(results) != len(self.checks()) or self.complete:
            raise ValueError("Wrong validation set")
        active = results[0]
        retained = min((r["success"] for r in results[1:]), default=1.0)
        if self.mode != "adapter":
            self.replay = 0.45 if retained < 0.625 else 0.25
        floor = 0.75 if self.stage == self.stages - 1 else 0.625
        passed = (
            active["success"] >= 0.75
            and retained >= floor
            and all(r.get("invalid", 0) == 0 for r in results)
        )
        self.streak = self.streak + 1 if passed else 0
        score = active["success"] + 0.4 * retained + 0.05 * active["reward_per_s"]
        improved = score > self.best
        self.best = max(self.best, score)
        advanced = self.streak >= 2
        if advanced:
            self.stage += 1
            self.streak = 0
            self.best = -1.0e9
        return improved, advanced
