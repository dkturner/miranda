"""Mastery depends on fresh physics trials, with retention checks after promotion."""

import numpy as np

from .tasks import SKILLS

NAMES = (*SKILLS, "reach", "stairs", "look")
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
        self.weak_commands = []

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

    def restore(self, state):
        self.__dict__.update(state)
        if "weak_commands" not in state:
            # Earlier intermediate sweeps omitted levels. Require two fresh
            # comparable sweeps while keeping the stage and all learned weights.
            self.streak = 0
            self.best = -1.0e9

    def checks(self):
        skill, level = self.current
        prior = [(s, d) for s in range(skill + 1) for d in LEVELS
                 if (s, d) < (skill, level)]
        return [(skill, level), *prior]

    def sample(self, n, rng, ids=None):
        ids = np.arange(n) if ids is None else np.asarray(ids, dtype=int)
        skill, level = self.current
        skills = np.full(len(ids), skill)
        levels = np.full(len(ids), level)
        prior = self.checks()[1:]
        if self.mode == "adapter":
            # The base actor is frozen in adapter-only training.
            prior = [cmd for cmd in prior if cmd[0] == skill]
        if not prior:
            return skills, levels

        fraction = 0.60 if self.stage == self.stages - 1 else self.replay
        slots = min(n - 1, max(1, round(n * fraction)))
        replay = ids < slots if n > 1 else rng.random(len(ids)) < fraction
        lanes = ids[replay]
        if not len(lanes):
            return skills, levels

        weak = [cmd for cmd in prior if cmd in self.weak_commands]
        # Keep a balanced set of dedicated lanes for all passed levels. Use the
        # remaining lanes to give unsuccessful commands more practice.
        coverage = slots if not weak else max(len(prior), (slots + 1) // 2)
        if slots >= len(prior):
            choices = np.array(prior)[lanes % len(prior)]
            focus = lanes >= coverage
        else:
            # Too few lanes for fixed assignments: resample at episode reset.
            choices = np.array(prior)[rng.integers(len(prior), size=len(lanes))]
            focus = rng.random(len(lanes)) < 0.5
        if weak and focus.any():
            choices[focus] = np.array(weak)[rng.integers(len(weak), size=focus.sum())]
        skills[replay], levels[replay] = choices.T
        return skills, levels

    def record(self, results):
        """results ordered like checks(), one dict per task at the tested level."""
        if len(results) != len(self.checks()) or self.complete:
            raise ValueError("Wrong validation set")
        active = results[0]
        retained = min((r["success"] for r in results[1:]), default=1.0)
        floor = 0.75 if self.stage == self.stages - 1 else 0.625
        self.weak_commands = [cmd for cmd, result in zip(self.checks()[1:], results[1:], strict=True)
                              if result["success"] < floor or result.get("invalid", 0) > 0]
        self.replay = 0.45 if self.weak_commands else 0.25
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
            self.weak_commands = []
            self.streak = 0
            self.best = -1.0e9
        return improved, advanced


class MarkerCourse(Course):
    """Mix all animation families from the first update, then raise difficulty."""
    def __init__(self):
        super().__init__()
        self.mode = "markers"
        self.focus = 0

    def restore(self, state):
        state = state.copy()
        if state.pop("progressive", False):
            # The old course prepended three partial-clip stages to the three
            # full-clip levels. Only full-clip validation carries forward.
            previous = state["stage"]
            state["stage"] = max(0, previous - 3)
            if previous < 3:
                state.update(streak=0, best=-1.e9, weak_commands=[])
        super().restore(state)

    def recheck(self):
        """Keep the trained level and require fresh validation of the revised actor/objective."""
        self.stage = min(self.stage, self.stages - 1)
        self.streak, self.best, self.weak_commands = 0, -1.e9, []
        self.replay = .25

    @property
    def level_index(self):
        return min(self.stage, len(LEVELS)-1)

    @property
    def stages(self):
        return len(LEVELS)

    @property
    def current(self):
        return self.focus, LEVELS[self.level_index]

    def checks(self):
        current = self.current
        return [current] + [(s,d) for d in LEVELS[:self.level_index+1] for s in range(len(NAMES))
                            if (s,d) != current]

    def sample(self, n, rng, ids=None):
        ids = np.arange(n) if ids is None else np.asarray(ids, dtype=int)
        size = len(NAMES)
        skills = ids % size if n >= size else rng.integers(size, size=len(ids))
        level = self.current[1]
        levels = np.full(len(ids), level)
        if self.level_index:
            # Each family keeps both current and rehearsal lanes when space permits.
            groups = n // size
            old = (ids // size < max(1, round(groups*self.replay))) if groups >= 2 else rng.random(len(ids)) < self.replay
            levels[old] = rng.choice(LEVELS[:self.level_index], old.sum())
            if self.weak_commands:
                focus = old & (rng.random(len(ids)) < .5)
                commands = np.array(self.weak_commands)[rng.integers(len(self.weak_commands), size=focus.sum())]
                skills[focus], levels[focus] = commands.T
        return skills, levels

    def record(self, results):
        checks = self.checks()
        if self.complete or len(results) != len(checks):
            raise ValueError("Wrong marker validation set")
        scores = [r["success"] if not r.get("invalid", 0) else 0. for r in results]
        self.weak_commands = [cmd for cmd, score in zip(checks, scores) if cmd[1] < self.current[1] and score < .75]
        self.replay = .45 if self.weak_commands else .25
        weakest = min((i for i, cmd in enumerate(checks) if cmd[1] == self.current[1]), key=scores.__getitem__)
        self.focus = checks[weakest][0]
        self.streak = self.streak + 1 if min(scores) >= .75 else 0
        # Rank early candidates even while no lane can finish a whole clip.
        tracking = [r["clip_fraction"] * np.exp(-r["marker_error_m"] / .08) for r in results]
        score = min(scores) + np.mean(scores).item() + .1 * np.mean(tracking).item()
        improved = score > self.best
        self.best = max(self.best, score)
        advanced = self.streak >= 2
        if advanced:
            self.stage += 1
            self.streak, self.best, self.weak_commands = 0, -1.e9, []
        return improved, advanced


def course_for(mode):
    return MarkerCourse() if mode == "markers" else Course(mode)
