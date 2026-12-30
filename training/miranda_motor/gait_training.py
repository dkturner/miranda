"""Progressive whole-body imitation, using unweighted command MSE at every horizon."""
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from threading import Event
from time import monotonic

import torch
from torch.nn import functional as F

from .recurrent import GaitPolicy

SCHEMA = "miranda-recurrent-ik-2"
DEFAULT_RUN = Path(__file__).resolve().parents[1] / "runs/miranda"


@dataclass(frozen=True)
class Stage:
    length: int
    updates: int
    physical: bool


def curriculum(ticks, fit_steps=250, physical_steps=32):
    """Cover the launch, alternating steps and finally the complete clip."""
    if min(fit_steps, physical_steps) < 1 or ticks <= 96:
        raise ValueError("Expected positive stage budgets and a walk longer than 96 ticks")
    return (Stage(4, fit_steps, False), Stage(12, fit_steps, False), Stage(25, fit_steps, False),
            Stage(48, physical_steps, True), Stage(96, physical_steps, True), Stage(ticks, 0, True))


@dataclass(frozen=True)
class Snapshot:
    update: int
    stage: Stage
    progress: int
    losses: tuple
    weights: dict


class Trainer:
    def __init__(self, world, plan, run=DEFAULT_RUN, *, seed=1, fit_steps=250,
                 physical_steps=32, learning_rate=.0005):
        self.world = world
        self.plan = plan
        self.path = Path(run) / "latest.pt"
        self.stages = curriculum(plan.ticks, fit_steps, physical_steps)
        self.stop = Event()
        self.rng = torch.Generator().manual_seed(seed)
        self.device = world.place
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.policy = GaitPolicy(world.rig, plan.ticks).to(self.device)
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=learning_rate)
        self.history = deque(maxlen=256)
        self.update = 0
        self.index = self.progress = 0
        self.signature = tuple(name for name, _, _ in world.rig.joints)
        if self.path.exists():
            data = torch.load(self.path, map_location="cpu", weights_only=True)
            if data.get("schema") != SCHEMA or data.get("joints") != self.signature:
                raise ValueError(f"Incompatible Miranda checkpoint at {self.path}")
            self.stages = tuple(Stage(*row) for row in data["stages"])
            self.index, self.progress, self.update = data["position"]
            self.policy.load_state_dict(data["policy"])
            self.optimizer.load_state_dict(data["optimizer"])
            self.rng.set_state(data["rng"])
            self.history.extend(data["history"])
        self.latest = self.snapshot()

    @property
    def stage(self):
        return self.stages[self.index]

    def snapshot(self):
        weights = {k: v.to("cpu", copy=True) for k, v in self.policy.state_dict().items()}
        return Snapshot(self.update, self.stage, self.progress, tuple(self.history), weights)

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temp = self.path.with_suffix(".tmp")
        torch.save(dict(schema=SCHEMA, joints=self.signature, policy=self.policy.state_dict(),
                        optimizer=self.optimizer.state_dict(), rng=self.rng.get_state(),
                        stages=[(s.length, s.updates, s.physical) for s in self.stages],
                        position=(self.index, self.progress, self.update), history=list(self.history)), temp)
        temp.replace(self.path)

    def step(self):
        stage = self.stage
        last = self.plan.ticks - stage.length
        starts = torch.randint(last + 1, (self.world.n,), generator=self.rng)
        if self.world.n > 1:
            starts[0] = 0
        starts = starts.to(self.device)
        readings, previous, target = self.plan.window(starts, stage.length)
        if stage.physical:
            # The full clip always starts at frame zero. Give the other lanes
            # small horizontal velocity perturbations, keeping lane zero exact.
            offset = None
            if last == 0 and self.world.n > 1:
                offset = torch.rand((self.world.n, 2), generator=self.rng) * .04 - .02
                offset[0] = 0.
            initial = self.world.begin(self.plan, starts, offset)
            # Label the policy's actual pre-command state with the same
            # teacher used in replay. Only the policy drives the world.
            labels = [self.world.teacher_command(self.plan, starts)]

            def advance(action, t):
                reading = self.world.advance(action)
                labels.append(self.world.teacher_command(self.plan, starts + t + 1))
                return reading
        else:
            initial = readings[0]
            def advance(action, t):
                return readings[t + 1]

        self.optimizer.zero_grad(set_to_none=True)
        prediction = self.policy.unroll(initial, starts, previous, stage.length, advance, self.stop)
        if prediction is None:
            return None
        if stage.physical:
            target = torch.stack(labels)
        loss = F.mse_loss(prediction, target)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 1., error_if_nonfinite=True)
        self.optimizer.step()
        self.update += 1
        self.progress += 1
        value = loss.item()
        self.history.append((self.update, value))
        if self.progress == stage.updates:
            self.index += 1
            self.progress = 0
            if self.stage.physical and not stage.physical:
                # Keep the fitted weights. Use smaller steps on the model's own states.
                self.optimizer = torch.optim.Adam(self.policy.parameters(),
                                                  lr=self.optimizer.param_groups[0]["lr"] * .1)
        return value

    def train(self, updates=None):
        start = self.update
        saved = published = monotonic()
        try:
            while not self.stop.is_set() and (updates is None or self.update - start < updates):
                stage = self.stage
                value = self.step()
                if value is None:
                    break
                now = monotonic()
                if self.progress <= 1 or now - published >= 1.:
                    self.latest = self.snapshot()
                    published = now
                    source = "Hotfish" if stage.physical else "IK"
                    print(f"Update {self.update}  {source}  {stage.length} ticks  MSE {value:.8f}", flush=True)
                if self.progress == 0 or now - saved >= 60.:
                    self.save()
                    saved = now
        finally:
            if self.update != start:
                self.latest = self.snapshot()
                self.save()
