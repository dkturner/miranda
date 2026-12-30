"""Threaded imitation training for the simple walker."""

from collections import deque
from dataclasses import dataclass
from enum import Enum
from multiprocessing import get_context
from pathlib import Path
from queue import Empty
from threading import Thread
from time import monotonic
from traceback import format_exc

import numpy as np
import torch
from hotfish import direct
from torch.nn import functional as F

from .frames import FramePool, fixed_gait_windows, run_workers
from .ik import Gait, RestPose
from .model import build_model, compile_rollout
from .nn import MEMORY, UNROLL, WalkerPolicy


DEFAULT_CHECKPOINT = Path(__file__).resolve().parents[1] / "runs/simple/phases.pt"


class Phase(Enum):
    OVERFIT = "1/3  Overfit"
    WALK = "2/3  Closed-loop walk"
    RECOVERY = "3/3  Recovery + walk"


@dataclass(frozen=True)
class TrainingConfig:
    workers: int = 2
    batch_size: int = 64
    pool_size: int = 16384
    recovery_iterations: int = 6
    overfit_steps: int = 1500
    walk_steps: int = 250
    physics_grad_ticks: int = 2
    overfit_learning_rate: float = .001
    learning_rate: float = .002
    seed: int = 1
    checkpoint: Path | None = None

    def __post_init__(self):
        if self.workers < 1 or self.pool_size < 2*UNROLL or not 0 < self.batch_size <= self.pool_size:
            raise ValueError(f"Use at least one worker and a pool of at least {2*UNROLL} frames and at least the batch size")
        if min(self.overfit_steps, self.walk_steps, self.recovery_iterations, self.seed) < 0:
            raise ValueError("Use nonnegative phase lengths, recovery iterations and seed")
        if not 1 <= self.physics_grad_ticks <= UNROLL:
            raise ValueError(f"Use a physics gradient block of 1 to {UNROLL} ticks")
        if not all(0 < rate < np.inf for rate in (self.overfit_learning_rate, self.learning_rate)):
            raise ValueError("Use positive finite learning rates")


@dataclass(frozen=True)
class Snapshot:
    phase: Phase
    phase_step: int
    phase_length: int | None
    overfit_mse: float | None
    weights: dict[str, torch.Tensor]
    losses: tuple[tuple[int, float], ...]


def _add_residual_layer(state: dict, policy: WalkerPolicy) -> None:
    """Upgrade the four-hidden-layer checkpoint in memory, including Adam or SGD state."""
    weights = state["policy"]
    if "network.5.weight" not in weights:
        return
    for old, new in ((5, 6), (7, 8)):
        for field in ("weight", "bias"):
            weights[f"network.{new}.{field}"] = weights.pop(f"network.{old}.{field}")

    # PyTorch pairs saved parameter IDs with live parameters by position.
    # Insert unused IDs so the old momentum stays with the two shifted layers.
    ids = state["optimizer"]["param_groups"][0]["params"]
    for index, (name, parameter) in enumerate(policy.named_parameters()):
        if name.startswith("network.5."):
            weights[name] = parameter.detach()
            ids.insert(index, len(ids))


def _extend_clock(state: dict, policy: WalkerPolicy) -> None:
    """Add silent timing inputs before the learned memory in older checkpoints."""
    weights = state["policy"]
    clock = weights["clock"]
    if clock.shape[1] != 12:
        return
    extra = policy.clock.shape[1] - clock.shape[1]

    def expand(matrix: torch.Tensor) -> torch.Tensor:
        zeros = matrix.new_zeros((len(matrix), extra))
        return torch.cat((matrix[:, :-MEMORY], zeros, matrix[:, -MEMORY:]), dim=1)

    name = "network.0.weight"
    original = weights[name]
    weights[name] = expand(original)
    weights["clock"] = torch.cat((clock, policy.clock[:, clock.shape[1]:].cpu()), dim=1)
    # SGD momentum and Adam moments follow the weight layout. Leave scalar
    # counters and the state of every other parameter intact.
    optimizer = state["optimizer"]
    index = list(dict(policy.named_parameters())).index(name)
    key = optimizer["param_groups"][0]["params"][index]
    buffers = optimizer["state"].get(key, {})
    for field, value in buffers.items():
        if isinstance(value, torch.Tensor) and value.shape == original.shape:
            buffers[field] = expand(value)


class Trainer:
    """One writer for each of the physics worlds, frame pool and policy."""

    def __init__(self, config: TrainingConfig, gait: Gait, rest: RestPose):
        self.config = config
        self.gait = gait
        self.overfit_steps = config.overfit_steps
        self.walk_steps = config.walk_steps
        self.overfit_mse: float | None = None
        self.step = 0
        ctx = get_context("spawn")
        self.stop = ctx.Event()
        self.errors = ctx.SimpleQueue()
        self.recovery = ctx.Event()
        incoming = ctx.Queue(maxsize=8)
        self.pool = FramePool(config.pool_size, config.batch_size, config.seed, self.stop, incoming)
        streams = np.random.SeedSequence(config.seed).spawn(config.workers)
        # Never make the first walk or the next SGD batch wait for an IK
        # optimizer holding the interpreter lock in the recovery process.
        def producer(name, seeds, *, walk_first=False):
            return ctx.Process(
                name=name, target=run_workers,
                args=(seeds, gait, rest, config.recovery_iterations, self.stop, incoming, self.errors),
                kwargs=dict(walk_first=walk_first,
                            recovery=self.recovery if config.workers == 1 else None),
            )

        self.simulations = [producer("walker-physics", streams[:1], walk_first=True)]
        if config.workers > 1:
            self.simulations.append(producer("walker-recovery", streams[1:]))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(config.seed)
            self.policy = WalkerPolicy(len(gait.angles)).to(self.device)
        self.history: deque[tuple[int, float]] = deque(maxlen=256)
        self.sampler = torch.Generator().manual_seed(config.seed)
        state = None
        if config.checkpoint is not None and config.checkpoint.exists():
            state = torch.load(config.checkpoint, map_location="cpu", weights_only=True)
            if "schedule" not in state or "clock" not in state["policy"]:
                raise ValueError(f"{config.checkpoint} predates the gait clock. Use a new checkpoint path.")
            _add_residual_layer(state, self.policy)
            _extend_clock(state, self.policy)
            self.policy.load_state_dict(state["policy"])
            self.overfit_steps, self.walk_steps = state["schedule"]
            self.step = state["step"]
            self.overfit_mse = state["overfit_mse"]
            self.history.extend(state["losses"])
            self.sampler.set_state(state["sampler"])
        self.optimizer = self._optimizer()
        if state is not None:
            rate = self.optimizer.param_groups[0]["lr"]
            self.optimizer.load_state_dict(state["optimizer"])
            self.optimizer.param_groups[0]["lr"] = rate
        self.latest = self._snapshot()
        self.threads = [
            Thread(name="shuffle", target=self._run, args=(self.pool.shuffle,)),
            Thread(name="training", target=self._run, args=(self._train,)),
        ]

    @property
    def phase(self) -> Phase:
        if self.step < self.overfit_steps:
            return Phase.OVERFIT
        if self.step < self.overfit_steps + self.walk_steps:
            return Phase.WALK
        return Phase.RECOVERY

    def _optimizer(self) -> torch.optim.Optimizer:
        if self.phase == Phase.OVERFIT:
            return torch.optim.Adam(self.policy.parameters(), lr=self.config.overfit_learning_rate)
        return torch.optim.SGD(self.policy.parameters(), lr=self.config.learning_rate, momentum=.9)

    def _run(self, work):
        try:
            work()
        except Exception:
            self.errors.put(format_exc())
            self.stop.set()

    def check(self):
        if not self.errors.empty():
            raise RuntimeError(self.errors.get())
        for process in self.simulations:
            if not self.stop.is_set() and process.exitcode is not None:
                raise RuntimeError(f"{process.name} exited with code {process.exitcode}")

    def start(self):
        for thread in self.threads:
            thread.start()

    def close(self):
        self.stop.set()
        for thread in self.threads:
            if thread.ident is not None:
                thread.join()
        active = [p for p in self.simulations if p.pid is not None]
        if active:
            # Let the worker process finish writing any in-flight episodes
            # even after the shuffle thread has stopped consuming them.
            deadline = monotonic() + 10
            while any(p.is_alive() for p in active) and monotonic() < deadline:
                try:
                    self.pool.incoming.get(timeout=.1)
                except Empty:
                    pass
            for process in active:
                if process.is_alive():
                    process.terminate()
                process.join()
        self.pool.incoming.close()
        self.check()

    def _snapshot(self):
        # The UI only reads completed copies. Never mutate its parameters
        # while it is running a physics step.
        weights = {k: v.to("cpu", copy=True) for k, v in self.policy.state_dict().items()}
        if self.phase == Phase.OVERFIT:
            start, length = 0, self.overfit_steps
        elif self.phase == Phase.WALK:
            start, length = self.overfit_steps, self.walk_steps
        else:
            start, length = self.overfit_steps + self.walk_steps, None
        return Snapshot(self.phase, self.step - start, length, self.overfit_mse,
                        weights, tuple(self.history))

    def _save(self):
        path = self.config.checkpoint
        if path is None:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(path.suffix + ".tmp")
        torch.save(dict(policy=self.policy.state_dict(), optimizer=self.optimizer.state_dict(),
                        step=self.step, schedule=(self.overfit_steps, self.walk_steps),
                        sampler=self.sampler.get_state(), overfit_mse=self.overfit_mse,
                        losses=list(self.history)), temp)
        temp.replace(path)

    def _train(self):
        initial = self.step
        self.published = self.saved = monotonic()
        device = direct.Device()
        try:
            if self.phase == Phase.OVERFIT:
                self._overfit(device)
            if self.stop.is_set():
                return
            self.simulations[0].start()
            rollout = compile_rollout(device, build_model(), self.config.batch_size,
                                      checkpoint_interval=1).as_torch()
            self._closed_loop(rollout)
        finally:
            device.wait_idle()
            if self.step != initial:
                self.latest = self._snapshot()
                self._save()

    def _update(self, predictions: torch.Tensor, target: torch.Tensor):
        self.optimizer.zero_grad(set_to_none=True)
        loss = F.mse_loss(predictions, target)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 1., error_if_nonfinite=True)
        self.optimizer.step()
        self.step += 1
        self.history.append((self.step, loss.item()))

    def _publish(self, transition: bool):
        now = monotonic()
        if transition or self.step == 1 or now - self.published >= .25:
            self.latest = self._snapshot()
            self.published = now
        if transition or now - self.saved >= 60:
            self._save()
            self.saved = now

    def _overfit(self, device):
        recording = fixed_gait_windows(device, self.gait, self.stop)
        if recording is None:
            return
        obs, target = (x.contiguous().to(self.device) for x in recording)
        while self.phase == Phase.OVERFIT and not self.stop.is_set():
            # Settle the sharp extrema before switching to closed-loop SGD.
            if self.step >= self.overfit_steps - self.overfit_steps // 5:
                self.optimizer.param_groups[0]["lr"] = self.config.overfit_learning_rate * .1
            indices = torch.randint(obs.shape[1], (self.config.batch_size,),
                                    generator=self.sampler).to(self.device)
            self._update(self.policy.imitate_recording(obs[:, indices]), target[:, indices])
            finished = self.phase != Phase.OVERFIT
            if finished:
                with torch.no_grad():
                    self.overfit_mse = F.mse_loss(self.policy.imitate_recording(obs), target).item()
                # Keep the fitted weights. Start physics training with fresh momentum.
                self.optimizer = self._optimizer()
            self._publish(finished)

    def _closed_loop(self, rollout):
        while not self.stop.is_set():
            phase = self.phase
            if phase == Phase.RECOVERY and not self.recovery.is_set():
                self.recovery.set()
                if len(self.simulations) > 1:
                    self.simulations[1].start()
            batch = self.pool.next_batch(mixed=phase == Phase.RECOVERY)
            if batch is None:
                return
            obs, state, target = batch
            state = tuple(field.contiguous().to(self.device) for field in state)
            predictions = self.policy.unroll(obs.to(self.device), state, rollout,
                                             physics_grad_ticks=self.config.physics_grad_ticks)
            self._update(predictions, target.to(self.device))
            self._publish(self.phase != phase)
