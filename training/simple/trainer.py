"""Threaded imitation training for the simple walker."""

from collections import deque
from dataclasses import dataclass
from multiprocessing import get_context
from pathlib import Path
from queue import Empty
from threading import Thread
from time import monotonic
from traceback import format_exc

import numpy as np
import torch
from torch.nn import functional as F

from .frames import FramePool, run_workers
from .ik import Gait, RestPose
from .nn import UNROLL, WalkerPolicy


@dataclass(frozen=True)
class TrainingConfig:
    workers: int = 2
    batch_size: int = 64
    pool_size: int = 16384
    recovery_iterations: int = 6
    learning_rate: float = .2
    seed: int = 1
    checkpoint: Path | None = None

    def __post_init__(self):
        if self.workers < 1 or self.pool_size < 2*UNROLL or not 0 < self.batch_size <= self.pool_size:
            raise ValueError(f"Use at least one worker and a pool of at least {2*UNROLL} frames and at least the batch size")
        if self.recovery_iterations < 0 or not 0 < self.learning_rate < np.inf or self.seed < 0:
            raise ValueError("Use a positive learning rate and nonnegative iterations and seed")


@dataclass(frozen=True)
class Snapshot:
    weights: dict[str, torch.Tensor]
    losses: tuple[tuple[int, float], ...]


class Trainer:
    """One writer for each of the physics worlds, frame pool and policy."""

    def __init__(self, config: TrainingConfig, gait: Gait, rest: RestPose):
        self.config = config
        ctx = get_context("spawn")
        self.stop = ctx.Event()
        self.errors = ctx.SimpleQueue()
        incoming = ctx.Queue(maxsize=8)
        self.pool = FramePool(config.pool_size, config.batch_size, config.seed, self.stop, incoming)
        self.simulations = ctx.Process(
            name="walker-physics", target=run_workers,
            args=(config.workers, config.seed, gait, rest, config.recovery_iterations,
                  self.stop, incoming, self.errors),
        )
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(config.seed)
            self.policy = WalkerPolicy().to(self.device)
        self.optimizer = torch.optim.SGD(self.policy.parameters(), lr=config.learning_rate, momentum=.9)
        self.history: deque[tuple[int, float]] = deque(maxlen=256)
        if config.checkpoint is not None and config.checkpoint.exists():
            state = torch.load(config.checkpoint, map_location="cpu", weights_only=True)
            self.policy.load_state_dict(state["policy"])
            self.optimizer.load_state_dict(state["optimizer"])
            self.optimizer.param_groups[0]["lr"] = config.learning_rate
            self.history.extend(state["losses"])
        self.latest = self._snapshot()
        self.threads = [
            Thread(name="shuffle", target=self._run, args=(self.pool.shuffle,)),
            Thread(name="sgd", target=self._run, args=(self._train,)),
        ]

    def _run(self, work):
        try:
            work()
        except Exception:
            self.errors.put(format_exc())
            self.stop.set()

    def check(self):
        if not self.errors.empty():
            raise RuntimeError(self.errors.get())
        if not self.stop.is_set() and self.simulations.exitcode is not None:
            raise RuntimeError(f"Simulation process exited with code {self.simulations.exitcode}")

    def start(self):
        self.simulations.start()
        for thread in self.threads:
            thread.start()

    def close(self):
        self.stop.set()
        for thread in self.threads:
            if thread.ident is not None:
                thread.join()
        if self.simulations.pid is not None:
            # Let the worker process finish writing any in-flight episodes
            # even after the shuffle thread has stopped consuming them.
            deadline = monotonic() + 10
            while self.simulations.is_alive() and monotonic() < deadline:
                try:
                    self.pool.incoming.get(timeout=.1)
                except Empty:
                    pass
            if self.simulations.is_alive():
                self.simulations.terminate()
            self.simulations.join()
        self.pool.incoming.close()
        self.check()

    def _snapshot(self):
        # The UI only reads completed copies. Never mutate its parameters
        # while it is running a physics step.
        weights = {k: v.to("cpu", copy=True) for k, v in self.policy.state_dict().items()}
        return Snapshot(weights, tuple(self.history))

    def _save(self):
        path = self.config.checkpoint
        if path is None:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(path.suffix + ".tmp")
        torch.save(dict(policy=self.policy.state_dict(), optimizer=self.optimizer.state_dict(),
                        losses=list(self.history)), temp)
        temp.replace(path)

    def _train(self):
        step = initial = self.history[-1][0] if self.history else 0
        published = saved = monotonic()
        while (batch := self.pool.next_batch()) is not None:
            obs, target = (x.to(self.device) for x in batch)
            self.optimizer.zero_grad(set_to_none=True)
            loss = F.mse_loss(self.policy.unroll(obs), target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 1., error_if_nonfinite=True)
            self.optimizer.step()
            step += 1
            self.history.append((step, loss.item()))
            now = monotonic()
            if step == initial+1 or now - published >= .25 or self.pool.ready.empty():
                self.latest = self._snapshot()
                published = now
            if now - saved >= 60:
                self._save()
                saved = now
        if step != initial:
            self.latest = self._snapshot()
            self._save()
