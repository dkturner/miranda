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
from hotfish import direct
from torch.nn import functional as F

from .frames import FramePool, run_workers
from .ik import Gait, RestPose
from .model import build_model, compile_rollout
from .nn import UNROLL, WalkerPolicy


DEFAULT_CHECKPOINT = Path(__file__).resolve().parents[1] / "runs/simple/physics.pt"


@dataclass(frozen=True)
class TrainingConfig:
    workers: int = 2
    batch_size: int = 64
    pool_size: int = 16384
    recovery_iterations: int = 6
    learning_rate: float = .002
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
        streams = np.random.SeedSequence(config.seed).spawn(config.workers)
        # Never make the first walk or the next SGD batch wait for an IK
        # optimizer holding the interpreter lock in the recovery process.
        def producer(name, seeds, *, walk_only=False):
            return ctx.Process(
                name=name, target=run_workers,
                args=(seeds, gait, rest, config.recovery_iterations, self.stop, incoming, self.errors),
                kwargs=dict(walk_only=walk_only, walk_first=config.workers == 1),
            )

        self.simulations = [producer("walker-physics", streams[:1], walk_only=config.workers > 1)]
        if config.workers > 1:
            self.simulations.append(producer("walker-recovery", streams[1:]))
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
        elif config.checkpoint == DEFAULT_CHECKPOINT:
            # The previous training objective used recorded sensors. Keep its
            # weights, but start new momentum and a separate loss history.
            previous = DEFAULT_CHECKPOINT.with_name("recurrent.pt")
            if previous.exists():
                state = torch.load(previous, map_location="cpu", weights_only=True)
                self.policy.load_state_dict(state["policy"])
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
        for process in self.simulations:
            if not self.stop.is_set() and process.exitcode is not None:
                raise RuntimeError(f"{process.name} exited with code {process.exitcode}")

    def start(self):
        for process in self.simulations:
            process.start()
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
        # One private, reusable Hotfish program for the entire SGD batch.
        device = direct.Device()
        try:
            # Each call spans just four substeps. Saving each state avoids
            # rerunning physics to reconstruct them during backward.
            rollout = compile_rollout(device, build_model(), self.config.batch_size,
                                      checkpoint_interval=1).as_torch()
            self._optimize(rollout)
        finally:
            device.wait_idle()

    def _optimize(self, rollout):
        step = initial = self.history[-1][0] if self.history else 0
        published = saved = monotonic()
        while (batch := self.pool.next_batch()) is not None:
            obs, state, target = batch
            state = tuple(field.contiguous().to(self.device) for field in state)
            self.optimizer.zero_grad(set_to_none=True)
            predictions = self.policy.unroll(obs.to(self.device), state, rollout)
            loss = F.mse_loss(predictions, target.to(self.device))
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
