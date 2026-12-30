"""Online teacher simulations and a bounded, shuffled pool of imitation frames."""

from collections.abc import Iterable
from queue import Empty, Full, Queue
from threading import Event, Thread
from traceback import format_exc

import numpy as np
import torch
from hotfish import direct
from torch import Tensor

from .ik import Gait, RestPose
from .model import MUSCLE_COUNT, WalkerSimulation, _FLOOR
from .nn import N_OBS, REST, UNROLL, WALK, live_observation
from .recovery import RecoveryOptimizer
from .starts import sample_starts


def out_of_bounds(position) -> bool:
    x, y, z = position
    return (not np.isfinite(position).all() or z < -.65 or
            abs(x) > _FLOOR.size[0]/2 - 1 or abs(y) > _FLOOR.size[1]/2 - 3)


def record(walker: WalkerSimulation, command: float, actions: Iterable,
           stop: Event) -> Tensor | None:
    """Keep observations and their next applied pulls in the same row."""
    rows = []
    for action in actions:
        if stop.is_set():
            return None
        obs = live_observation(walker, command)
        walker.step(action.tolist())
        if out_of_bounds(walker.torso_position):
            return None
        rows.append(torch.cat((obs, obs.new_tensor(walker.previous_activations))))
    frames = torch.stack(rows)
    return frames if frames.isfinite().all() else None


def simulate(index: int, rng: np.random.Generator, gait: Gait, rest: RestPose,
             iterations: int, stop: Event, incoming, *, walk_only: bool) -> None:
    """Each worker owns its device, physics state and recovery optimizer."""
    device = direct.Device()
    try:
        walker = WalkerSimulation(device)
        solver = None
        walking = index % 2 == 0
        continuing = False
        while not stop.is_set():
            if walking:
                start = sample_starts(1, seed=rng, target=rest, gait=gait)
                walker.reset(start.state)
                # Match synthetic poses to a gait phase without giving the
                # network a phase input. A sampled trot already has a phase.
                phase = int(start.gait_tick[0])
                if phase < 0:
                    angles = np.asarray(walker.joint_state())[:, 0]
                    phase = int(np.argmin(np.square(gait.angles - angles).sum(1)))
                ticks = len(gait.angles)
                length = int(rng.integers(ticks//2, ticks + 1))
                actions = (gait.controlled_activations(phase + t, walker.world) for t in range(length))
                frames = record(walker, WALK, actions, stop)
                # Some stops keep the real walking velocities, contacts and
                # previous pulls. Other stops start at a fresh sampled pose.
                continuing = frames is not None and rng.random() < .5
            else:
                if not continuing:
                    walker.reset(sample_starts(1, seed=rng, target=rest, gait=gait).state)
                if solver is None:
                    solver = RecoveryOptimizer(device, target=rest)
                plan = solver.solve(walker.rigid_state(), iterations=iterations, stop=stop,
                                    previous=walker.previous_activations if continuing else None)
                frames = record(walker, REST, plan.activations[:, 0], stop)
                continuing = False
            if frames is not None:
                while not stop.is_set():
                    try:
                        incoming.put(frames.numpy(), timeout=.1)
                        break
                    except Full:
                        continue
            walking = walk_only or not walking
    finally:
        device.wait_idle()


def run_workers(workers, seed, gait, rest, iterations, stop, incoming, errors):
    """Isolate native Hotfish calls that hold the GIL from SGD and the UI."""
    torch.set_num_threads(1)

    def worker(i, stream):
        try:
            # Keep new walks coming while the other threads optimize stops.
            simulate(i, np.random.default_rng(stream), gait, rest, iterations, stop, incoming,
                     walk_only=workers > 1 and i == 0)
        except Exception:
            errors.put(format_exc())
            stop.set()

    seeds = np.random.SeedSequence(seed).spawn(workers)
    threads = [Thread(name=f"simulation-{i}", target=worker, args=(i, s)) for i, s in enumerate(seeds)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()


class FramePool:
    """Shuffle whole windows, keeping their ticks in simulation order."""

    def __init__(self, capacity: int, batch_size: int, seed: int, stop, incoming):
        if not 0 < batch_size <= capacity or capacity < 2*UNROLL:
            raise ValueError("The pool must fit a full window for each command")
        self.stop = stop
        self.batch_size = batch_size
        self.capacity = capacity
        self.rng = torch.Generator().manual_seed(seed)
        self.incoming = incoming
        self.ready: Queue[Tensor] = Queue(maxsize=2)
        self.counts: tuple[int, int] = (0, 0)  # total walk and rest frames received
        self.frames = [torch.empty(0, N_OBS + MUSCLE_COUNT) for _ in range(2)]
        self.starts = [torch.empty(0, dtype=torch.long) for _ in range(2)]
        self.orders = [torch.empty(0, dtype=torch.long) for _ in range(2)]

    @property
    def size(self):
        return sum(map(len, self.frames))

    def _append(self, episode: Tensor):
        # One worker message is one uninterrupted walk or recovery. Only
        # register windows fully contained in that message, even when two
        # consecutive episodes have the same command.
        i = 0 if episode[0, 0] == WALK else 1
        counts = list(self.counts)
        counts[i] += len(episode)
        self.counts = counts[0], counts[1]
        limit = (self.capacity + 1 - i)//2
        old = len(self.frames[i])
        drop = max(0, old + len(episode) - limit)
        self.frames[i] = torch.cat((self.frames[i], episode))[drop:]
        new = old + torch.arange(max(0, len(episode)-UNROLL+1))
        starts = torch.cat((self.starts[i], new)) - drop
        self.starts[i] = starts[starts >= 0]
        self.orders[i] = self.orders[i][:0]

    def _draw(self):
        walk, rest = map(len, self.starts)
        half = self.batch_size//2
        if self.batch_size % 2:
            half += int(torch.randint(2, (), generator=self.rng))
        n = half if walk+rest < self.batch_size else max(self.batch_size-rest, min(half, walk))
        parts = []
        for i, take in enumerate((n, self.batch_size-n)):
            if not take:
                continue
            if take > len(self.starts[i]):
                # A small full pool may have fewer distinct windows than
                # the batch size. Sample with replacement in that case.
                self.orders[i] = torch.randint(len(self.starts[i]), (take,), generator=self.rng)
            elif len(self.orders[i]) < take:
                self.orders[i] = torch.randperm(len(self.starts[i]), generator=self.rng)
            starts = self.starts[i][self.orders[i][:take]]
            self.orders[i] = self.orders[i][take:]
            parts.append(self.frames[i][starts[:, None] + torch.arange(UNROLL)])
        windows = torch.cat(parts)[torch.randperm(self.batch_size, generator=self.rng)]
        return windows.transpose(0, 1)

    def shuffle(self):
        budget = 0
        cost = self.batch_size * UNROLL

        def can_draw():
            return budget >= cost and (
                sum(map(len, self.starts)) >= self.batch_size or self.size == self.capacity
            )

        while not self.stop.is_set():
            try:
                timeout = .1 if not can_draw() else (.005 if self.ready.full() else 0.)
                frames = self.incoming.get(timeout=timeout)
                self._append(torch.from_numpy(frames))
                # Charge replay for every tick in the unrolled batch.
                budget = min(self.capacity*64, budget + len(frames)*64)
            except Empty:
                pass
            if can_draw() and not self.ready.full():
                self.ready.put_nowait(self._draw())
                budget -= cost

    def next_batch(self) -> tuple[Tensor, Tensor] | None:
        while not self.stop.is_set():
            try:
                rows = self.ready.get(timeout=.1)
                return rows[..., :N_OBS], rows[..., N_OBS:]
            except Empty:
                continue
        return None
