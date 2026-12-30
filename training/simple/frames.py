"""Online teacher simulations and a bounded, shuffled pool of imitation frames."""

from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from queue import Empty, Full, Queue
from threading import Event
from traceback import format_exc

import numpy as np
import torch
from hotfish import direct
from torch import Tensor

from .ik import Gait, RestPose
from .model import MUSCLE_COUNT, WalkerSimulation, _FLOOR
from .nn import N_OBS, REST, UNROLL, WALK, live_observation
from .recovery import RecoveryOptimizer
from .sensors import FLOOR
from .starts import sample_starts


_STATE_FIELDS = (3, 4, 3, 3)  # position, XYZW orientation, velocity, spin
_STATE_SIZE = (FLOOR + 1) * sum(_STATE_FIELDS)
FRAME_SIZE = N_OBS + _STATE_SIZE + MUSCLE_COUNT


def out_of_bounds(position) -> bool:
    x, y, z = position
    return (not np.isfinite(position).all() or z < -.65 or
            abs(x) > _FLOOR.size[0]/2 - 1 or abs(y) > _FLOOR.size[1]/2 - 3)


def record(walker: WalkerSimulation, command: float, actions: Iterable,
           stop: Event) -> Tensor | None:
    """Any tick may start a window. Capture its state before applying the label."""
    rows = []
    for action in actions:
        if stop.is_set():
            return None
        obs = live_observation(walker, command)
        state = torch.from_numpy(np.concatenate(walker.rigid_state(), axis=-1)).flatten()
        walker.step(action.tolist())
        if out_of_bounds(walker.torso_position):
            return None
        rows.append(torch.cat((obs, state, obs.new_tensor(walker.previous_activations))))
    frames = torch.stack(rows)
    return frames if frames.isfinite().all() else None


class Simulation:
    """One independent live world. Only the recovery planning runs in a batch."""

    def __init__(self, stream, gait: Gait, rest: RestPose, stop, incoming):
        self.rng = np.random.default_rng(stream)
        self.gait = gait
        self.rest = rest
        self.stop = stop
        self.incoming = incoming
        self.device = direct.Device()
        self.walker = WalkerSimulation(self.device)

    def reset(self):
        start = sample_starts(1, seed=self.rng, target=self.rest, gait=self.gait)
        self.walker.reset(start.state)
        return int(start.gait_tick[0])

    def publish(self, frames):
        if frames is None:
            return False
        while not self.stop.is_set():
            try:
                self.incoming.put(frames.numpy(), timeout=.1)
                return True
            except Full:
                continue
        return False

    def walk(self):
        if self.stop.is_set():
            return False
        phase = self.reset()
        gait = self.gait
        if phase < 0:
            angles = np.asarray(self.walker.joint_state())[:, 0]
            phase = int(np.argmin(np.square(gait.angles - angles).sum(1)))
        ticks = len(gait.angles)
        length = int(self.rng.integers(ticks//2, ticks + 1))
        actions = (gait.controlled_activations(phase + t, self.walker.world) for t in range(length))
        return self.publish(record(self.walker, WALK, actions, self.stop))

    def prepare_stop(self, walk):
        # Either stop the live walk with all its history or start a fresh pose.
        continuing = walk and self.walk() and self.rng.random() < .5
        if not continuing and not self.stop.is_set():
            self.reset()
        return continuing

    def recover(self, actions):
        self.publish(record(self.walker, REST, actions, self.stop))


def _recover_group(worlds, iterations, stop, *, walk_first):
    # The devices are independent while recording. Once all lanes are ready,
    # reuse the first idle device for a single batched optimization.
    n = len(worlds)
    solver = None
    with ThreadPoolExecutor(max_workers=n, thread_name_prefix="simulation") as pool:
        while not stop.is_set():
            continuing = list(pool.map(Simulation.prepare_stop, worlds, [walk_first]*n))
            if stop.is_set():
                return
            if solver is None:
                solver = RecoveryOptimizer(worlds[0].device, n, target=worlds[0].rest)
            walkers = [world.walker for world in worlds]
            states = [w.rigid_state() for w in walkers]
            initial = tuple(np.concatenate(field, axis=1) for field in zip(*states, strict=True))
            previous = [w.previous_activations for w in walkers]
            plan = solver.solve(initial, previous=previous, has_previous=continuing,
                                iterations=iterations, stop=stop)
            list(pool.map(Simulation.recover, worlds, plan.activations.unbind(1)))
            walk_first = True


def run_workers(streams, gait, rest, iterations, stop, incoming, errors, *, walk_only, walk_first):
    """Keep the continuous walker independent of recovery compilation and backprop."""
    torch.set_num_threads(1)
    worlds = []
    try:
        for stream in streams:
            if stop.is_set():
                return
            worlds.append(Simulation(stream, gait, rest, stop, incoming))
        if walk_only:
            while not stop.is_set():
                worlds[0].walk()
        else:
            _recover_group(worlds, iterations, stop, walk_first=walk_first)
    except Exception:
        errors.put(format_exc())
        stop.set()
    finally:
        for world in worlds:
            world.device.wait_idle()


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
        self.ready: Queue[tuple[Tensor, Tensor]] = Queue(maxsize=2)
        self.counts: tuple[int, int] = (0, 0)  # total walk and rest frames received
        self.frames = [torch.empty(0, FRAME_SIZE) for _ in range(2)]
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
        initial, targets = [], []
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
            # Later teacher states must never become policy inputs.
            initial.append(self.frames[i][starts, :-MUSCLE_COUNT])
            indices = starts[:, None] + torch.arange(UNROLL)
            targets.append(self.frames[i][indices, -MUSCLE_COUNT:])
        order = torch.randperm(self.batch_size, generator=self.rng)
        return torch.cat(initial)[order], torch.cat(targets)[order].transpose(0, 1)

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

    def next_batch(self) -> tuple[Tensor, tuple[Tensor, ...], Tensor] | None:
        while not self.stop.is_set():
            try:
                initial, targets = self.ready.get(timeout=.1)
                obs, bodies = initial.split((N_OBS, _STATE_SIZE), dim=1)
                # Hotfish uses (body, batch, components) for every field.
                state = bodies.view(self.batch_size, -1, sum(_STATE_FIELDS)).transpose(0, 1)
                return obs, state.split(_STATE_FIELDS, dim=-1), targets
            except Empty:
                continue
        return None
