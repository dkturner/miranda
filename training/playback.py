"""Wall-clock playback of fixed-tick rigid-body poses."""
from collections import deque
from copy import deepcopy
import multiprocessing as mp
from queue import Empty, Full

import numpy as np
from scipy.spatial.transform import Rotation
import torch
from hotfish import direct

from .body import Body, DT, control_world
from .control import decision_target, step_controlled
from .learn import EVALUATION_LEANS, EVALUATION_NOISE_SEED, training_device


def interpolate_poses(first, second, fraction):
    """Linear translation and shortest-arc spherical interpolation of XYZW rotations."""
    if fraction <= 0:
        return first
    if fraction >= 1:
        return second
    start = Rotation.from_quat(first[:, 3:])
    delta = start.inv() * Rotation.from_quat(second[:, 3:])
    poses = np.empty_like(first)
    poses[:, :3] = first[:, :3] + fraction * (second[:, :3] - first[:, :3])
    poses[:, 3:] = (start * (delta ** fraction)).as_quat()
    return poses


class PosePlayback:
    reserve_ticks = round(.5 / DT)

    def __init__(self):
        self.poses = deque()
        self.tick = 0  # Timestamp of the first pose in the deque.
        self.origin = None
        self.finished = False

    def sample(self, now):
        if not self.poses:
            return None, 0.
        if self.origin is None:
            if len(self.poses) <= self.reserve_ticks and not self.finished:
                return self.poses[0], self.tick * DT
            self.origin = now - self.tick * DT
        elapsed = now - self.origin
        target = elapsed / DT
        while len(self.poses) > 1 and self.tick + 1 <= target:
            self.poses.popleft()
            self.tick += 1
        if len(self.poses) == 1:
            self.origin = None
            return self.poses[0], self.tick * DT
        return interpolate_poses(self.poses[0], self.poses[1], target - self.tick), elapsed


def _send(queue, stop, message):
    while not stop.is_set():
        try:
            queue.put(message, timeout=.1)
            return
        except Full:
            continue


@torch.no_grad()
def _record(queue, stop, bind, task, braced, backend, actor, interval, noise, zero_action, compile_control=True, full_layout=None, arm_release=None):
    try:
        device = direct.Device()
        place = training_device(device, backend)
        if place.type == "cpu":
            torch.set_num_threads(1)
        body = Body(bind, braced=braced)
        if full_layout is None:
            env = control_world(task, device, body, 1, place, compile_control=compile_control)
        else:
            from .full_env import FreeStanding
            env = FreeStanding(device, body, 1, full_layout, place, compile_control=compile_control)
            env.set_actions([task])
        env.reset(EVALUATION_LEANS[0])
        actor.to(place).eval()
        rng = torch.Generator(device=place).manual_seed(EVALUATION_NOISE_SEED)
        _send(queue, stop, [env.poses[0].cpu().numpy().copy()])
        chunk = []
        while not stop.is_set():
            if full_layout is not None:
                mean, _ = actor(env.observe())
                env.act(mean, noise, rng, relax_arms=arm_release.is_set())
            else:
                if env.ticks % interval == 0:
                    raw = actor(env.observe())
                    target = decision_target(env, torch.zeros_like(raw) if zero_action else raw)
                step_controlled(env, target, noise, rng)
            if not env.valid[0].item():
                _send(queue, stop, chunk)
                _send(queue, stop, "Invalid physics state · replay available")
                return
            chunk.append(env.poses[0].cpu().numpy().copy())
            if len(chunk) == 2:
                _send(queue, stop, chunk)
                chunk = []
    except Exception as error:
        _send(queue, stop, f"Replay stopped · {error}")
    finally:
        if stop.is_set():
            queue.cancel_join_thread()


class ReplayStream:
    """Stream poses from the physics process with half a second of lookahead."""
    def __init__(self, bind, task, braced, backend, actor, interval, noise, zero_action, compile_control=True, full_layout=None, *, relax_arms=False):
        self.playback = PosePlayback()
        self.prefix = []
        self.end_reason = None
        ctx = mp.get_context("spawn")
        self.messages = ctx.Queue(maxsize=1)
        self.stop = ctx.Event()
        self.arm_release = ctx.Event() if full_layout is not None else None
        if relax_arms:
            self.set_relax_arms(True)
        self.worker = ctx.Process(target=_record, name="Miranda replay", daemon=True,
                                  args=(self.messages, self.stop, bind, task, braced, backend,
                                        deepcopy(actor).cpu(), interval, noise, zero_action, compile_control, full_layout, self.arm_release))
        self.worker.start()

    def set_relax_arms(self, enabled):
        if enabled:
            self.arm_release.set()
        else:
            self.arm_release.clear()

    def rewind(self):
        # Reuse the frozen prefix while it still joins the unread part of the recording.
        p = self.playback
        if p.tick > len(self.prefix):
            return False
        p.poses.extendleft(reversed(self.prefix[:p.tick]))
        p.tick = 0
        p.origin = None
        return True

    def frame(self, now):
        p = self.playback
        while not p.finished and len(p.poses) <= p.reserve_ticks:
            try:
                item = self.messages.get_nowait()
            except Empty:
                if self.worker.exitcode is not None:
                    self.end_reason = "Replay worker stopped"
                    p.finished = True
                break
            if isinstance(item, str):
                self.end_reason = item
                p.finished = True
                break
            prefix_room = max(0, p.reserve_ticks + 1 - len(self.prefix))
            self.prefix.extend(item[:prefix_room])
            p.poses.extend(item)
        return p.sample(now)

    def close(self):
        self.stop.set()
        self.worker.join(timeout=.3)
        if self.worker.is_alive():
            self.worker.terminate()
            self.worker.join()
        self.messages.close()
