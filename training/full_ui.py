"""Train with the full-control HUD or attach it to an existing trainer."""
from collections import deque
import json
import multiprocessing as mp
import time

from filelock import FileLock, Timeout
import torch

from .full_checkpoint import read_student
from .full_env import WALK_SPEED
from .full_controls import FULL_ACTIONS, full_actions, live_settings
from .learn import write_setting
from .learn import (MAX_ENERGY_WEIGHT, MAX_NOISE_PERCENT, NOISE_STEP_PERCENT,
                    set_actuation_noise, set_energy_weight, set_run_duration)
from .preview import Readout


def running(directory, name=".trainer.lock"):
    try:
        with FileLock(directory / name, timeout=0):
            return False
    except Timeout:
        return True


def worker(args, stop):
    from .full_cli import train
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    with FileLock(args.run / ".trainer.lock", timeout=0):
        train(args, stop)


def launch(args):
    from .full_preview import preview
    args.run.mkdir(parents=True, exist_ok=True)
    best = args.run / "best.pt"
    latest = args.run / "latest.pt"
    child = None
    ctx = mp.get_context("spawn")
    stop = ctx.Event()
    attached = running(args.run)
    if not attached:
        if latest.exists() and not args.resume:
            args.checkpoint, args.resume = latest, True
            for key, value in read_student(latest)["settings"].items():
                setattr(args, key, value)
        child = ctx.Process(target=worker, args=(args, stop))
        child.start()
    elif args.action:
        write_setting(args.run / "full-actions.json", full_actions(args.action))
    try:
        # During the initial assessment the run has no best checkpoint yet.
        # An attaching viewer may have been launched without a seed checkpoint.
        while not best.exists() and not args.checkpoint.exists():
            if (child is not None and not child.is_alive()) or (attached and not running(args.run)):
                raise RuntimeError("Trainer exited before publishing its first checkpoint")
            time.sleep(.1)
        initial = best if best.exists() else args.checkpoint
        dashboard = Dashboard(args.run, args, child)
        args.checkpoint = initial
        # Let the checkpoint select the wrist landmarks even when attaching to another process.
        args.asset = None
        preview(args, dashboard)
    finally:
        if child is not None:
            stop.set()
            child.join()
            if child.exitcode:
                raise RuntimeError(f"Full-control trainer exited with code {child.exitcode}")


class Dashboard(Readout):
    full_control = True
    available_actions = FULL_ACTIONS
    impedance = True

    def __init__(self, directory, args, child=None):
        self.directory = directory
        self.best = directory / "best.pt"
        self.child = child
        self.request = directory / ".pause-requested"
        self.ack = directory / ".paused"
        self.defaults = dict(energy=args.energy, noise=args.noise, eval_ticks=args.eval_ticks)
        self.defaults["actions"] = full_actions(getattr(args, "action", None) or ["standing"])
        self.task = self.defaults["actions"][0]
        self.selected = self.defaults.copy()
        self.rows = deque(maxlen=100)
        self.offset = 0
        self.next_poll = 0.
        self.active = True
        self.controllable = False
        self.mode = "live"
        self.relax_arms = False
        self.evaluation = {}
        self.best_update = 0
        self.best_controls = {}
        self.best_stamp = None

    def refresh(self, now):
        if now < self.next_poll:
            return
        self.next_poll = now + .35
        self.active = running(self.directory)
        self.controllable = self.active and running(self.directory, ".hud.lock")
        if self.child is not None and self.child.exitcode:
            raise RuntimeError(f"Full-control trainer exited with code {self.child.exitcode}")
        history = self.directory / "history.jsonl"
        if history.exists():
            with history.open("rb") as stream:
                stream.seek(self.offset)
                for line in stream:
                    if not line.endswith(b"\n"):
                        break
                    row = json.loads(line)
                    if row["event"] == "start":
                        self.defaults.update(row["settings"])
                    elif row["event"] == "ppo":
                        while self.rows and self.rows[-1]["update"] >= row["update"]:
                            self.rows.pop()
                        self.rows.append(row)
                    self.offset += len(line)
        self.selected = live_settings(self.directory, self.defaults)
        if self.best.exists():
            info = self.best.stat()
            stamp = (info.st_ino, info.st_mtime_ns)
            if stamp != self.best_stamp:
                obj = read_student(self.best)
                self.evaluation = obj["evaluation"]
                self.best_controls = dict(actions=["standing"]) | obj.get("controls", obj["settings"])
                self.best_update = obj["update"]
                self.best_stamp = stamp

    def buttons(self, mode):
        label = "Relax preview arms · " + ("On" if self.relax_arms else "Off")
        buttons = (("relax_arms", label, (28, 220, 324, 250)),)
        if self.controllable:
            return buttons + super().buttons(mode)
        if not self.active:
            return buttons + (("replay", "Replay best", (28, 254, 324, 287)),)
        return buttons

    def input(self, window, surface, now):
        self.refresh(now)
        if self.active and self.request.exists():
            if not self.ack.exists():
                self.mode = "pausing"
            elif self.mode != "replay":
                self.mode = "paused"
        elif self.active:
            self.mode = "live"
        elif self.mode != "replay":
            self.mode = "paused"
        action = self.click(window, surface, self.mode)
        path = self.directory / "latest.pt"
        if action in FULL_ACTIONS and self.controllable:
            chosen = set(self.selected["actions"]) ^ {action}
            if chosen:
                write_setting(self.directory / "full-actions.json", full_actions(chosen))
                self.selected = live_settings(self.directory, self.defaults)
        elif action == "relax_arms":
            self.relax_arms = not self.relax_arms
        elif action == "pause":
            self.request.touch()
            self.mode = "pausing"
        elif action == "resume":
            self.request.unlink(missing_ok=True)
            self.mode = "live"
        elif action == "replay":
            self.mode = "replay"
        elif self.controllable and isinstance(action, int):
            set_run_duration(path, action)
        elif action in ("less", "more"):
            delta = .05 if action == "more" else -.05
            set_energy_weight(path, min(MAX_ENERGY_WEIGHT, max(0., round(self.selected["energy"] + delta, 2))))
        elif action in ("noise_less", "noise_more"):
            delta = NOISE_STEP_PERCENT if action == "noise_more" else -NOISE_STEP_PERCENT
            set_actuation_noise(path, min(MAX_NOISE_PERCENT, max(0., self.selected["noise"] + delta)))
        if action is not None:
            self.next_poll = 0.
        return action

    def display(self, elapsed, replay_reason=None):
        data = self.rows
        last = data[-1] if data else {}
        controls = self.selected
        ticks = controls["eval_ticks"]
        duration = ticks / 60
        if duration.is_integer():
            duration = int(duration)
        values = tuple(r.get("controls", self.defaults) for r in data)
        status = {"live": "Training", "paused": "Training paused", "pausing": "Pausing after this update",
                  "replay": replay_reason or "Replaying best"}[self.mode]
        if self.active and not self.controllable:
            status = "Monitoring earlier trainer"
        if not self.active and self.mode != "replay":
            status = "Trainer stopped"
        if self.evaluation and any(controls[k] != self.best_controls.get(k) for k in controls):
            status += " · reassessment queued"
        if self.task == "walking":
            status += f" · Target {WALK_SPEED:g} m/s"
        self.version = (
            self.best_update, self.evaluation.get("mean_seconds", 0.), round(elapsed, 1), status,
            self.mode, last.get("update", 0), tuple(1-r["reward_per_s"] for r in data),
            tuple(v["energy"] for v in values), controls["energy"], last.get("work_W"),
            tuple(v["noise"] for v in values), controls["noise"], None, last.get("hold_W"),
            -1, self.evaluation.get("mean_reward"), duration, self.duration_draft or duration,
            tuple(v["eval_ticks"]/60 for v in values), self.task, tuple(controls["actions"]), None, tuple(tuple(v.get("actions", ["standing"])) for v in values),
            self.relax_arms)
