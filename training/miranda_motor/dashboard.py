"""Start or attach to a trainer, and read its atomically published progress."""
import json
import math
import os
import subprocess
import sys
from collections import deque
from pathlib import Path

import psutil
from filelock import FileLock, Timeout

HERE = Path(__file__).resolve().parents[1]
REFRESH_SECONDS = 30.


def writer_active(run):
    try:
        with FileLock(run / ".trainer.lock", timeout=0):
            pass
    except Timeout:
        return True
    # Trainers started before the per-run lock was introduced can still be
    # running during an upgrade. Resolve their --run relative to their own cwd.
    for proc in psutil.process_iter(["name", "cmdline"]):
        argv = proc.info["cmdline"] or []
        if "python" not in (proc.info["name"] or "").lower() or "-m" not in argv:
            continue
        args = argv[argv.index("-m") + 1:]
        if (len(args) < 2 or args[0] not in ("miranda_motor", "training", "training.miranda_motor")
                or args[1] not in ("train", "tune")):
            continue
        for i, arg in enumerate(args):
            path = arg[6:] if arg.startswith("--run=") else (
                args[i+1] if arg == "--run" and i+1 < len(args) else None)
            if path is not None:
                try:
                    if (Path(proc.cwd()) / path).resolve() == run:
                        return True
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass
    return False


def start_worker(run, data, backend):
    mode = data.get("course", {}).get("mode", "base")
    command = [sys.executable, "-m", "training", "train" if mode == "base" else "tune",
               "--run", str(run), "--backend", backend, "--until-complete"]
    if mode == "full":
        command.append("--full")
    if (run / "latest.pt").is_file():
        command.append("--resume")
    else:
        command.extend(("--from", str(HERE / "initial.pt")))
    detach = ({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS}
              if os.name == "nt" else {"start_new_session": True})
    with (run / "trainer.log").open("ab") as log:
        child = subprocess.Popen(command, cwd=HERE.parent, stdin=subprocess.DEVNULL,
                                 stdout=log, stderr=subprocess.STDOUT, **detach)
    print(f"Background trainer PID {child.pid}. Log: {run / 'trainer.log'}", flush=True)
    return child


def watch(args):
    from .preview import preview
    from .course import NAMES
    run = Path(args.run).resolve()
    run.mkdir(parents=True, exist_ok=True)
    checkpoint = run / "latest.pt"
    seed_actor = checkpoint if checkpoint.exists() else HERE / "initial.pt"

    def background(data):
        if data.get("course"):
            from .course import Course
            course = Course()
            course.__dict__.update(data["course"])
            if course.complete:
                return None
        if writer_active(run):
            print(f"Attached to trainer for {run}", flush=True)
            return None
        return start_worker(run, data, args.backend)

    preview(seed_actor, args.asset, None if args.skill is None else NAMES.index(args.skill),
            args.level, args.seed, watch_run=run, background=background)


class LossHistory:
    def __init__(self, run):
        self.path = run / "train.jsonl"
        self.offset = 0
        self.identity = None
        self.points = deque(maxlen=120)
        self.metric = None

    def poll(self):
        try:
            stream = self.path.open("rb")
        except FileNotFoundError:
            return
        with stream:
            stat = os.fstat(stream.fileno())
            identity = (stat.st_dev, stat.st_ino)
            if identity != self.identity or stat.st_size < self.offset:
                self.offset = 0
                self.points.clear()
                self.metric = None
                self.identity = identity
            stream.seek(self.offset)
            for line in stream:
                if not line.endswith(b"\n"):
                    break
                self.offset += len(line)
                try:
                    row = json.loads(line)
                except (ValueError, UnicodeError):
                    continue
                metric = "loss" if "loss" in row else "value_mse"
                if metric not in row or not math.isfinite(row[metric]):
                    continue
                if metric != self.metric:
                    self.points.clear()
                    self.metric = metric
                while self.points and self.points[-1]["step"] >= row["update"]:
                    self.points.pop()
                self.points.append(dict(step=row["update"], value=row[metric]))

    def bindings(self, label):
        name = "Critic loss (MSE)" if self.metric == "value_mse" else "PPO loss"
        value = f"{name}   {self.points[-1]['value']:.4g}" if self.points else "Waiting for training loss"
        return dict(snapshot=label, metric=value, history=list(self.points))
