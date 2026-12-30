"""Start or attach to a trainer, and read its atomically published progress."""
import json
import math
import os
import subprocess
import sys
from contextlib import contextmanager
from collections import deque
from pathlib import Path

import psutil
from filelock import FileLock, Timeout

HERE = Path(__file__).resolve().parents[1]
REFRESH_SECONDS = 30.


def writer_locked(run):
    try:
        with FileLock(run / ".trainer.lock", timeout=0):
            pass
    except Timeout:
        return True
    return False


def find_trainer(run):
    # Trainers started before the per-run lock was introduced can still be
    # running during an upgrade. Resolve their --run relative to their own cwd.
    for proc in psutil.process_iter(["name"]):
        if "python" not in (proc.info["name"] or "").lower():
            continue
        try:
            argv = proc.cmdline()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
        if "-m" not in argv:
            continue
        args = argv[argv.index("-m") + 1:]
        if (len(args) < 2 or args[0] not in ("miranda_motor", "training", "training.miranda_motor")
                or args[1] not in ("train", "tune", "walk", "imitate")):
            continue
        if not any(arg == "--run" or arg.startswith("--run=") for arg in args):
            if args[1] in ("train", "walk") and (HERE / "runs/markers-energy").resolve() == run:
                return proc
            if args[1] == "imitate" and (HERE / "runs/imitate-walk").resolve() == run:
                return proc
        for i, arg in enumerate(args):
            path = arg[6:] if arg.startswith("--run=") else (
                args[i+1] if arg == "--run" and i+1 < len(args) else None)
            if path is not None:
                try:
                    if (Path(proc.cwd()) / path).resolve() == run:
                        return proc
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass
    return None


def start_worker(run, mode, backend, *, seed=713):
    task = {"walking": "walk", "imitate": "imitate", "base": "train", "markers": "train"}.get(mode, "tune")
    module = "training.miranda_motor" if task == "imitate" else "training"
    command = [sys.executable, "-m", module, task, "--run", str(run), "--backend", backend]
    if task != "walk":
        command.append("--until-complete")
        if mode == "full":
            command.append("--full")
        if (run / "latest.pt").is_file():
            command.append("--resume")
        elif task == "imitate":
            command.extend(["--seed", str(seed)])
    detach = ({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS}
              if os.name == "nt" else {"start_new_session": True})
    with (run / "trainer.log").open("ab") as log:
        child = subprocess.Popen(command, cwd=HERE.parent, stdin=subprocess.DEVNULL,
                                 stdout=log, stderr=subprocess.STDOUT, **detach)
    print(f"Background trainer PID {child.pid}. Log: {run / 'trainer.log'}", flush=True)
    return child


CONTROL_DIR = ".trainer-control"


def session_path(run, proc):
    # A request addressed to a previous process cannot stop its replacement.
    return run / CONTROL_DIR / f"{proc.pid}-{round(proc.create_time() * 1_000_000)}"


@contextmanager
def trainer_session(run):
    session = session_path(run, psutil.Process())
    session.parent.mkdir(exist_ok=True)
    session.touch(exist_ok=False)
    stop = session.with_suffix(".stop")
    try:
        yield stop
    finally:
        session.unlink(missing_ok=True)
        stop.unlink(missing_ok=True)


class TrainingService:
    def __init__(self, run, backend="auto", *, walking=False, imitation=False, seed=713):
        self.run = run.resolve()
        self.backend = backend
        self.child = None
        self.process = None
        self.stopping = None
        self.error = None
        self.checkpoint_stamp = None
        self.mode = "walking" if walking else "imitate" if imitation else "base"
        self.seed = seed
        self.complete = False
        self.status = "Stopped"

    def _read_course(self):
        if self.mode == "walking":
            return
        from .course import course_for
        from .imitate import KIND, STAGES
        latest = self.run / "latest.pt"
        if latest.is_file():
            stat = latest.stat()
            stamp = (stat.st_ino, stat.st_mtime_ns, stat.st_size)
            if stamp != self.checkpoint_stamp:
                data = checkpoint_metadata(latest)
                if data.get("kind") == KIND:
                    self.mode, self.complete = "imitate", data["stage"] >= len(STAGES)
                else:
                    state = data["course"]
                    course = course_for(state["mode"])
                    course.restore(state)
                    self.mode, self.complete = course.mode, course.complete
                self.checkpoint_stamp = stamp
        else:
            self.complete, self.checkpoint_stamp = False, None

    def refresh(self):
        if self.child is not None and (code := self.child.poll()) is not None:
            if code not in (0, 75) and self.stopping is None:
                self.error = f"Trainer exited ({code}) · see trainer.log"
            self.child = None
        try:
            if self.process is None or not self.process.is_running() or self.process.status() == psutil.STATUS_ZOMBIE:
                self.process = find_trainer(self.run)
            if self.process is not None:
                argv = self.process.cmdline()
                if "-m" in argv and len(argv) > argv.index("-m") + 2:
                    task = argv[argv.index("-m") + 2]
                    if task == "walk" and self.mode != "walking":
                        self.status = "Walking trainer is using this run"
                        return
                    if task == "imitate" and self.mode != "imitate":
                        self.status = "Imitation trainer is using this run"
                        return
                    if task in ("train", "tune") and self.mode in ("walking", "imitate"):
                        self.status = "Shared trainer is using this run"
                        return
                session = session_path(self.run, self.process)
                if self.process == self.stopping or session.with_suffix(".stop").exists():
                    self.status = "Stopping..."
                elif session.is_file():
                    self.status = "Running"
                elif self.child is not None:
                    self.status = "Starting..."
                else:
                    self.status = "Running"
                return
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            self.process = None
        if self.child is not None or writer_locked(self.run):
            self.status = "Starting..."
            return
        self.stopping = None
        self._read_course()
        complete = "Walk complete" if self.mode == "imitate" else "Curriculum complete"
        self.status = complete if self.complete else self.error or "Stopped"

    @property
    def can_start(self):
        return self.status == "Stopped" or (self.error is not None and self.status == self.error)

    def start(self):
        self.refresh()
        if self.can_start:
            try:
                options = dict(seed=self.seed) if self.mode == "imitate" else {}
                self.child = start_worker(self.run, self.mode, self.backend, **options)
                self.error = None
                self.status = "Starting..."
            except OSError as err:
                self.status = self.error = f"Start failed · {err.strerror}"

    def stop(self):
        self.refresh()
        if self.status != "Running":
            return
        proc = self.process
        try:
            session = session_path(self.run, proc)
            if session.is_file():
                session.rename(session.with_suffix(".stop"))
            elif find_trainer(self.run) == proc:
                # Pre-control trainers can resume from their last completed update.
                proc.terminate()
            else:
                return
            self.stopping = proc
            self.status = "Stopping..."
        except (psutil.NoSuchProcess, FileNotFoundError):
            self.refresh()
        except (psutil.AccessDenied, PermissionError):
            self.error = "Permission denied stopping trainer"
            print(self.error, file=sys.stderr, flush=True)


def checkpoint_metadata(path):
    # Inspect the run type without allocating the actor and optimizer tensors.
    import torch
    return torch.load(path, map_location="meta", weights_only=True, mmap=True)


def watch(args):
    from .preview import preview
    from .course import NAMES
    from .imitate import KIND
    run = Path(args.run).resolve()
    run.mkdir(parents=True, exist_ok=True)
    latest = run / "latest.pt"
    imitation = not args.shared
    if latest.is_file():
        imitation = checkpoint_metadata(latest).get("kind") == KIND
    checkpoint = run / "best.pt" if imitation else latest
    preview(checkpoint, args.asset, NAMES.index(args.skill) if args.skill is not None else None,
            args.level, args.seed, watch_run=run, backend=args.backend, imitation=imitation)


class LossHistory:
    def __init__(self, run):
        self.path = run / "train.jsonl"
        self.offset = 0
        self.identity = None
        self.points = deque(maxlen=120)
        self.metric = None
        self.validation = {}
        self.imitation = None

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
                self.imitation = None
                self.validation.clear()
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
                if row.get("phase") == "marker_pretrain":
                    self.validation.clear()
                elif isinstance(row.get("validation"), list):
                    self.validation = {
                        (result["skill"], result["level"]): (row["update"], result)
                        for result in row["validation"] if "marker_error_m" in result
                    }
                if row.get("actor_steps") == 0:
                    continue
                metric = "marker_rmse_m" if row.get("phase") == "marker_pretrain" else (
                    "loss" if "loss" in row else "value_mse")
                if "trajectory_check_m" in row:
                    metric = "trajectory_check_m"
                if "avbd_after" in row and "predicted_after_m" in row:
                    # Longer prefixes score different motion. Keep the graph
                    # comparable when a physical milestone is reached.
                    if not self.imitation or self.imitation["horizon"] != row["horizon"]:
                        self.points.clear()
                    self.imitation = row
                    metric = "avbd_rms_m"
                    row[metric] = row["avbd_after"]["rms_m"]
                # Older journals averaged the actor over critic-only steps too.
                # Only the separately recorded supervision mean is comparable.
                if metric == "loss" and "supervised_updates" in row and "actor_loss" not in row:
                    metric = "supervised_loss"
                if metric not in row or not math.isfinite(row[metric]):
                    continue
                value = row[metric]
                if metric == "loss" and "supervised_loss" in row:
                    metric = "combined_loss"
                if metric != self.metric:
                    self.points.clear()
                    self.metric = metric
                while self.points and self.points[-1]["step"] >= row["update"]:
                    self.points.pop()
                self.points.append(dict(step=row["update"], value=value))

    def bindings(self, label, skill=None, level=None):
        from .course import NAMES

        name = {"marker_rmse_m": "Pretraining marker RMS (m)",
                "avbd_rms_m": "AVBD RMS (m)",
                "trajectory_check_m": "Trajectory RMS (m)",
                "supervised_loss": "Gait supervision",
                "combined_loss": "PPO + supervision",
                "value_mse": "Critic loss (MSE)"}.get(self.metric, "PPO loss")
        value = f"{name}   {self.points[-1]['value']:.4g}" if self.points else "Waiting for training loss"
        rates = {}
        for action in NAMES:
            check = self.validation.get((action, level))
            rates[action + "Rate"] = f"{100 * check[1]['success']:.4g}%" if check else "—"
        validation = ""
        if (skill, level) in self.validation:
            step, result = self.validation[skill, level]
            validation = (f"Eval {step}  ·  {rates[skill + 'Rate']} passed  ·  "
                          f"{100 * result['marker_error_m']:.1f} cm mean")
        elif skill is not None and any(d == level for _, d in self.validation):
            validation = f"Validation success  ·  Level {level:g}"
        progress = trial = ""
        if self.imitation:
            row = self.imitation
            actual = row["avbd_after"]
            progress = f"Update {row['update']}  ·  Predicted {100*row['predicted_after_m']:.2f} cm"
            if row.get("rejected"):
                progress = f"Update {row['update']}  ·  Rejected trial"
            elif row.get("method") == "swing":
                progress = f"Update {row['update']}  ·  Swing improved"
            trial = f"Left load {actual['left_share']:.0%}  ·  Landings {actual['steps']}"
            if row.get("window_ticks"):
                status = "Rejected trial" if row.get("rejected") else "Accepted"
                progress = f"Update {row['update']}  ·  {status}"
                trial = f"Tick {actual['ticks']}  ·  Landings {actual['steps']}"
            if actual["fell"]:
                trial += "  ·  Fell"
        return dict(snapshot=label, metric=value, history=list(self.points),
                    imitationProgress=progress, imitationTrial=trial,
                    showValidation=bool(validation), validationText=validation, **rates)
