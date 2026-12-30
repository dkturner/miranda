"""Train Miranda on increasingly long IK walk segments and replay her in Hotfish."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from math import degrees
from pathlib import Path
from time import monotonic

import torch
from filelock import FileLock, Timeout
from hotfish import direct

from .gait_training import DEFAULT_RUN, Trainer
from .ik import WalkPlan, WalkWorld
from .marker_clips import Landmarks
from .muscle import DT
from .preview import View
from .recurrent import GaitPolicy
from .tasks import WALK


class Replay:
    """Each trial owns its physics, feedback, and a fixed copy of the policy."""

    def __init__(self, world, plan, trainer):
        self.world, self.plan, self.trainer = world, plan, trainer
        self.policy = None if trainer is None else GaitPolicy(world.rig, plan.ticks).to(world.place).eval()
        self.start = torch.zeros(1, dtype=torch.long, device=world.place)
        self.limbs = [i for i, (name, _, _) in enumerate(world.rig.joints) if name.endswith((".L", ".R"))]
        self.reset()

    def reset(self):
        self.tick = 0
        self.memory = None
        self.previous = self.plan.previous[:1]
        self.reading = self.world.begin(self.plan, self.start)
        self.origin = self.world.poses[0, 0, 1].item()
        self.margins = torch.full_like(self.world.pairs.lo, float("inf"))
        self.fell = False
        self.error = 0.
        if self.policy is not None:
            snapshot = self.trainer.latest
            self.policy.load_state_dict(snapshot.weights)
            self.label = f"Policy {snapshot.update}"
        else:
            self.label = "IK teacher"

    @torch.no_grad()
    def step(self):
        target = self.world.teacher_command(self.plan, self.start + self.tick)
        if self.policy is None:
            action = target
        else:
            action, self.memory = self.policy(self.reading, self.tick, self.previous, self.memory)
        self.error += (action - target).square().mean().item()
        self.reading = self.world.advance(action)
        self.previous = action
        self.tick += 1
        self.fell = self.world.fallen().item()
        if self.policy is None:
            self.world.task.update_foot_contacts(self.world.state)
            q = self.world.joint[0, :, 0]
            limits = self.world.pairs
            self.margins = torch.minimum(self.margins, torch.minimum(q - limits.lo, limits.hi - q))
        return self.fell or self.tick == self.plan.ticks

    def status(self):
        outcome = "Fell" if self.fell else ("Finished" if self.tick == self.plan.ticks else "Walking")
        distance = self.origin - self.world.poses[0, 0, 1].item()
        if self.policy is None:
            metric = f"Landings {int(self.world.task.step_count.item())}"
        else:
            metric = f"Live MSE {self.error/max(self.tick, 1):.6f}"
        status = dict(replay=f"{self.label}   ·   {self.tick}/{self.plan.ticks} ticks   ·   {outcome}",
                      travel=f"Forward {distance:.2f} m   ·   {metric}")
        if self.policy is None and self.tick:
            nearest = self.margins.argmin().item()
            name = self.world.rig.joints[nearest][0].replace("_", " ")
            status["loss"] = f"Min. limb margin {degrees(self.margins[self.limbs].amin().item()):.2f}°"
            status["progress"] = f"Closest limit   ·   {name}   {degrees(self.margins[nearest].item()):.2f}°"
        return status


def chart(trainer):
    if trainer is None:
        return dict(stage="IK teacher", loss="Training off", progress="Balance feedback active", history=[])
    s = trainer.latest
    stage = s.stage
    mode = "Hotfish" if stage.physical else "IK sensors"
    count = f"{s.progress}/{stage.updates}" if stage.updates else str(s.progress)
    losses = s.losses[-s.progress:] if s.progress else ()
    return dict(stage=f"{mode}   ·   {stage.length} ticks   ·   Update {s.update}",
                loss=f"Command MSE   {losses[-1][1]:.7f}" if losses else "Preparing segment…",
                history=[dict(step=k, value=v) for k, v in losses],
                progress=f"Stage updates {count}   ·   {trainer.world.n} lanes")


def show(window, asset, replay, worker, updates):
    trainer = replay.trainer
    rig = replay.world.rig
    sites = Landmarks(rig)
    motion = replay.plan.motion
    targets = sites.forward(rig, motion.angles, motion.positions[:, 0] - rig.centers[0])
    view = View(window, asset, rig, WALK, sites=sites, chart_file="recurrent.xml")
    bindings = dict(showTargets=False)
    paused = False
    restart = None
    deadline = monotonic()
    while not window.should_close():
        if worker is not None and worker.done():
            worker.result()
            if updates is not None:
                break
        window.poll_events()
        now = monotonic()
        for event in window.input_events():
            key = event.data
            if not isinstance(key, direct.KeyEvent) or key.action != direct.KeyAction.PRESS:
                continue
            if key.key == direct.Key.ESCAPE:
                return
            if key.key == direct.Key.SPACE:
                paused = not paused
                deadline = now
            if key.key == direct.Key.R:
                restart = now
            if key.key == direct.Key.V:
                view.side = not view.side
            if key.key == direct.Key.B:
                view.boxes = not view.boxes
            if key.key == direct.Key.HOME:
                view.camera.preset = None
        if restart is not None and now >= restart and not paused:
            replay.reset()
            restart = view.focus = None
            deadline = now
        if not paused and restart is None and now >= deadline:
            if replay.step():
                restart = monotonic() + .6
            deadline = max(deadline + DT, now)
        bindings.update(chart(trainer), **replay.status())
        view.draw(replay.world.poses[0].cpu().numpy(), bindings, targets=lambda: targets[replay.tick])


def run(args):
    torch.set_num_threads(1)
    device = direct.Device()
    window = None
    try:
        world = WalkWorld(device, args.batch_size if not (args.ik or args.evaluate) else 1,
                          backend=args.backend, noise=0.)
        print("Solving Miranda's IK walk and muscle recruitment…", flush=True)
        plan = WalkPlan(world.rig, world.place)
        trainer = None if args.ik else Trainer(world, plan, args.run, seed=args.seed,
            fit_steps=args.fit_steps, physical_steps=args.physical_steps, learning_rate=args.lr)
        if args.headless or args.evaluate:
            if trainer is not None and not args.evaluate:
                trainer.train(args.updates)
            else:
                replay = Replay(world, plan, trainer)
                while not replay.step():
                    pass
                print(*replay.status().values())
            return

        window = direct.Window(title="Miranda  |  Recurrent walk   ·   Space pause   R restart   V view   B boxes",
                               width=1024, height=768)
        preview = WalkWorld(window, 1, backend=args.backend, noise=0.)
        replay = Replay(preview, plan, trainer)
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="miranda") as pool:
            worker = pool.submit(trainer.train, args.updates) if trainer else None
            try:
                show(window, args.asset, replay, worker, args.updates)
            finally:
                if trainer:
                    trainer.stop.set()
                    worker.result()
    finally:
        if window is not None:
            window.wait_idle()
        device.wait_idle()


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        epilog="Use --simple for the simple walker or --shared for the eight-skill PPO dashboard.",
    )
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN, help="Checkpoint directory, resumed automatically")
    parser.add_argument("--headless", action="store_true", help="Run without the live preview")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--ik", action="store_true", help="Replay the solved commands without training")
    mode.add_argument("--evaluate", action="store_true", help="Score a saved policy in Hotfish without training")
    parser.add_argument("--backend", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--updates", type=int, help="Additional updates, otherwise continue until stopped")
    parser.add_argument("--fit-steps", type=int, default=250, help="Updates per recorded IK stage")
    parser.add_argument("--physical-steps", type=int, default=32, help="Updates per intermediate physical stage")
    parser.add_argument("--batch-size", type=int, default=16, help="Simultaneous gait segments")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--lr", type=float, default=.0005, help="Initial Adam rate for a new run")
    parser.add_argument("--asset", type=Path, default=Path(__file__).resolve().parents[2]/"app/assets/miranda.blend")
    args = parser.parse_args(argv)
    if min(args.batch_size, args.fit_steps, args.physical_steps) < 1 or args.seed < 0 or not 0 < args.lr < float("inf"):
        parser.error("Use positive stage lengths, batch size and learning rate, and a nonnegative seed")
    if args.updates is not None and (args.updates < 1 or args.ik or args.evaluate):
        parser.error("--updates requires training and a positive count")
    if args.evaluate and not (args.run / "latest.pt").is_file():
        parser.error(f"No Miranda checkpoint in {args.run}")
    if not (args.ik or args.evaluate):
        args.run.mkdir(parents=True, exist_ok=True)
        try:
            with FileLock(args.run / ".trainer.lock", timeout=0):
                run(args)
        except Timeout:
            parser.error(f"Another trainer owns {args.run}")
    else:
        run(args)
