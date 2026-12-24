"""Bootstrap a full-musculature standing policy and train it independently."""

import argparse
import json
import math
import time
from pathlib import Path

import torch

from .full_checkpoint import load_policy, new_student, read_student, save
from .full_controls import FULL_ACTIONS, full_actions, live_settings
from .full_eval import evaluate, validation_starts
from .full_policy import FullPolicy, imitate
from .full_rig import make_rig
from .learn import training_device, write_setting


def log(event, **items):
    print(json.dumps({"event": event, **items}, allow_nan=False), flush=True)


REFERENCE_STUDENT = Path(__file__).resolve().parent / "benchmarks/full-v1/student.pt"
TEACHER = Path("training/runs/impedance-v1/cohort.pt")
LOCAL_STUDENT = Path("training/runs/clone-v1/student.pt")
RUN_DIR = Path("training/runs/full-v1")


def hardware(layout, args, braced):
    device, body = make_rig(layout, braced=braced, asset=args.asset)
    place = training_device(device, args.backend)
    log("device", adapter=device.adapter.name, tensors=str(place), asset=args.asset)
    return device, body, place


def check_asset(obj, args):
    previous = obj.get("settings", obj.get("imitation", {})).get("asset")
    if args.asset is None:
        args.asset = bool(previous)
    if previous is not None and args.asset != previous:
        log("warning", message="Wrist landmarks differ from fitting. Hand observations may shift.")


def clone(args):
    from .bootstrap import Demonstrator, collect

    if args.output.exists():
        raise FileExistsError(f"Select a fresh student path: {args.output}")
    src = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    device, body, place = hardware(src["layout"], args, True)
    try:
        env = Demonstrator(device, body, args.lanes, src, place)
        layout = env.student_layout(src)

        def dataset(tag, seed, ticks):
            pieces = []
            for cold in (False, True):

                def progress(t, falls, cold=cold):
                    log("demonstrations", split=tag, cold=cold, ticks=t, falls=falls)

                length = args.cold_ticks if tag == "train" and cold and args.cold_ticks else ticks
                x, y, _ = collect(env, length, seed + int(cold), cold, args.pushes, progress)
                pieces.append((x, y))
            return tuple(torch.cat(p) for p in zip(*pieces))

        train = dataset("train", args.seed, args.ticks)
        valid = dataset("held_out", args.seed + 2, args.validation_ticks)
        model = FullPolicy().to(place)
        report = imitate(model, train, valid, args.epochs, args.minibatch, args.seed)
        report.update(
            origin_generation=src.get("best_generation"),
            seed=args.seed,
            asset=args.asset,
            pushes_requested=args.pushes,
            lanes=args.lanes,
            epochs=args.epochs,
            training_ticks_per_condition=[args.ticks, args.cold_ticks or args.ticks],
            validation_ticks_per_condition=[args.validation_ticks] * 2,
            target="mean_applied_180hz",
        )
        save(new_student(model, layout, report), args.output)
        log("cloned", path=str(args.output), **report)
    finally:
        device.wait_idle()


def test(args):
    if args.teacher and args.action == "walking":
        raise ValueError("The bootstrap teacher supports standing only")
    if args.teacher:
        from .bootstrap import Demonstrator

        obj = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        if args.asset is None:
            args.asset = True
    else:
        from .full_env import FreeStanding

        obj = read_student(args.checkpoint)
        check_asset(obj, args)
    device, body, place = hardware(obj["layout"], args, args.teacher)
    try:
        if args.teacher:
            env = Demonstrator(device, body, args.lanes, obj, place)
            model = None
        else:
            env = FreeStanding(device, body, args.lanes, obj["layout"], place, compile_control=args.compile_control)
            model = load_policy(obj, place)
        actions = [args.action] if args.action else obj.get("controls", {}).get("actions", ["standing"])
        for action in actions:
            if not args.teacher:
                env.set_actions([action])
            results = evaluate(env, model, validation_starts(args.lanes, args.seed), args.ticks,
                               args.noise, args.seed, args.pushes, cold_teacher=args.cold_teacher)
            log("teacher" if args.teacher else "student", action=action, **results)
    finally:
        device.wait_idle()


def train(args, stop=None):
    from filelock import FileLock
    with FileLock(args.run / ".hud.lock", timeout=0):
        _train(args, stop)


def _train(args, stop):
    from .full_env import FreeStanding
    from .full_ppo import Rollout

    obj = read_student(args.checkpoint)
    check_asset(obj, args)
    layout = obj["layout"]
    device, body, place = hardware(layout, args, False)
    try:
        args.run.mkdir(exist_ok=True, parents=True)
        latest, best, history = (args.run / f for f in ("latest.pt", "best.pt", "history.jsonl"))
        if not args.resume and any(p.exists() for p in (latest, best, history)):
            raise FileExistsError(
                "Use an empty run directory or --resume with that run's latest.pt"
            )
        if args.resume and (
            args.checkpoint.resolve() != latest.resolve() or "optimizer" not in obj
        ):
            raise ValueError("Resume requires this run's latest.pt checkpoint")
        settings = {
            "lanes": args.lanes,
            "steps": args.steps,
            "energy": args.energy,
            "noise": args.noise,
            "pushes": args.pushes,
            "seed": args.seed,
            "asset": args.asset,
            "backend": place.type,
            "eval_lanes": args.eval_lanes,
            "eval_ticks": args.eval_ticks,
            "actor_lr": args.actor_lr,
            "critic_lr": args.critic_lr,
            "epochs": args.epochs,
            "minibatch": args.minibatch,
        }
        if args.resume and obj["settings"] != settings:
            raise ValueError(f"Resume settings changed. Expected {obj['settings']}")
        model = load_policy(obj, place)
        optimizer = model.optimizer(args.actor_lr, args.critic_lr)
        env = FreeStanding(device, body, args.lanes, layout, place, compile_control=args.compile_control)
        env.stance.pushes.enabled = args.pushes
        run = Rollout(env, args.seed, args.noise, args.energy, args.pushes)
        step = 0
        best_score = None
        if args.resume:
            optimizer.load_state_dict(obj["optimizer"])
            run.load_state_dict(obj["rng"])
            step = obj["update"]
            best_score = obj["best_score"]
        env.reset(validation_starts(args.lanes, args.seed + step + 1000))
        validator = FreeStanding(device, body, args.eval_lanes, layout, place, compile_control=args.compile_control)
        eval_seed = args.seed + 500000
        starts = validation_starts(args.eval_lanes, eval_seed)

        def record(event, **metrics):
            row = dict(event=event, update=step, **metrics)
            text = json.dumps(row, allow_nan=False)
            with history.open("a", encoding="utf-8") as f:
                print(text, file=f)
            print(text, flush=True)

        effective = {k: settings[k] for k in ("energy", "noise", "eval_ticks")}
        if args.resume:
            effective.update(obj.get("controls", {}))

        effective.setdefault("actions", obj.get("controls", {}).get("actions", ["standing"]))
        defaults = dict(settings, actions=effective["actions"])
        if args.action:
            defaults["actions"] = full_actions(args.action)
            write_setting(args.run / "full-actions.json", defaults["actions"])

        def weights():
            return {
                "format": obj["format"],
                "phase": "ppo",
                "update": step,
                "layout": layout,
                "model": model.state_dict(),
                "imitation": obj["imitation"],
                "settings": settings,
                "controls": effective.copy(),
            }

        def assess(*, rescore=False):
            nonlocal best_score
            incumbent = read_student(best) if rescore else None
            actor = load_policy(incumbent, place) if rescore else model
            results = {}
            for action in effective["actions"]:
                validator.set_actions([action])
                results[action] = evaluate(validator, actor, starts, effective["eval_ticks"], effective["noise"],
                                           eval_seed, args.pushes)
            metrics = dict(next(iter(results.values())))
            if len(results) > 1:
                # Give each task equal weight even if training has an odd number of lanes.
                metrics = {key: sum(row[key] for row in results.values()) / len(results)
                           for key in ("mean_seconds", "mean_reward", "survivor_energy_j", "arm_active_w")}
                metrics["survivors"] = sum(row["survivors"] for row in results.values())
            metrics["by_action"] = results
            # Survival first. Reward includes balance, height and slip. Never rank
            # early falls as efficient. Compare energy over complete episodes.
            score = (
                metrics["survivors"],
                round(metrics["mean_seconds"], 3),
                metrics["mean_reward"] - effective["energy"] * metrics["survivor_energy_j"] / 1000.0,
            )
            if "walking" in results:
                walk = results["walking"]
                completions = walk["walk_completions"]
                tracking = walk["walk_tracking_fraction"]
                if "standing" in results:
                    stand = results["standing"]
                    completions += stand["survivors"]
                    tracking += stand["mean_seconds"] / (effective["eval_ticks"] / 60)
                score = (completions, round(tracking, 3), *score)
            promoted = best_score is None or score > best_score
            if rescore or promoted:
                best_score = score
                champion = incumbent if rescore else weights()
                champion.update(evaluation=metrics, controls=effective.copy())
                save(champion, best)
            record("assessment", promoted=promoted and not rescore, rescore=rescore, **metrics)

        record("start", settings=dict(defaults, actions=live_settings(args.run, defaults)["actions"]), resume=args.resume)

        def snapshot():
            save(
                dict(
                    **weights(),
                    optimizer=optimizer.state_dict(),
                    rng=run.state_dict(),
                    best_score=best_score,
                ),
                latest,
            )

        paused = args.run / ".paused"
        requested = args.run / ".pause-requested"
        paused.unlink(missing_ok=True)
        if not args.resume:
            effective.update(live_settings(args.run, defaults))
            assess()
            snapshot()
        assignment = (("standing",), 0)
        target = step + args.updates
        while step < target:
            # Apply settings between on-policy blocks. Re-evaluate the incumbent before
            # comparing a candidate collected under a different assessment protocol.
            selected = live_settings(args.run, defaults)
            if selected != effective:
                effective.update(selected)
                assess(rescore=True)
                snapshot()
            if stop is not None and stop.is_set():
                snapshot()
                break
            if requested.exists():
                if not paused.exists():
                    snapshot()
                    paused.touch()
                time.sleep(.2)
                continue
            paused.unlink(missing_ok=True)
            actions = effective["actions"]
            offset = step % len(actions) if args.lanes < len(actions) else 0
            task_assignment = (tuple(actions), offset)
            if task_assignment != assignment:
                env.set_actions(actions, offset)
                env.reset(validation_starts(args.lanes, args.seed + step + 1000))
                run.arms.remaining.zero_()
                assignment = task_assignment
            run.noise, run.energy_weight = effective["noise"], effective["energy"]
            metrics = run.update(model, optimizer, args.steps, args.epochs, args.minibatch)
            step += 1
            record("ppo", controls=effective.copy(), **metrics)
            if step % args.assess_every == 0 or step == target:
                assess()
            if step % args.save_every == 0 or step % args.assess_every == 0 or step == target:
                snapshot()
    finally:
        (args.run / ".paused").unlink(missing_ok=True)
        (args.run / ".pause-requested").unlink(missing_ok=True)
        device.wait_idle()


def add_commands(root):
    from .full_preview import preview
    sub = root.add_subparsers(dest="command", title="Full-musculature training")
    for name, func, help_text in (
        ("bootstrap", clone, "imitate a layout-8 champion to initialize all muscle pairs"),
        ("full", train, "train or resume autonomous PPO on all muscle pairs"),
        ("evaluate", test, "evaluate a student or explicitly compare the teacher"),
        ("preview", preview, "watch a saved full-control policy in the 3D view"),
    ):
        p = sub.add_parser(name, help=help_text)
        p.set_defaults(func=func)
        p.add_argument("checkpoint", type=Path, nargs="?" if name in ("bootstrap","full") else None,
                       help="source checkpoint")
        p.add_argument("--backend", choices=("auto", "cuda", "cpu"), default="auto")
        p.add_argument("--asset", action=argparse.BooleanOptionalAction, default=True if name=="bootstrap" else None,
                       help="use exact Blender hand landmarks (students default to their saved source)")
        if name != "bootstrap":
            p.add_argument("--compile-control", action=argparse.BooleanOptionalAction, default=True,
                           help="compile CUDA muscle control kernels")
        p.add_argument(
            "--seed", type=int, default={"bootstrap": 321, "full": 713, "evaluate": 9932, "preview": 9932}[name]
        )
        if name == "full":
            p.add_argument("--action", choices=FULL_ACTIONS, action="append",
                           help="Training objective; repeat for mixed standing and walking")
        elif name in ("preview", "evaluate"):
            p.add_argument("--action", choices=FULL_ACTIONS, help="Override the saved objective")
        if name == "preview":
            p.add_argument("--noise", type=float, default=None, help="override saved muscle noise percentage")
            continue
        p.add_argument(
            "--lanes", type=int, default={"bootstrap": 64, "full": 64, "evaluate": 16}[name]
        )
        p.add_argument(
            "--pushes", action="store_true", help="Enable the local training.disturbance schedule"
        )
        if name != "evaluate":
            p.add_argument("--epochs", type=int, default=30 if name == "bootstrap" else 4)
            p.add_argument("--minibatch", type=int, default=1024)
        if name != "bootstrap":
            p.add_argument(
                "--noise", type=float, default=0.5, help="Muscle excitation noise in percent"
            )
        if name == "bootstrap":
            p.add_argument("--output", type=Path, default=LOCAL_STUDENT)
            p.add_argument("--ticks", type=int, default=360)
            p.add_argument(
                "--cold-ticks", type=int, help="Optional length of zero-activation demonstrations"
            )
            p.add_argument("--validation-ticks", type=int, default=180)
        elif name == "evaluate":
            p.add_argument("--ticks", type=int, default=600)
            p.add_argument("--teacher", action="store_true")
            p.add_argument("--cold-teacher", action="store_true")
        else:
            p.add_argument("--run", "--run-dir", type=Path, default=RUN_DIR)
            p.add_argument("--ui", action="store_true", help="open the training HUD and attach to or start this run")
            p.add_argument("--resume", action="store_true")
            p.add_argument("--steps", type=int, default=256)
            p.add_argument("--updates", type=int, default=1000)
            p.add_argument("--energy", type=float, default=0.05, help="Points per kJ")
            p.add_argument("--actor-lr", type=float, default=1.0e-5)
            p.add_argument("--critic-lr", type=float, default=3.0e-4)
            p.add_argument("--eval-lanes", type=int, default=16)
            p.add_argument("--eval-ticks", type=int, default=600)
            p.add_argument("--assess-every", type=int, default=25)
            p.add_argument("--save-every", type=int, default=5)


def run_command(root, args):
    if args.command == "bootstrap" and args.checkpoint is None:
        args.checkpoint = TEACHER
    if args.command == "full" and args.checkpoint is None:
        if args.resume:
            args.checkpoint = args.run / "latest.pt"
        else:
            args.checkpoint = LOCAL_STUDENT if LOCAL_STUDENT.exists() else REFERENCE_STUDENT
    for key, value in vars(args).items():
        if type(value) in (int, float) and (
            not math.isfinite(value)
            or value < 0
            or (value == 0 and key not in ("seed", "energy", "noise"))
        ):
            root.error(f"Out-of-range setting: {key}")
    if getattr(args, "noise", None) is not None and args.noise > 100:
        root.error("--noise is a percentage")
    if getattr(args, "cold_teacher", False) and not args.teacher:
        root.error("--cold-teacher requires --teacher")

    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("highest")
    if args.command == "full":
        if args.ui:
            from .full_ui import launch
            return launch(args)
        from filelock import FileLock

        args.run.mkdir(parents=True, exist_ok=True)
        with FileLock(str(args.run / ".trainer.lock"), timeout=0):
            args.func(args)
    else:
        args.func(args)
