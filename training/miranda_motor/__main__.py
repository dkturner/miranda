"""Run python -m miranda_motor --help."""

import argparse
import math
from pathlib import Path

import torch

from .course import LEVELS, NAMES


def main(argv=None):
    root = argparse.ArgumentParser(description="Miranda whole-body motor learning. Use python -m training --myodyssey for the comparison preview.")
    sub = root.add_subparsers(dest="cmd", required=True)
    here = Path(__file__).resolve().parents[1]
    watch = sub.add_parser("watch", help="train and replay walk imitation (default via python -m training)")
    default_run = str(here / "runs/markers-energy")
    imitation_run = str(here / "runs/imitate-walk")
    imitate = sub.add_parser("imitate", help="fit one deterministic walk through Hotfish and check it in AVBD")
    imitate.add_argument("--run", default=imitation_run)
    imitate.add_argument("--backend", choices=("auto", "cpu", "cuda"), default="auto")
    imitate.add_argument("--seed", type=int, default=713, help="Fixed start and network seed (restored on resume)")
    budget = imitate.add_mutually_exclusive_group()
    budget.add_argument("--updates", type=int, default=100, help="Additional imitation updates")
    budget.add_argument("--until-complete", action="store_true", help="Train until the whole walk passes or stopped")
    imitate.add_argument("--lr", type=float, help="Step size (defaults 0.001 transfer, 0.01 landings, 0.03 full walk, or saved rate)")
    start = imitate.add_mutually_exclusive_group()
    start.add_argument("--from", dest="source", help="Start from a shared marker actor")
    start.add_argument("--resume", action="store_true", help="Resume this imitation run")
    walk = sub.add_parser("walk", help="train or resume the walking specialist in the current run")
    walk.add_argument("--run", default=default_run)
    walk.add_argument("--backend", choices=("auto", "cpu", "cuda"), default="auto")
    walk.add_argument("--seed", type=int, default=713)
    walk.add_argument("--lanes", type=int, default=64)
    walk.add_argument("--steps", type=int, default=128, help="Physical control ticks per rollout")
    walk.add_argument("--updates", type=int, help="Additional PPO updates (default: continue until stopped)")
    walk.add_argument("--energy", type=float, metavar="POINTS_PER_KJ",
                      help="Walking muscle-energy price, saved for future resumes (new default: 0.20)")
    walk.add_argument("--eval-every", type=int, default=8)
    walk.add_argument("--eval-lanes", type=int, default=8)
    demo_source = walk.add_mutually_exclusive_group()
    demo_source.add_argument("--replay-demo", metavar="REPORT",
                             help="Replay and fit a saved teacher plan with its recorded validation settings")
    demo_source.add_argument("--demo-plan", metavar="FILE",
                      help="Start the physical search from a previously saved JSON plan or search report")
    walk.add_argument("--gait-search", type=int, metavar="N", default=4,
                      help="Fit and tune a marker-conditioned muscle prior in real physics before PPO")
    walk.add_argument("--gait-search-every", type=int, default=32, metavar="UPDATES",
                      help="Repeat walking feedback search after this many PPO updates (0 for startup only)")
    walk.add_argument("--gait-supervision-every", type=int, default=32, metavar="UPDATES",
                      help="Fit gait corrections in physics on startup and every N walking updates; 0 disables fitting and replay")
    walk.add_argument("--imitation-rounds", type=int, default=0, metavar="N",
                      help="Refine the actor on physical teacher/student trajectories before PPO")
    walk.add_argument("--try-actor", metavar="FILE", action="append",
                      help="Validate a trained marker actor from rest before PPO (repeatable)")
    walk.add_argument("--demo-generations", type=int, default=None,
                      help="Search generations on this invocation (default: 8 once; 0 to skip)")
    watch.add_argument("--run", help="Run directory (default: training/runs/imitate-walk)")
    watch.add_argument("--shared", action="store_true", help="Watch shared PPO training (default run: markers-energy)")
    watch.add_argument("--asset", default=str(here.parent / "app/assets/miranda.blend"))
    watch.add_argument("--backend", choices=("auto", "cpu", "cuda"), default="auto")
    watch.add_argument("--skill", choices=NAMES, help="Override the current curriculum skill")
    watch.add_argument("--level", choices=LEVELS, type=float, help="Override the current curriculum level")
    watch.add_argument("--seed", type=int, default=713)
    for cmd in ("init", "train", "tune", "evaluate", "preview", "export"):
        p = sub.add_parser(cmd)
        p.add_argument("--seed", type=int, default=713)
        if cmd in ("init", "export"):
            p.add_argument("--output", required=True)
        if cmd in ("train", "tune", "evaluate"):
            p.add_argument("--lanes", type=int, default=8 if cmd == "evaluate" else 64)
            p.add_argument("--backend", choices=["auto", "cpu", "cuda"], default="auto")
            p.add_argument("--noise", type=float, default=0.005)
        if cmd == "evaluate":
            p.add_argument("--stand-control", action="store_true",
                           help="Repeat walking/running trials with only the actor's targets changed to standing")
            p.add_argument("--compare", help="Re-run identical starts with this second actor")
            p.add_argument(
                "--phase-only",
                action="store_true",
                help="Also measure the command layer in isolation",
            )
            p.add_argument("--energy", type=float, default=None if cmd == "evaluate" else .04)
        if cmd in ("train", "tune"):
            if cmd == "train":
                p.add_argument("--run", default=default_run, help="Training run (default: %(default)s)")
            else:
                p.add_argument("--run", required=True)
            g = p.add_mutually_exclusive_group()
            g.add_argument("--from", dest="source", help="Initial actor checkpoint")
            g.add_argument("--resume", action="store_true")
            if cmd == "train":
                p.add_argument("--gait-supervision-every", type=int, metavar="UPDATES",
                               help="Refresh gait and standing examples every N PPO updates "
                                    "(default: 32, or the saved interval on resume, 0 disables both and gait warm-up supervision)")
                p.add_argument("--walk-launch", action="store_true",
                               help="Fit an optional walking-start candidate and test it in physics before PPO")
                p.add_argument("--calibrate-handoff", action="store_true", help="Screen the current resumed marker actor again and apply its best additional gain")
                p.add_argument("--pretrain-energy", type=float, metavar="WEIGHT",
                               help="Supervised muscle energy weight in m²/kW (default 0.0004, 0 for marker-only)")
                p.add_argument("--pretrain-steps", type=int, help="Supervised updates before PPO. With --resume, warm up the current actor in the same run (default: continue its saved phase).")
                g.add_argument(
                    "--blank",
                    action="store_true",
                    help="Skip marker pretraining and start PPO with random weights",
                )
            else:
                p.add_argument(
                    "--full",
                    action="store_true",
                    help="Also train the shared actor and rehearse earlier skills",
                )
            budget = p.add_mutually_exclusive_group()
            budget.add_argument("--updates", type=int, default=1000)
            budget.add_argument("--until-complete", action="store_true")
            p.add_argument("--steps", type=int, default=128)
            p.add_argument("--eval-every", type=int, default=25)
            p.add_argument("--eval-lanes", type=int, default=8)
            p.add_argument("--epochs", type=int, default=4)
            p.add_argument("--mini", type=int, default=1024)
            p.add_argument("--energy", type=float, default=None if cmd == "evaluate" else .04)
            p.add_argument("--lr", type=float, help="Actor learning rate (default 1e-6 for markers, 1e-5 for legacy actors)")
        if cmd in ("preview", "export", "evaluate"):
            if cmd == "preview":
                p.add_argument("checkpoint", nargs="?", help="Miranda checkpoint or optional local Myodyssey weights")
                p.add_argument("--myodyssey", action="store_true", help="preview the released Myodyssey policy on Miranda")
                p.add_argument("--terrain", choices=("flat", "steps"), default="flat")
            else:
                p.add_argument("checkpoint")
            p.add_argument("--level", type=float, choices=LEVELS, default=0.0)
            p.add_argument(
                "--skill",
                choices=NAMES + (("all", "base") if cmd == "evaluate" else ()),
                default=None if cmd == "preview" else "stand",
            )
        if cmd in ("preview", "export"):
            p.add_argument("--asset", default=str(here.parent / "app/assets/miranda.blend"), required=cmd == "export")
    a = root.parse_args(argv)
    for key in ("updates", "steps", "eval_every", "eval_lanes", "epochs", "mini", "lanes", "lr"):
        if getattr(a, key, None) is not None and not 0 < getattr(a, key) < math.inf:
            root.error(f"{key} must be positive")
    if getattr(a, "calibrate_handoff", False) and not a.resume:
        root.error("--calibrate-handoff requires --resume")
    if a.cmd == "walk" and a.replay_demo and a.demo_generations is not None:
        root.error("--replay-demo cannot be combined with --demo-generations")
    if a.cmd == "walk" and a.gait_search < 0:
        root.error("--gait-search must be nonnegative")
    if getattr(a, "gait_search_every", 0) < 0:
        root.error("--gait-search-every must be nonnegative")
    if (getattr(a, "gait_supervision_every", None) or 0) < 0:
        root.error("--gait-supervision-every must be nonnegative")
    if a.cmd == "walk" and a.imitation_rounds < 0:
        root.error("--imitation-rounds must be nonnegative")
    if a.cmd == "walk" and a.demo_plan and a.demo_generations == 0:
        root.error("--demo-plan requires a demonstration search")
    if a.cmd == "walk" and a.demo_generations is not None and a.demo_generations < 0:
        root.error("--demo-generations must be nonnegative")
    weight = getattr(a, "pretrain_energy", None)
    if weight is not None and (not math.isfinite(weight) or weight < 0):
        root.error("--pretrain-energy must be finite and nonnegative")
    warmup = getattr(a, "pretrain_steps", None)
    if warmup is not None and (warmup < 0 or (a.blank and warmup)):
        root.error("--pretrain-steps needs a nonnegative budget and a positive budget conflicts with --blank")
    energy = getattr(a, "energy", None)
    if energy is not None and (not math.isfinite(energy) or energy < 0):
        root.error("--energy must be finite and nonnegative")
    if a.seed < 0 or getattr(a, "noise", 0) < 0:
        root.error("Negative seed, cost or noise")
    torch.set_num_threads(1)
    from . import runner

    if a.cmd == "watch":
        from .dashboard import watch
        if a.run is None:
            a.run = default_run if a.shared else imitation_run
        watch(a)
    elif a.cmd == "init":
        runner.initialise(a.output, a.seed)
    elif a.cmd in ("train", "tune", "walk", "imitate"):
        from filelock import Timeout
        try:
            if a.cmd == "imitate":
                from .imitate import train
                train(a)
            elif a.cmd == "walk":
                from .walk_training import train_walk
                train_walk(a)
            else:
                runner.train(a)
        except Timeout:
            root.exit(75, f"Another trainer owns {a.run}\n")
    elif a.cmd == "evaluate":
        runner.validate(a)
    else:
        from .preview import export_motion, preview

        params = a.checkpoint, a.asset, NAMES.index(a.skill) if a.skill else None, a.level, a.seed
        if a.cmd == "export":
            export_motion(*params, a.output)
        else:
            if not a.myodyssey and not a.checkpoint:
                root.error("preview requires a checkpoint or --myodyssey")
            if a.myodyssey and a.skill not in (None, "stand", "crouch", "walk", "run"):
                root.error("Myodyssey comparison supports stand, crouch, walk and run")
            preview(*params, myodyssey=a.myodyssey, terrain=a.terrain)


if __name__ == "__main__":
    main()
