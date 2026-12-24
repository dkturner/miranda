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
    watch = sub.add_parser("watch", help="resume background training and watch latest.pt (default via python -m training)")
    watch.add_argument("--run", default=str(here / "runs/markers-deep"))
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
            p.add_argument("--compare", help="Re-run identical starts with this second actor")
            p.add_argument(
                "--phase-only",
                action="store_true",
                help="Also measure the command layer in isolation",
            )
            p.add_argument("--energy", type=float, default=0.04)
        if cmd in ("train", "tune"):
            p.add_argument("--run", required=True)
            g = p.add_mutually_exclusive_group()
            g.add_argument("--from", dest="source", help="Initial actor checkpoint")
            g.add_argument("--resume", action="store_true")
            if cmd == "train":
                p.add_argument("--calibrate-handoff", action="store_true", help="Calibrate a resumed marker run that predates the physical handoff")
                p.add_argument("--pretrain-energy", type=float, metavar="WEIGHT",
                               help="Supervised muscle energy weight in m²/kW (default 0.0004, 0 for marker-only)")
                p.add_argument("--pretrain-steps", type=int, help="Marker-supervision updates before PPO (default 4096 for a new actor, 0 for a trained actor)")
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
            p.add_argument("--energy", type=float, default=0.04)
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
                default="stand",
            )
        if cmd in ("preview", "export"):
            p.add_argument("--asset", default=str(here.parent / "app/assets/miranda.blend"), required=cmd == "export")
    a = root.parse_args(argv)
    for key in ("updates", "steps", "eval_every", "eval_lanes", "epochs", "mini", "lanes", "lr"):
        if getattr(a, key, None) is not None and getattr(a, key) <= 0:
            root.error(f"{key} must be positive")
    if getattr(a, "calibrate_handoff", False) and not a.resume:
        root.error("--calibrate-handoff requires --resume")
    weight = getattr(a, "pretrain_energy", None)
    if weight is not None and (not math.isfinite(weight) or weight < 0 or a.resume):
        root.error("--pretrain-energy must be finite and nonnegative on a fresh run; resume restores its saved value")
    warmup = getattr(a, "pretrain_steps", None)
    if warmup is not None and (warmup < 0 or a.resume or (a.blank and warmup)):
        root.error("--pretrain-steps needs a nonnegative fresh-run budget and conflicts with --resume or --blank")
    if a.seed < 0 or getattr(a, "energy", 0) < 0 or getattr(a, "noise", 0) < 0:
        root.error("Negative seed, cost or noise")
    torch.set_num_threads(1)
    from . import runner

    if a.cmd == "watch":
        from .dashboard import watch
        watch(a)
    elif a.cmd == "init":
        runner.initialise(a.output, a.seed)
    elif a.cmd in ("train", "tune"):
        from filelock import Timeout
        try:
            runner.train(a)
        except Timeout:
            root.exit(75, f"Another trainer owns {a.run}\n")
    elif a.cmd == "evaluate":
        runner.validate(a)
    else:
        from .preview import export_motion, preview

        params = a.checkpoint, a.asset, NAMES.index(a.skill), a.level, a.seed
        if a.cmd == "export":
            export_motion(*params, a.output)
        else:
            if not a.myodyssey and not a.checkpoint:
                root.error("preview requires a checkpoint or --myodyssey")
            if a.myodyssey and a.skill not in ("stand", "crouch", "walk", "run"):
                root.error("Myodyssey comparison supports stand, crouch, walk and run")
            preview(*params, myodyssey=a.myodyssey, terrain=a.terrain)


if __name__ == "__main__":
    main()
