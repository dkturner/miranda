"""Run python -m miranda_motor --help."""

import argparse

import torch

from .course import LEVELS, NAMES


def main():
    root = argparse.ArgumentParser(description="Miranda whole-body motor learning")
    sub = root.add_subparsers(dest="cmd", required=True)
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
                g.add_argument(
                    "--blank",
                    action="store_true",
                    help="Disable animation and feedback initialisation",
                )
            else:
                p.add_argument(
                    "--full",
                    action="store_true",
                    help="Also train the shared actor and rehearse earlier skills",
                )
            p.add_argument("--updates", type=int, default=1000)
            p.add_argument("--steps", type=int, default=128)
            p.add_argument("--eval-every", type=int, default=25)
            p.add_argument("--eval-lanes", type=int, default=8)
            p.add_argument("--epochs", type=int, default=4)
            p.add_argument("--mini", type=int, default=1024)
            p.add_argument("--energy", type=float, default=0.04)
            p.add_argument("--lr", type=float, default=1.0e-5)
        if cmd in ("preview", "export", "evaluate"):
            p.add_argument("checkpoint")
            p.add_argument("--level", type=float, choices=LEVELS, default=0.0)
            p.add_argument(
                "--skill",
                choices=NAMES + (("all", "base") if cmd == "evaluate" else ()),
                default="stand",
            )
        if cmd in ("preview", "export"):
            p.add_argument("--asset", required=True)
    a = root.parse_args()
    for key in ("updates", "steps", "eval_every", "eval_lanes", "epochs", "mini", "lanes", "lr"):
        if getattr(a, key, 1) <= 0:
            root.error(f"{key} must be positive")
    if a.seed < 0 or getattr(a, "energy", 0) < 0 or getattr(a, "noise", 0) < 0:
        root.error("Negative seed, cost or noise")
    torch.set_num_threads(1)
    from . import runner

    if a.cmd == "init":
        runner.initialise(a.output, a.seed)
    elif a.cmd in ("train", "tune"):
        runner.train(a)
    elif a.cmd == "evaluate":
        runner.validate(a)
    else:
        from .preview import export_motion, preview

        params = a.checkpoint, a.asset, NAMES.index(a.skill), a.level, a.seed
        if a.cmd == "export":
            export_motion(*params, a.output)
        else:
            preview(*params)


if __name__ == "__main__":
    main()
