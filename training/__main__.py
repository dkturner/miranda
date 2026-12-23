"""Run with python -m training from the Miranda project root."""
import argparse
import multiprocessing as mp
from dataclasses import asdict

import torch
from pathlib import Path

from hotfish import direct

from .settings import PPOSettings
from .body import TARGETS
from .learn import PauseControl, action_series, cohort_paths, train, training_actions, training_worker
from .rig import load_landmarks


def main():
    parser = argparse.ArgumentParser(description="Train posture control using Miranda's rig and Hotfish physics.")
    parser.add_argument("--run-dir", type=Path, default=None,
                        help="directory for the shared cohort and training settings")
    parser.add_argument("--target", choices=tuple(TARGETS), action="append",
                        help="action to include; repeat for mixed training (default: saved checkboxes or all actions)")
    parser.add_argument("--num-envs", "--population", type=int,
                        help="training lanes across selected actions (default 12)")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto",
                        help="Torch training device; auto selects shared CUDA when available")
    parser.add_argument("--compile-control", action=argparse.BooleanOptionalAction, default=True,
                        help="compile CUDA control by default; use --no-compile-control for eager execution")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--impedance", "--stance", dest="stance", action="store_true", default=None,
                        help="train equilibrium, recruitment and co-contraction in a fresh impedance-v1 run (one learner, standing)")
    comparison = parser.add_mutually_exclusive_group()
    comparison.add_argument("--preview-learner", action="store_true",
                            help="preview the latest impedance learner, including an unpromoted update")
    comparison.add_argument("--zero-action", action="store_true",help="preview the zero-modulation reference on the same replay starts")
    parser.add_argument("--members", type=int, choices=(1, 4), help="one learner disables evolution (default 4)")
    parser.add_argument("--architecture", choices=("small", "wide"), help="24 or 256/256/128 hidden units")
    parser.add_argument("--decision-hz", type=int, choices=(15, 30))
    parser.add_argument("--block-steps", type=int, help="decisions per training lane per update (default 64)")
    parser.add_argument("--minibatch", type=int, help="maximum optimizer minibatch size (default 1024)")
    parser.add_argument("--episode-decisions", type=int, help="optional artificial training timeout in decisions")
    parser.add_argument("--headless", action="store_true", help="train without a preview window")
    parser.add_argument("--generations", type=int, help="stop after this many additional generations")
    from .full_cli import add_commands, run_command
    add_commands(parser)
    args = parser.parse_args()
    if args.command is not None:
        return run_command(parser, args)
    if args.num_envs is not None and args.num_envs < 1:
        parser.error("--num-envs must be positive")
    if args.generations is not None and args.generations < 1:
        parser.error("--generations must be positive")
    if args.seed is not None and args.seed < 0:
        parser.error("--seed must be nonnegative")

    if args.run_dir is None and args.stance is None:
        args.stance = True
    path, old_crouch = cohort_paths(Path("training/runs/impedance-v1") if args.stance and args.run_dir is None else args.run_dir)

    saved = torch.load(path, weights_only=True, map_location="cpu") if path.exists() else {}
    args.seed = saved.get("training_seed", 7) if args.seed is None else args.seed
    args.num_envs = saved.get("num_envs", 12) if args.num_envs is None else args.num_envs
    options = dict(asdict(PPOSettings()), **saved.get("ppo_settings", {}))
    if args.stance and not saved:
        options["members"] = 1
    options.update({k: getattr(args,k) for k in options if getattr(args,k) is not None})
    try:
        config = PPOSettings(**options)
    except ValueError as error:
        parser.error(str(error))
    if saved and ("ppo_settings" not in saved or PPOSettings(**saved["ppo_settings"]) != config):
        parser.error("This checkpoint uses other PPO settings. Use a fresh --run-dir.")
    if (args.zero_action or args.preview_learner) and (not config.stance or args.headless):
        parser.error("Policy comparison is a windowed impedance preview option")
    if config.stance and args.target and args.target != ["standing"]:
        parser.error("Impedance-v1 trains standing only")
    del saved
    actions = ("standing",) if config.stance else (action_series(args.target) if args.target else training_actions(path))
    ctx = mp.get_context("spawn")
    stop = ctx.Event()
    pause = PauseControl(ctx) if not args.headless else None
    worker = None
    first_generation = ctx.Value("q", -1) if args.generations and not args.headless else None

    def params(task):
        return path, args.num_envs, args.seed, args.generations, stop, pause, args.device, task, old_crouch, first_generation, config, args.compile_control

    def start(bind, task):
        nonlocal worker
        if worker is not None:
            stop.set()
            worker.join()
            if worker.exitcode:
                raise RuntimeError(f"Training process exited with status {worker.exitcode}")
        stop.clear()
        pause.acknowledged.clear()
        worker = ctx.Process(target=training_worker, args=(bind, *params(task)))
        worker.start()
        return worker

    try:
        if args.headless:
            bind = load_landmarks(direct.Device(graphics=True))
            train(bind, *params(actions))
        else:
            from .preview import preview
            preview(path, args.seed, start, stop, pause, args.device, actions, config, args.zero_action, args.preview_learner, args.compile_control)
    except KeyboardInterrupt:
        print("Stopping. The last complete generation is saved.", flush=True)
    finally:
        stop.set()
        if worker is not None:
            worker.join()
            if worker.exitcode:
                raise SystemExit(worker.exitcode)


if __name__ == "__main__":
    main()
