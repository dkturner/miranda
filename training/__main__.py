"""Run with python -m training from the Miranda project root."""
import argparse
import multiprocessing as mp
from pathlib import Path

from hotfish import direct

from .body import TARGETS
from .learn import PauseControl, action_series, cohort_paths, train, training_actions, training_worker
from .rig import load_landmarks


def main():
    parser = argparse.ArgumentParser(description="Train posture control using Miranda's rig and Hotfish physics.")
    parser.add_argument("--run-dir", type=Path, default=None,
                        help="directory for the shared cohort and training settings")
    parser.add_argument("--target", choices=tuple(TARGETS), action="append",
                        help="action to include; repeat for mixed training (default: saved checkboxes or all actions)")
    parser.add_argument("--num-envs", "--population", type=int, default=12,
                        help="number of parallel on-policy episodes per PPO update")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto",
                        help="Torch training device; auto selects shared CUDA when available")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--headless", action="store_true", help="train without a preview window")
    parser.add_argument("--generations", type=int, help="stop after this many additional generations")
    args = parser.parse_args()
    if args.num_envs < 1:
        parser.error("--num-envs must be positive")
    if args.generations is not None and args.generations < 1:
        parser.error("--generations must be positive")
    if args.seed < 0:
        parser.error("--seed must be nonnegative")

    path, old_crouch = cohort_paths(args.run_dir)

    actions = action_series(args.target) if args.target else training_actions(path)

    ctx = mp.get_context("spawn")
    stop = ctx.Event()
    pause = PauseControl(ctx) if not args.headless else None
    worker = None
    first_generation = ctx.Value("q", -1) if args.generations and not args.headless else None

    def params(task):
        return path, args.num_envs, args.seed, args.generations, stop, pause, args.device, task, old_crouch, first_generation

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
            preview(path, args.seed, start, stop, pause, args.device, actions)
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
