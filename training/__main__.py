"""Run with python -m training from the Miranda project root."""
import argparse
import multiprocessing as mp
from pathlib import Path

from hotfish import direct

from .learn import PauseControl, train, training_worker
from .rig import load_landmarks


def main():
    parser = argparse.ArgumentParser(description="Learn to stand using Miranda's rig and Hotfish physics.")
    parser.add_argument("--run-dir", type=Path, default=Path("training/runs/standing"),
                        help="checkpoint directory, resumed automatically")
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
    path = args.run_dir.resolve()/"controller.pt"
    ctx = mp.get_context("spawn")
    stop = ctx.Event()
    params = path,args.num_envs,args.seed,args.generations,stop
    pause = PauseControl(ctx) if not args.headless else None
    worker = None

    def start(bind):
        nonlocal worker
        worker = ctx.Process(target=training_worker, args=(bind, *params, pause, args.device))
        worker.start()
        return worker

    try:
        if args.headless:
            bind = load_landmarks(direct.Device(graphics=True))
            train(bind, *params, backend=args.device)
        else:
            from .preview import preview
            preview(path, args.seed, start, stop, pause, args.device)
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
