"""Train the muscle policy and preview its latest walk in a separate world."""

import argparse
from collections import deque
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from hotfish import canvas
from hotfish.direct import Window, DrawScope
from hotfish.pyscene import OrbitControl

from .frames import out_of_bounds
from .ik import solve_gait, solve_rest
from .model import DT, MUSCLE_COUNT, SimpleWalker
from .nn import REST, UNROLL, WALK, WalkerPolicy, live_observation
from .starts import sample_starts
from .trainer import DEFAULT_CHECKPOINT, Phase, Trainer, TrainingConfig


class History:
    def __init__(self, ticks):
        self.samples = deque(maxlen=ticks)
        self.layer_errors = deque(maxlen=ticks)

    def monitor_layer(self, policy: WalkerPolicy):
        # Replay only the output head with and without the correction. The
        # preview uses the original action and memory on every tick.
        head = policy.network[6:]

        def measure(_, inputs, output):
            logits = head(torch.stack((inputs[0], output)))
            bypass, actual = logits[:, :MUSCLE_COUNT].sigmoid()
            self.layer_errors.append((actual - bypass).square().mean().item())

        policy.network[5].register_forward_hook(measure)

    def bindings(self):
        ticks = len(self.samples)
        # Shared axis bounds keep all eight pairs comparable during playback.
        charts = []
        for i, leg in enumerate(("Front left", "Front right", "Back left", "Back right")):
            for j, joint in enumerate(("hip", "knee")):
                index = 4*i + 2*j
                points = [
                    dict(time=n*DT, positive=float(a[index]), negative=float(a[index+1]), limit=n%2)
                    for n, (a, _) in enumerate(self.samples)
                ]
                charts.append(dict(x=12+220*j, y=73+130*i, label=f"{leg}  ·  {joint}", points=points))
        costs = [dict(time=n*DT, cost=cost, zero=0.) for n, (_, cost) in enumerate(self.samples)]
        energy = sum(cost for _, cost in self.samples)
        rms = np.sqrt(np.mean(self.layer_errors)) if self.layer_errors else 0.
        return dict(charts=charts, costs=costs, duration=f"Last {ticks*DT:.2f} s",
                    layer_effect=f"Layer 4 activation change   {rms:.6f} RMS",
                    energy=f"{energy:.1f} J  ·  {ticks*DT:.2f} s")


def training_bindings(trainer, snapshot, kind):
    if trainer is None:
        return dict(training=False, phase="", progress="", loss=[], sources="", start="", pool="", loss_title="")
    phase = snapshot.phase
    count = snapshot.phase_step
    losses = snapshot.losses[-count:] if count else ()
    progress = f"Step {count:,}"
    if snapshot.phase_length is not None:
        progress += f" / {snapshot.phase_length:,}"
    if losses:
        progress += f"   ·   MSE {losses[-1][1]:.6f}"
    if phase == Phase.OVERFIT:
        sources = f"Fixed IK gait   ·   {len(trainer.gait.angles)} starts"
        pool = "Recording gait..." if not count else "Adam   ·   Recorded sensors"
    else:
        walk, rest = trainer.pool.counts
        sources = f"Walk {walk:,}   ·   Recovery {rest:,}"
        pool = f"Pool {trainer.pool.size:,}"
        if snapshot.overfit_mse is not None:
            pool += f"   ·   Fit MSE {snapshot.overfit_mse:.6f}"
    mode = "Recorded" if phase == Phase.OVERFIT else "Closed-loop"
    return dict(training=True, phase=phase.value, progress=progress,
                loss_title=f"{mode} activation MSE · {UNROLL} ticks",
                loss=[dict(step=i, value=value) for i, value in losses],
                sources=sources, pool=pool, start=kind.replace('_', ' '))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--ik", action="store_true", help="Replay the IK teacher without training")
    parser.add_argument("--workers", type=int, default=TrainingConfig.workers, help="Simulation threads")
    parser.add_argument("--batch-size", type=int, default=TrainingConfig.batch_size, help=f"{UNROLL}-tick windows per update")
    parser.add_argument("--pool-size", type=int, default=TrainingConfig.pool_size, help="Frames kept in memory")
    parser.add_argument("--recovery-iterations", type=int, default=TrainingConfig.recovery_iterations,
                        help="Hotfish optimization steps per recovery")
    parser.add_argument("--overfit-steps", type=int, default=TrainingConfig.overfit_steps,
                        help="Updates on the fixed recorded gait for a new run")
    parser.add_argument("--walk-steps", type=int, default=TrainingConfig.walk_steps,
                        help="Closed-loop walking updates before mixing in recoveries for a new run")
    parser.add_argument("--physics-grad-ticks", type=int, default=TrainingConfig.physics_grad_ticks,
                        help=f"Ticks per physics gradient block. Use {UNROLL} for full backpropagation")
    parser.add_argument("--overfit-learning-rate", type=float, default=TrainingConfig.overfit_learning_rate,
                        help="Adam learning rate on the fixed gait")
    parser.add_argument("--learning-rate", type=float, default=TrainingConfig.learning_rate,
                        help="SGD learning rate for both closed-loop phases")
    parser.add_argument("--seed", type=int, default=TrainingConfig.seed, help="Start and shuffle seed")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT,
                        help="Save and resume the policy and optimizer here")
    args = vars(parser.parse_args(argv))
    replay = args.pop("ik")
    try:
        config = TrainingConfig(**args)
    except ValueError as error:
        parser.error(str(error))

    torch.set_num_threads(1)
    gait = solve_gait()
    rest = solve_rest()
    rng = np.random.default_rng(config.seed)
    trainer = None if replay else Trainer(config, gait, rest)
    policy = None if replay else WalkerPolicy(len(gait.angles)).eval()
    snapshot = None
    ticks = len(gait.activations)
    history = History(ticks)
    if policy is not None:
        history.monitor_layer(policy)
    w = Window(title="miranda | " + ("diagonal trot" if replay else "walker training"),
               width=1280, height=800)
    render_pass = w.add_render_pass()
    scene = render_pass.add_subpass()
    scene.clear_color([0.036, 0.055, 0.08, 1.0])
    walker = SimpleWalker(w, scene)
    document = canvas.Canvas.load(Path(__file__).with_name("gait.xml"))
    scene_end = render_pass.get_subpass(render_pass.subpass_count() - 1)
    ui = canvas.CanvasRenderer(document, w, scene_end, render_pass.add_subpass(), render_pass.add_subpass())

    graph = walker.renderer
    eye = [5.4, -3.2, 1.8]
    graph.camera(eye, [0., 0., 0.])
    orbit = OrbitControl(graph, float(np.linalg.norm(eye)))
    local_view = graph.view()

    memory = None
    phase = trainer.latest.phase if trainer is not None else None
    command = WALK
    start_tick = 0

    def restart():
        nonlocal memory, command, start_tick
        memory = None
        start_tick = 0
        history.samples.clear()
        history.layer_errors.clear()
        if replay:
            gait.start(walker.world)
            return "gait"
        if phase == Phase.OVERFIT:
            walker.reset(gait.initial_state())
            return "Walk   ·   Fixed IK start"
        command = REST if phase == Phase.RECOVERY and command == WALK else WALK
        start = sample_starts(1, seed=rng, gait=gait, target=rest)
        walker.reset(start.state)
        if command == WALK:
            start_tick = gait.start_tick(walker, start.gait_tick[0])
        return ("Recover" if command == REST else "Walk") + "   ·   " + str(start.kind[0])

    kind = restart()
    tick = 0
    previous = perf_counter()
    remaining = DT
    # When training saturates the device, slow the preview clock instead
    # of chasing a backlog of physics steps between successive redraws.
    max_catchup = .1 if replay else 3*DT
    try:
        if trainer is not None:
            trainer.start()
        while not w.should_close():
            w.poll_events()
            if trainer is not None and policy is not None:
                trainer.check()
                latest = trainer.latest
                if latest is not snapshot:
                    policy.load_state_dict(latest.weights)
                    snapshot = latest
                    if snapshot.phase != phase:
                        phase = snapshot.phase
                        kind = restart()
                        tick = 0
            now = perf_counter()
            remaining += min(now - previous, max_catchup)
            previous = now
            while remaining >= DT:
                if tick and (out_of_bounds(walker.torso_position) or (not replay and tick*DT >= 6.)):
                    kind = restart()
                    tick = 0
                if policy is None:
                    inputs = gait.controlled_activations(tick, walker.world)
                else:
                    with torch.inference_mode():
                        pulls, memory = policy(live_observation(walker, command, start_tick + tick), memory)
                        inputs = pulls.numpy()
                walker.step(inputs.tolist())
                history.samples.append((inputs, walker.energy_j))
                tick += 1
                remaining -= DT

            # Orbit about the moving walker and leave room for the charts.
            graph.camera(local_view)
            orbit.update()
            local_view = graph.view()
            view = np.array(local_view)
            focus = np.array(walker.torso_position)
            focus[2] = -.4 if replay else -.20
            view[3, :3] -= focus @ view[:3, :3]
            view[3, 0] += 1.45
            graph.camera(view.tolist())
            with DrawScope(w) as dc:
                ui.update(dc, history.bindings() | training_bindings(trainer, snapshot, kind))
                walker.draw(dc)
                ui.draw(dc)
    finally:
        w.wait_idle()
        if trainer is not None:
            trainer.close()


if __name__ == "__main__":
    main()
