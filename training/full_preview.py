"""Watch the deterministic full-control actor, including new best checkpoints."""
import time

import numpy as np
import torch
from hotfish import direct

from .body import DT
from .full_checkpoint import load_policy, read_student
from .full_env import FreeStanding
from .full_rig import make_rig
from .learn import training_device
from .playback import ReplayStream, interpolate_poses


@torch.no_grad()
def preview(args, dashboard=None):
    from .preview import PreviewCamera, next_preview_action, posture_scene

    obj = read_student(args.checkpoint)
    layout = obj["layout"]
    asset = obj.get("settings", obj["imitation"]).get("asset", False) if args.asset is None else args.asset
    window = direct.Window(title="Miranda | Full muscle control", width=960, height=720)
    saved_actions = obj.get("controls", {}).get("actions", ["standing"])
    actions = [args.action] if dashboard is None and getattr(args, "action", None) else saved_actions
    task = actions[0]
    replay = None
    try:
        subpass = window.add_render_pass().add_subpass()
        graph, lights, floor, avatar, rigs, skin = posture_scene(window, subpass, floor_length=400)
        camera = PreviewCamera(graph)
        surface = None
        if dashboard is not None:
            from app.viewer import Surface
            surface = Surface(window, subpass, overlay_size=dashboard.size)
        _, body = make_rig(layout, braced=False, asset=asset, device=window, landmarks=skin.bind)
        place = training_device(window, args.backend)
        env = FreeStanding(window, body, 1, layout, place, compile_control=args.compile_control)
        env.set_actions([task])
        policy = load_policy(obj, place)
        noise = args.noise if args.noise is not None else obj.get("settings", {}).get("noise", .5)
        rng = torch.Generator(device=place).manual_seed(args.seed)
        starts = np.random.default_rng(args.seed)
        stamp = None
        reset = True
        bind = skin.bind
        if dashboard is not None and not asset:
            from .full_rig import recover_bind
            bind = recover_bind(layout["rig_geometry"])
        elapsed = 0.
        limit = 1800
        mode = "live"
        relax_arms = False
        while not window.should_close():
            window.poll_events()
            action = None
            if dashboard is not None:
                before = mode
                action = dashboard.input(window, surface, time.monotonic())
                mode = dashboard.mode
                relax_arms = dashboard.relax_arms
                actions = dashboard.selected["actions"]
                if before == "replay" and action == "replay":
                    task = next_preview_action(actions, task)
                if task not in actions:
                    task = actions[0]
                    reset = True
                    if replay is not None:
                        replay.close()
                        replay = None
                dashboard.task = task
                noise = dashboard.selected["noise"]
                limit = dashboard.selected["eval_ticks"]
                if before != "live" and mode == "live":
                    reset = True
                if dashboard.best.exists():
                    args.checkpoint = dashboard.best
            if replay is not None and mode != "replay":
                replay.close()
                replay = None
            if reset or action == "replay":
                # The trainer publishes checkpoints atomically. Switch actors between episodes.
                info = args.checkpoint.stat()
                version = (info.st_ino, info.st_mtime_ns)
                if version != stamp:
                    current = read_student(args.checkpoint)
                    if current["layout"] != layout:
                        raise ValueError("Preview checkpoint rig or action layout changed")
                    policy.load_state_dict(current["model"])
                    stamp = version
                env.set_actions([task])
                env.reset(starts.uniform(-.035, .035, (1, 2)))
                previous = poses = env.poses[0].cpu().numpy().copy()
                elapsed = 0.
                last = time.monotonic()
                lag = 0.
                reset = False
            now = time.monotonic()
            lag += min(now-last, 4*DT) if mode == "live" else 0.
            last = now
            while mode == "live" and lag >= DT:
                mean, _ = policy(env.observe())
                _, fall = env.act(mean, noise, rng, relax_arms=relax_arms)
                lag -= DT
                if not env.valid[0].item() or fall[0].item() or env.ticks >= limit:
                    task = next_preview_action(actions, task)
                    reset = True
                    break
                previous, poses = poses, env.poses[0].cpu().numpy().copy()
            displayed = interpolate_poses(previous, poses, min(1., lag/DT))
            replay_reason = None
            if mode == "replay":
                if replay is None or action == "replay":
                    if replay is not None:
                        replay.close()
                    replay = ReplayStream(bind, task, False, place.type, policy, 1, noise,
                                          False, args.compile_control, full_layout=layout, relax_arms=relax_arms)
                elif action == "relax_arms":
                    replay.set_relax_arms(relax_arms)
                recorded, elapsed = replay.frame(now)
                if recorded is not None:
                    displayed = recorded
                    previous = poses = recorded
                replay_reason = replay.end_reason or ("Buffering replay" if replay.playback.origin is None else "Replay 1×")
            elif mode == "live":
                elapsed = env.ticks * DT
            matrix = skin.drive(body, displayed, rigs)
            allow_orbit = dashboard is None or dashboard.allows_orbit(window, surface)
            focus = np.array([0., 0., 1.07])
            if task == "walking":
                focus[:2] = displayed[0, :2]
            camera.update(focus, allow_orbit)
            if dashboard is not None:
                dashboard.display(elapsed, replay_reason)
            with direct.DrawScope(window) as frame:
                for rig in rigs:
                    rig.record(frame)
                graph.prepare_projection(frame)
                lights.draw(frame)
                floor.draw(frame)
                avatar.draw(frame, matrix)
                if dashboard is not None:
                    surface.draw(frame, dashboard)
            time.sleep(max(0., 1/120 - (time.monotonic()-now)))
    finally:
        if replay is not None:
            replay.close()
        window.wait_idle()
