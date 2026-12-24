"""Render Miranda's skinned mesh from a separate champion physics world."""
import time

import numpy as np
import torch
from hotfish import direct, geom, pyscene
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation

from app.overlay import font
from app.viewer import Surface
from .control import decision_target, step_controlled
from .body import (Body, TARGETS, control_world, DT, DEFAULT_DURATION_SECONDS, MIN_DURATION_SECONDS, MAX_DURATION_SECONDS)
from .ppo import Policy
from .playback import ReplayStream
from .learn import (training_device, load, energy_weight, set_energy_weight, DEFAULT_ENERGY_WEIGHT,
                    ENERGY_WEIGHT_STEP, MAX_ENERGY_WEIGHT, actuation_noise, set_actuation_noise,
                    DEFAULT_NOISE_PERCENT, NOISE_STEP_PERCENT, MAX_NOISE_PERCENT, EVALUATION_NOISE_SEED,
                    run_duration, set_run_duration, action_series, write_setting)
from .rig import ASSET, Skeleton


class Readout:
    header_height = 40 + 30*((len(TARGETS)+1)//2)
    size = (352, 590 + header_height)  # Includes the panels and their outer margins.
    version = None
    pressed = None
    duration_draft = None
    slider_track = (36, 546, 316)  # left, center y, right in HUD pixels

    full_control = False
    impedance = False
    zero_action = False
    show_learner = False

    def action_boxes(self):
        choices = self.available_actions if self.full_control else (("standing",) if self.impedance else TARGETS)
        for i, key in enumerate(choices):
            x, y = 24 + 154*(i % 2), 33 + 30*(i // 2)
            yield key, (x, y, x+149, y+28)

    def buttons(self, mode):
        adjust = (("less", "−", (28, 339, 66, 370)), ("more", "+", (286, 339, 324, 370)),
                  ("noise_less", "−", (28, 445, 66, 476)), ("noise_more", "+", (286, 445, 324, 476)))
        if mode == "live":
            return (("pause", "Pause training", (28, 254, 324, 287)),) + adjust
        if mode == "pausing":
            return adjust
        return (("resume", "Resume training", (28, 254, 183, 287)),
                ("replay", "Replay", (193, 254, 324, 287))) + adjust

    def allows_orbit(self, window, surface):
        size = window.window_size()
        if not surface.canvas_extent or not size.width or not size.height:
            return False
        mouse = window.mouse_position()
        width, height = surface.canvas_extent
        over_hud = (0 <= mouse.x * width / size.width < self.size[0]
                    and 0 <= mouse.y * height / size.height < self.size[1])
        return not over_hud and not window.mouse_buttons().left_pressed()

    def click(self, window, surface, mode):
        size = window.window_size()
        if not surface.canvas_extent or not size.width or not size.height:
            return None
        width, height = surface.canvas_extent
        action = None
        for event in window.pointer_events():
            x = event.position.x * width / size.width
            y = event.position.y * height / size.height
            if self.duration_draft is None and y < self.header_height:
                choice = next((key for key, (l, t, r, b) in self.action_boxes()
                               if l <= x <= r and t <= y <= b), None)
                if event.type == direct.PointerEventType.PRESS:
                    self.pressed = choice
                elif event.type == direct.PointerEventType.RELEASE:
                    if choice == self.pressed:
                        action = choice
                    self.pressed = None
                elif event.type == direct.PointerEventType.CANCEL:
                    self.pressed = None
                continue
            y -= self.header_height
            left, center, right = self.slider_track
            on_slider = left-8 <= x <= right+8 and abs(y-center) <= 16
            if (event.type == direct.PointerEventType.PRESS and on_slider
                    or self.duration_draft is not None):
                if event.type == direct.PointerEventType.CANCEL:
                    self.duration_draft = None
                else:
                    fraction = max(0., min(1., (x-left)/(right-left)))
                    self.duration_draft = round(MIN_DURATION_SECONDS + fraction*(MAX_DURATION_SECONDS-MIN_DURATION_SECONDS))
                    if event.type == direct.PointerEventType.RELEASE:
                        action = self.duration_draft
                        self.duration_draft = None
                self.pressed = None
                continue
            over = next((name for name, _, (l, t, r, b) in self.buttons(mode)
                         if l <= x <= r and t <= y <= b), None)
            if event.type == direct.PointerEventType.PRESS:
                self.pressed = over
            elif event.type == direct.PointerEventType.RELEASE:
                if over == self.pressed:
                    action = over
                self.pressed = None
            elif event.type == direct.PointerEventType.CANCEL:
                self.pressed = None
        return action

    def paint(self, width, height):
        (gen, seconds, elapsed, reason, mode, latest, losses, weights, selected, work_j,
         noise_history, selected_noise, mean_stand, hold_j, holding_since, score, duration, slider_seconds,
         duration_history, task, actions, head_z, tasks, *_) = self.version
        image = Image.new("RGBA", (width, height))
        pen = ImageDraw.Draw(image)
        label = "Walking" if task == "walking" else TARGETS[task].label
        title = f"{label} replay   {elapsed:.1f} s" if mode == "replay" else f"{label}   {elapsed:.1f} / {duration} s"
        if self.zero_action:
            title = f"Zero modulation   {elapsed:.1f} s"
        if self.full_control:
            detail = f"Update {latest}   ·   Best {gen}" + (f"   ·   {seconds:.1f} s" if score is not None else "")
        elif self.show_learner or self.zero_action:
            detail = f"Generation {latest}  ·  " + ("Learner" if self.show_learner else "Zero-action reference")
        elif score is None:
            detail = f"Gen {latest}   ·   Champion #{gen}   ·   Assessing…" if gen else "Loading cohort…"
        else:
            detail = f"Gen {latest}  ·  #{gen} champion  ·  {seconds:.1f} s  ·  {score:.2f} pts"
        pen.rounded_rectangle((16, 16, 336, 107), 8, fill="#152326")
        pen.text((28, 22), title, font=font(21, True), fill="#edf2ec")
        pen.text((28, 55), detail, font=font(15), fill="#b8ddcb")
        pen.text((28, 80), reason, font=font(13), fill="#b9c5c9")

        pen.rounded_rectangle((16, 115, 336, 299), 8, fill="#152326")
        pen.text((28, 124), "Task loss per second", font=font(15, True), fill="#edf2ec")
        if losses:
            pen.text((324, 124), f"{losses[-1]:.3f}", anchor="rt", font=font(15), fill="#b8ddcb")
            lo, hi = min(losses), max(losses)
            if hi-lo < .02:
                middle = (hi+lo)/2
                lo, hi = middle-.01, middle+.01
            left, right, top, bottom = 74, 324, 152, 197
            for y, bound in ((top, hi), (bottom, lo)):
                pen.line((left, y, right, y), fill="#3c5054")
                pen.text((left-6, y), f"{bound:.2f}", anchor="rm", font=font(11), fill="#b9c5c9")
            points = [(left+i*(right-left)/max(1,len(losses)-1), bottom-(v-lo)*(bottom-top)/(hi-lo))
                      for i, v in enumerate(losses)]
            if len(points) > 1:
                for i, (a, b) in enumerate(zip(points, points[1:])):
                    next_generation = latest - len(losses) + i + 2
                    if (weights[i] == weights[i+1] and noise_history[i] == noise_history[i+1]
                            and tasks[i] == tasks[i+1]
                            and next_generation != holding_since):
                        pen.line((a, b), fill="#8aded0", width=2)
                    else:
                        pen.point(a, fill="#8aded0")
                        pen.point(b, fill="#8aded0")
                pen.text((left, 205), str(latest-len(losses)+1), font=font(11), fill="#b9c5c9")
            x, y = points[-1]
            pen.ellipse((x-2,y-2,x+2,y+2), fill="#8aded0")
            pen.text((right, 205), f"Generation {latest}", anchor="rt", font=font(11), fill="#b9c5c9")
        else:
            pen.text((28, 170), "Waiting for a completed generation", font=font(13), fill="#b9c5c9")
        if head_z is not None:
            pen.text((28, 226), f"Head height   {head_z:.2f} m", font=font(14), fill="#b8ddcb")
        elif mean_stand is not None:
            pen.text((28, 226), f"Training mean stand   {mean_stand:.2f} s", font=font(14), fill="#b8ddcb")
        pen.rounded_rectangle((16, 307, 336, 403), 8, fill="#152326")
        pen.text((28, 314), "Energy penalty", font=font(15, True), fill="#edf2ec")
        pen.text((176, 354), f"{selected:.2f} pts/kJ", anchor="mm", font=font(15), fill="#edf2ec")
        if work_j is None:
            work_detail = "Applies to the next generation"
        elif self.full_control:
            work_detail = f"Move {work_j:.1f} W  ·  Hold {hold_j:.1f} W"
        elif hold_j is None:
            work_detail = f"Move {work_j:.0f} J · holding estimate pending"
        else:
            penalty = (work_j + hold_j) * weights[-1] / 1000
            work_detail = f"Move {work_j:.0f} J + hold {hold_j:.0f} J · {penalty:.2f} pts"
            if selected != weights[-1]:
                work_detail += " · queued"
        pen.text((28, 379), work_detail, font=font(13), fill="#b9c5c9")
        pen.rounded_rectangle((16, 411, 336, 488), 8, fill="#152326")
        pen.text((28, 418), "Muscle actuation noise", font=font(15, True), fill="#edf2ec")
        pen.text((176, 460), f"{selected_noise:g}% std. dev.", anchor="mm", font=font(15), fill="#edf2ec")
        pen.rounded_rectangle((16, 496, 336, 574), 8, fill="#152326")
        pen.text((28, 504), "Test run duration", font=font(15, True), fill="#edf2ec")
        pen.text((324, 504), f"{slider_seconds} s", anchor="rt", font=font(15), fill="#b8ddcb")
        left, y, right = self.slider_track
        fraction = (slider_seconds-MIN_DURATION_SECONDS)/(MAX_DURATION_SECONDS-MIN_DURATION_SECONDS)
        thumb = round(left + fraction*(right-left))
        pen.line((left, y, right, y), fill="#507075", width=4)
        pen.line((left, y, thumb, y), fill="#8aded0", width=4)
        pen.ellipse((thumb-6, y-6, thumb+6, y+6), fill="#edf2ec")
        pen.text((left, y+10), f"{MIN_DURATION_SECONDS} s", font=font(11), fill="#b9c5c9")
        pen.text((right, y+10), f"{MAX_DURATION_SECONDS} s", anchor="rt", font=font(11), fill="#b9c5c9")
        for _, label, bounds in self.buttons(mode):
            l, t, r, b = bounds
            pen.rounded_rectangle(bounds, 5, fill="#294449", outline="#507075")
            pen.text(((l+r)/2,(t+b)/2), label, anchor="mm", font=font(14, True), fill="#edf2ec")
        canvas = Image.new("RGBA", (width, height))
        canvas.paste(image, (0, self.header_height))
        pen = ImageDraw.Draw(canvas)
        pen.rounded_rectangle((16, 8, 336, self.header_height-3), 6, fill="#152326")
        pen.text((28, 13), "Actions to train", font=font(15, True), fill="#edf2ec")
        for key, (x, y, _, _) in self.action_boxes():
            checked = key in actions
            fill = "#294449"
            if checked:
                fill = "#8aded0" if len(actions) > 1 else "#93a5a5"
            pen.rounded_rectangle((x+4, y+5, x+22, y+23), 3, fill=fill, outline="#739497")
            if checked:
                pen.line((x+8,y+14,x+12,y+18,x+19,y+10), fill="#152326", width=2)
            pen.text((x+31, y+14), ("Walking" if key == "walking" else TARGETS[key].label), anchor="lm", font=font(15), fill="#edf2ec")
        return canvas.tobytes()


def toggle_action(actions, key):
    chosen = set(actions)
    chosen.symmetric_difference_update([key])
    return tuple(item for item in TARGETS if item in chosen) or actions


def next_preview_action(actions, current):
    return actions[(actions.index(current)+1) % len(actions)] if current in actions else actions[0]


def reset_reason(fell, ticks, elapsed, duration=DEFAULT_DURATION_SECONDS):
    if fell:
        return "Reset after fall"
    if ticks >= round(duration / DT) or elapsed >= duration:
        return f"Reset after {duration} second{'s' if duration != 1 else ''}"
    return None


class PreviewCamera:
    def __init__(self, graph):
        self.graph = graph
        offset = (1.75, -4., .58)
        graph.camera(offset, (0., 0., 0.))
        self.orbit = pyscene.OrbitControl(graph, np.linalg.norm(offset))
        self.orbit_view = graph.view()

    def update(self, focus, allow_input):
        # Orbit in Miranda's frame so replay tracking can move the pivot mid-drag.
        self.graph.camera(self.orbit_view)
        self.orbit.update(allow_input=allow_input)
        self.orbit_view = self.graph.view()
        view = np.array(self.orbit_view)
        # Hotfish stores columns. Compose the view with a translation by -focus.
        view[3, :3] -= focus @ view[:3, :3]
        self.graph.camera(view)


def posture_scene(device, subpass, floor_length=5):
    scene = pyscene.Scene()
    avatar = scene.load_blender(ASSET)
    mat = scene.add_material("pbr").set_param("baseColorFactor", (.20,.25,.27,1))
    floor = scene.add_apply().set(mat).set(scene.add_transform().scale(5,floor_length,.05).translate(0,0,-.025))
    floor.then(scene.add_mesh(geom.PolygonMesh.cuboid()))
    lights = scene.add_parallel()
    lights.add(scene.add_light("Key", direction=(-.5,1,-.7), color=(1,.92,.84), intensity=3.1))
    lights.add(scene.add_light("Fill", direction=(.8,.4,-.2), color=(.8,.9,1), intensity=1.4))
    subpass.clear_color((.045,.060,.066,1))
    graph, lighting, stage, avatar_draw = scene.create_drawables(device,[lights,floor,avatar],subpass)
    rigs = [graph.rig(2,i) for i in range(graph.rig_count(2))]
    skin = Skeleton(rigs[0])
    return graph, lighting, stage, avatar_draw, rigs, skin


def preview(path, seed, start_worker, stop, pause, backend="auto", actions=None, config=None, zero_action=False, show_learner=False, compile_control=True):
    window = direct.Window(title="Miranda | Posture training", width=960, height=720)
    replay = None
    try:
        subpass = window.add_render_pass().add_subpass()
        graph, lighting, stage, avatar_draw, rigs, skin = posture_scene(window, subpass)
        standing_focus = np.array([0., 0., 1.07])
        camera = PreviewCamera(graph)
        focus = standing_focus.copy()
        surface, hud = Surface(window, subpass, overlay_size=Readout.size), Readout()
        place = training_device(window, backend)
        body = Body(skin.bind, braced=bool(config and config.stance))

        hud.impedance = body.braced
        hud.zero_action = zero_action
        hud.show_learner = show_learner
        actions = action_series(list(TARGETS) if actions is None else actions)
        task = actions[0]
        worlds = {task: control_world(task, window, body, 1, place, compile_control=compile_control)}
        env = worlds[task]
        advance = False
        live_noise_rng = torch.Generator(device=place).manual_seed(seed)
        torch.manual_seed(seed)
        net = Policy(env, config).to(place).eval()
        worker = start_worker(skin.bind, actions)
        generation, actor_generation, reason = 0, None, "Starting episode"
        measured = None
        rng = np.random.default_rng(seed+1)
        mode, restart = "pausing" if pause.requested.is_set() else "live", True
        latest_state, stamp, next_check = None, None, 0.
        latest, losses, weights_used, work_j = 0, (), (), None
        selected = energy_weight(path, 0. if config and config.stance else DEFAULT_ENERGY_WEIGHT)
        selected_noise = actuation_noise(path, DEFAULT_NOISE_PERCENT)
        noise_history, mean_stand, hold_j, holding_since = (), None, None, 1
        duration = run_duration(path)
        duration_history, tasks = (), ()
        poses = env.poses[0].cpu().numpy()
        matrix = skin.drive(body, poses, rigs)
        displayed_time = 0.
        while not window.should_close() and not stop.is_set():
            window.poll_events()
            if not worker.is_alive():
                if worker.exitcode:
                    raise RuntimeError(f"Training process exited with status {worker.exitcode}")
                return
            now = time.monotonic()
            if mode == "pausing" and pause.acknowledged.is_set():
                mode, reason, next_check = "paused", "Training paused", 0.
            action = hud.click(window, surface, mode)
            if action in TARGETS and not body.braced:
                chosen = toggle_action(actions, action)
                if chosen != actions:
                    actions = chosen
                    write_setting(path.with_name("training-actions.json"), list(actions))
                    worker = start_worker(skin.bind, actions)
                    stamp, measured, next_check = None, None, 0.
                    if task not in actions:
                        advance, restart = True, True
            elif isinstance(action, int):
                set_run_duration(path, action)
                next_check = 0.
            elif action in ("less", "more"):
                increment = .05 if body.braced else ENERGY_WEIGHT_STEP
                delta = increment if action == "more" else -increment
                selected = min(MAX_ENERGY_WEIGHT, max(0., round(selected + delta, 2)))
                set_energy_weight(path, selected)
            elif action in ("noise_less", "noise_more"):
                step = NOISE_STEP_PERCENT if action == "noise_more" else -NOISE_STEP_PERCENT
                selected_noise = min(MAX_NOISE_PERCENT, max(0., selected_noise + step))
                set_actuation_noise(path, selected_noise)
            elif action == "pause":
                advance = False
                pause.requested.set()
                mode, reason, restart = "pausing", "Pausing training…", False
            elif action == "resume":
                pause.requested.clear()
                mode, reason, restart = "live", "Training resumed", True
            elif action == "replay":
                mode, reason, restart = "replay", "Training paused", True

            if replay is not None and mode != "replay":
                replay.close()
                replay = None
            if advance and restart:
                task = next_preview_action(actions, task)
                if task not in worlds:
                    worlds[task] = control_world(task, window, body, 1, place, compile_control=compile_control)
                env = worlds[task]
                advance = False
            if now >= next_check or restart:
                next_check = now + .5
                try:
                    info = path.stat()
                    current = info.st_mtime_ns, info.st_ino
                except FileNotFoundError:
                    current = None
                if current is not None and current != stamp:
                    first_checkpoint = latest_state is None
                    latest_state = load(path, net, task)
                    latest = int(latest_state["generation"])
                    losses = tuple(latest_state["loss_history"])
                    weights_used = tuple(latest_state["loss_weights"])
                    noise_history = tuple(latest_state.get("loss_noise", [0.] * len(losses)))
                    duration_history = tuple(latest_state.get("loss_durations", [DEFAULT_DURATION_SECONDS] * len(losses)))
                    tasks = tuple(latest_state["loss_tasks"]) if losses else ()
                    work_j = latest_state["mean_work_j"]
                    hold_j = latest_state["mean_hold_j"]
                    holding_since = latest_state["holding_since"]
                    if first_checkpoint:
                        restart = True
                    stamp = current
                if latest_state is not None:
                    selected = energy_weight(path, latest_state["energy_weight"])
                    selected_noise = actuation_noise(path, latest_state.get("noise_percent", DEFAULT_NOISE_PERCENT))
                fallback = (latest_state or {}).get("duration_seconds", DEFAULT_DURATION_SECONDS)
                new_duration = run_duration(path, fallback)
                if new_duration != duration and mode == "live":
                    restart, reason = True, "Test run duration changed"
                duration = new_duration
            if restart:
                measured = None
                if latest_state is not None:
                    generation = latest_state["champion_id"]
                    if show_learner:
                        net.load_state_dict(latest_state["members"][0]["policy"])
                        actor_generation = latest_state["generation"]
                    else:
                        net.actor.load_state_dict(latest_state["best"])
                        actor_generation = latest_state["best_generation"]
                episode_noise = selected_noise
                if mode == "replay":
                    key = (task, generation, actor_generation, episode_noise)
                    if replay is None or key != replay_key or not replay.rewind():
                        if replay is not None:
                            replay.close()
                        replay = ReplayStream(skin.bind, task, body.braced, place.type, net.actor,
                                              net.layout["policy_interval"], episode_noise, zero_action, compile_control)
                        replay_key = key
                else:
                    env.reset(rng.uniform(-.03, .03, 2))
                    poses = env.poses[0].cpu().numpy()
                    matrix = skin.drive(body, poses, rigs)
                focus = standing_focus.copy()
                episode_start = time.monotonic()
                displayed_time = 0.
                restart = False

            if mode == "replay":
                previous_time = displayed_time
                frame_pose, displayed_time = replay.frame(time.monotonic())
                if frame_pose is not None and (frame_pose is not poses or displayed_time != previous_time):
                    poses = frame_pose
                    matrix = skin.drive(body, poses, rigs)
                    centers = poses[:, :3]
                    target_focus = (centers.min(axis=0) + centers.max(axis=0))/2
                    target_focus[2] = max(.55, target_focus[2])
                    focus += -np.expm1(-5.2 * (displayed_time-previous_time)) * (target_focus-focus)
                if replay.playback.origin is None:
                    if replay.end_reason:
                        mode, reason = "paused", replay.end_reason
                    else:
                        ready = max(0, len(replay.playback.poses)-1)*DT
                        reason = f"Buffering replay · {ready:.1f} / {replay.playback.reserve_ticks*DT:g} s"
                else:
                    reason = "Training paused · replay 1×"
            elif mode == "live":
                elapsed = max(0., now-episode_start)
                target = min(int(elapsed/DT), env.ticks+4, round(duration / DT))
                fell = False
                while env.ticks < target:
                    with torch.no_grad():
                        if env.ticks % net.layout["policy_interval"] == 0:
                            raw = net.actor(env.observe())
                            excitation = decision_target(env, torch.zeros_like(raw) if zero_action else raw)
                        _, falls = step_controlled(env, excitation, episode_noise, live_noise_rng)
                    if not env.valid[0] or falls[0]:
                        fell = True
                        break
                if env.valid[0]:
                    poses = env.poses[0].cpu().numpy()
                    matrix = skin.drive(body, poses, rigs)
                displayed_time = env.ticks*DT
                ended = reset_reason(fell, env.ticks, elapsed, duration)
                if ended:
                    reason, advance, restart = ended, True, True

            if latest_state is not None:
                if tuple(latest_state.get("actions", (latest_state["task"],))) == actions:
                    for elite, result in zip(latest_state["members"], latest_state["evaluations"]):
                        if (elite["id"], elite["best_generation"]) == (generation, actor_generation) and result:
                            measured = result.get("by_action", {}).get(task)
                            break
                mean_stand = latest_state.get("mean_action_seconds", {}).get(task)
            current_eval = (measured and measured.get("grounded_start") and measured["energy_weight"] == selected
                            and measured["noise_percent"] == selected_noise
                            and measured.get("duration_seconds", DEFAULT_DURATION_SECONDS) == duration)
            seconds = measured["seconds"] if current_eval else -1.
            score = measured["score"] if current_eval else None
            head_z = None
            if task == "crouch":
                torso = poses[body.torso]
                head_z = round(torso[2] + Rotation.from_quat(torso[3:]).apply(body.head_offset)[2], 2)
            hud.version = (generation, seconds, round(displayed_time,1), reason, mode, latest,
                           losses, weights_used, selected, work_j, noise_history, selected_noise, mean_stand,
                           hold_j, holding_since, score, duration, hud.duration_draft or duration, duration_history,
                           task, actions, head_z, tasks)
            camera.update(focus, hud.allows_orbit(window, surface))
            with direct.DrawScope(window) as frame:
                for rig in rigs:
                    rig.record(frame)
                graph.prepare_projection(frame)
                lighting.draw(frame)
                stage.draw(frame)
                avatar_draw.draw(frame, matrix)
                surface.draw(frame, hud)
            playing_replay = mode == "replay" and replay.playback.origin is not None
            frame_interval = 1/120 if playing_replay else 1/30
            time.sleep(max(0., frame_interval-(time.monotonic()-now)))

    finally:
        stop.set()
        if replay is not None:
            replay.close()
        window.wait_idle()
