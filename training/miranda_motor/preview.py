"""Interactive Hotfish playback with the original Blender skin."""

import time
from pathlib import Path

import numpy as np
import torch
from hotfish import direct, geom, pyscene
from scipy.spatial.transform import Rotation

from .rig import FLOOR
from .skin import Skin, headless_skeleton
from .transfer import RADIUS_M, REACH


def _valid(poses):
    return np.isfinite(poses).all() and (np.linalg.norm(poses[:, 3:7], axis=1) > 0.5).all()


def reach_goal(env):
    if hasattr(env, "sites"):
        return env.targets(env.task.horizon)[0, env.sites.names.index("hand.L")].detach().cpu().numpy()
    return env.extension.target[0].detach().cpu().numpy()


def marker_summary(env):
    """Show the two tracking measurements used for the single preview lane."""
    if not hasattr(env, "error_sum"):
        return ""
    mean = (env.error_sum / env.task.age).item()
    distance = (env.positions() - env.targets(env.task.age)).norm(dim=-1)[0]
    worst, index = distance.max(0)
    return (f"  mean error {100*mean:.1f} cm  "
            f"final worst {env.sites.names[index.item()]} {100*worst.item():.1f} cm")


def export_motion(checkpoint, asset, skill, level, seed, output):
    """Save one complete episode, including its initial frame, as a numeric NPZ.

    At each frame, bone_local has [translation xyz, rotation xyzw, scale xyz].
    For column vectors compute world[i] = parent_world @ bone_parent_transforms[i]
    @ local[i] using root_matrix as parent_world for each top-level bone.
    bodies holds simulator poses (xyz + xyzw) directly in world coordinates.
    """
    from .runner import inference

    path = Path(output)
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with headless_skeleton(asset) as (device, skeleton):
        env, action = inference(checkpoint, device, skill, level, seed)
        skin = Skin(env.rig, [skeleton])
        names = skeleton.joint_names
        poses, roots, locals_, rewards = [], [], [], []
        result = {"reward": 0.0, "done": False}
        while True:
            frame = env.poses[0, : len(env.rig.names)].detach().cpu().numpy().copy()
            if not _valid(frame):
                raise ValueError(f"Invalid body pose in frame {len(poses)}")
            poses.append(frame)
            roots.append(np.asarray(skin.drive(frame), dtype=np.float32).T)
            row = []
            for i in range(len(names)):
                pose = skeleton.joint_pose(i)
                row.append([*pose.translation, *pose.rotation, *pose.scale])
            locals_.append(np.asarray(row, dtype=np.float32))
            rewards.append(float(result["reward"]))
            if result["done"]:
                break
            result = action()

        with path.open("xb") as stream:
            np.savez_compressed(
                stream,
                bodies=poses,
                body_names=env.rig.names,
                body_sizes=env.rig.sizes,
                floor=FLOOR,
                support=env.rig.support if skill == 4 else np.empty((0, 3)),
                reach_target=(
                    reach_goal(env)
                    if skill == REACH
                    else np.empty(0)
                ),
                reach_radius=RADIUS_M if skill == REACH else 0.0,
                root_matrix=roots,
                bone_names=names,
                bone_parents=skeleton.joint_parents,
                bone_parent_transforms=np.asarray(skeleton.joint_parent_transforms).transpose(
                    0, 2, 1
                ),
                bone_local=locals_,
                reward=np.asarray(rewards, dtype=np.float32),
                success=bool(result["success"]),
                dt=env.dt,
                skill=skill,
                level=level,
                seed=seed,
            )
        return len(poses)


def _box(scene, size, center, color):
    material = scene.add_material("pbr").set_param("baseColorFactor", (*color, 1.0))
    shape = scene.add_apply().set(material).set(scene.add_transform().translate(*center))
    shape.then(scene.add_mesh(geom.PolygonMesh.cuboid(*size)))
    return shape


def _matrix(pose):
    world = np.eye(4)
    world[:3, :3] = Rotation.from_quat(pose[3:7]).as_matrix()
    world[:3, 3] = pose[:3]
    return world.T.tolist()


def _marker(scene, color):
    """Six radial ticks mark the 4 cm tolerance without hiding the palm."""
    marker = scene.add_parallel()
    for axis in np.eye(3):
        size = 0.006 + 0.014 * axis
        for sign in (-1, 1):
            center = sign * (RADIUS_M + 0.010) * axis
            marker.add(_box(scene, size, center, color))
    return marker


class TrackingCamera:
    """Orbit in coordinates relative to the moving subject."""
    def __init__(self, graph):
        self.graph = graph
        self.orbit = None
        self.preset = None

    def update(self, focus, offset, *, allow_input=True):
        if self.preset != offset:
            self.graph.camera(offset, (0., 0., 0.))
            distance = np.linalg.norm(offset)
            if self.orbit is None:
                self.orbit = pyscene.OrbitControl(self.graph, distance)
            else:
                # frame() ends an active drag, so only call it on a preset change.
                self.orbit.frame((0., 0., 0.), distance)
            self.preset = offset
        else:
            self.graph.camera(self.local_view)
        self.orbit.update(allow_input=allow_input)
        self.local_view = self.graph.view()
        # Hotfish returns columns. Apply the world-to-subject translation
        # only for rendering, keeping pan and zoom independent of tracking.
        view = np.array(self.local_view)
        view[3, :3] -= focus @ view[:3, :3]
        self.graph.camera(view.tolist())


class View:
    def __init__(self, device, asset, rig, skill, target=None, *, chart=False, sites=None,
                 chart_file="loss.xml"):
        self.device = device
        self.scene = scene = pyscene.Scene()
        self.pass_ = device.add_render_pass() if target is None else device.add_render_pass(target)
        self.target = target
        subpass = self.pass_.add_subpass()
        subpass.clear_color((0.044, 0.064, 0.088, 1))
        lights = scene.add_parallel()
        lights.add(
            scene.add_light("Key", direction=(-0.5, 1, -0.7), color=(1, 0.92, 0.84), intensity=3.1)
        )
        lights.add(
            scene.add_light("Fill", direction=(0.8, 0.4, -0.2), color=(0.8, 0.9, 1), intensity=1.4)
        )
        stage = scene.add_parallel()
        stage.add(_box(scene, (32, 256, 0.04), (0, 0, FLOOR - 0.02), (0.14, 0.19, 0.215)))
        # Metre markers make translational motion visible with the tracking camera.
        for y in range(-10, 5):
            stage.add(_box(scene, (6, 0.015, 0.001), (0, y, FLOOR + 0.0005), (0.29, 0.36, 0.39)))
        for x in (-1.5, 1.5):
            stage.add(_box(scene, (0.025, 200, 0.001), (x, 0, FLOOR + 0.0005), (0.22, 0.53, 0.53)))
        for center, size in rig.terrain:
            stage.add(_box(scene, size, center, (0.44, 0.35, 0.25)))
        nodes = [lights, stage, scene.load_blender(Path(asset))]
        self.boxes = False
        self.human = rig.human
        for i in range(self.human):
            color = (0.32, 0.63, 0.72) if rig.names[i].endswith(".L") else (0.36, 0.43, 0.54)
            if rig.names[i].startswith("finger"):
                color = (0.60, 0.93, 0.74)
            nodes.append(_box(scene, rig.sizes[i], (0, 0, 0), color))
        self.block = rig.object_id
        if self.block is not None:
            center, size = rig.support
            nodes.extend((_box(scene, size, center, (0.40, 0.47, 0.51)),
                          _box(scene, rig.sizes[self.block], (0, 0, 0), (0.94, 0.33, 0.04))))
        self.palm = rig.names.index("wrist.L")
        nodes.extend((_marker(scene, (1.0, 0.56, 0.04)), _marker(scene, (0.1, 0.97, 0.41))))
        self.graph, self.light, self.stage, self.avatar, *self.props = scene.create_drawables(
            device, nodes, subpass
        )
        self.skeletons = [self.graph.rig(2, i) for i in range(self.graph.rig_count(2))]
        self.skin = Skin(rig, self.skeletons)
        self.camera = TrackingCamera(self.graph) if isinstance(device, direct.Window) else None
        self.chart = None
        self.overlay = None
        if chart or sites is not None:
            from hotfish import canvas
            document = canvas.Canvas.load(Path(__file__).with_name(chart_file))
            scene_end = self.pass_.get_subpass(self.pass_.subpass_count() - 1)
            if sites is not None:
                from .target_overlay import TargetOverlay
                self.overlay = TargetOverlay(device, scene_end, sites.names)
            self.chart = canvas.CanvasRenderer(document, device, scene_end, self.pass_.add_subpass(),
                                               self.pass_.add_subpass())
        self.set_skill(skill)

    def set_skill(self, skill):
        self.object_id = self.block if skill == 4 else None
        self.goal = None
        self.focus = None
        self.side = skill in (2, 3)
        self.closeup = False

    def draw(self, poses, bindings=None, events=None, *, targets=None):
        poses = poses[: len(self.skin.centers)]
        if not _valid(poses):
            return
        if not self.boxes:
            matrix = self.skin.drive(poses)
        target = poses[self.skin.pelvis, :3].astype(float)
        target[2] = max(0.65, target[2] * 0.87)
        offset = (4.0, -1.8, 0.45) if self.side else (1.75, -4.0, 0.58)
        if self.closeup and self.object_id is not None:
            target = poses[self.object_id, :3].astype(float)
            offset = (1.0, -1.0, 0.6)
        elif self.closeup and self.goal is not None:
            target = self.goal
            offset = (0.54, -0.75, 0.41)
        self.focus = target if self.focus is None else 0.75 * self.focus + 0.25 * target
        if self.camera is None:
            self.graph.camera(self.focus + offset, self.focus)
        else:
            self.camera.update(self.focus, offset, allow_input=not self.device.mouse_buttons().left_pressed())
        with direct.DrawScope(self.device) as frame:
            if self.target is not None:
                frame.render_pass(self.pass_)
            if not self.boxes:
                for skeleton in self.skeletons:
                    skeleton.record(frame)
            if self.chart is not None:
                self.chart.update(frame, bindings, events)
            self.graph.prepare_projection(frame)
            self.light.draw(frame)
            self.stage.draw(frame)
            if self.boxes:
                for i in range(self.human):
                    self.props[i].draw(frame, _matrix(poses[i]))
            else:
                self.avatar.draw(frame, matrix)
            if self.object_id is not None:
                self.props[self.human].draw(frame)
                self.props[self.human + 1].draw(frame, _matrix(poses[self.object_id]))
            if self.goal is not None:
                inside = np.linalg.norm(self.goal - poses[self.palm, :3]) <= RADIUS_M
                world = np.eye(4)
                world[:3, 3] = self.goal
                self.props[-1 if inside else -2].draw(frame, world.T.tolist())

            if self.overlay is not None and bindings["showTargets"] and targets is not None:
                self.overlay.draw(frame, self.graph, targets())
            if self.chart is not None:
                self.chart.draw(frame)


def walking_hud(data, energy, controls):
    """Lay out the specialist controls and available selected-actor validation metrics."""
    metrics = data.get("validation", {}).get("walk", {}) if energy is not None else {}
    power = metrics.get("power_proxy")
    excess = metrics.get("upper_body_excess_m_s")
    has_power = power is not None and np.isfinite(power)
    has_excess = excess is not None and np.isfinite(excess)
    height = (42 + 21*(int(has_power) + int(has_excess))) if energy is not None else 0
    return dict(walkControls=energy is not None,
                energyText=f"Muscle cost   {energy:.2f} pts/kJ" if energy is not None else "",
                lessEnergyDisabled=energy is None or energy <= 0,
                showPower=bool(has_power), showExcess=bool(has_excess),
                powerText=f"Mean muscle power   {power / 1000:.2f} kW" if has_power else "",
                excessText=f"Excess upper-body speed   {excess:.2f} m/s" if has_excess else "",
                excessY=40 + 21*int(has_power), walkHeight=height,
                controlsY=184+height, panelHeight=(260 if controls else 190)+height)


def imitation_stage(data):
    from .imitate import STAGES
    # A completed latest.pt points one stage beyond the last training prefix.
    phase, ticks, _ = STAGES[min(data.get("stage", 0), len(STAGES)-1)]
    return phase.replace("_", " ").title(), ticks


def preview(checkpoint, asset, skill, level, seed, *, watch_run=None, backend="auto", myodyssey=False,
            terrain="flat", imitation=False):
    """Play the selected skill; a watched run publishes new actors every update."""
    from .course import course_for, NAMES
    from .dashboard import LossHistory, REFRESH_SECONDS, TrainingService
    from .marker_policy import MarkerAgent, SCHEMA as MARKER_SCHEMA
    from .imitate import KIND
    from .tasks import STAND, WALK
    from .runner import load, policy_step, controller_step, simulator_for, checkpoint_agent
    from .world import Simulator

    if not Path(asset).is_file():
        raise FileNotFoundError(f"Preview requires the Blender asset at {asset}")
    if myodyssey:
        if __package__ == "miranda_motor":
            from myodyssey_adapter.controller import Controller, weights_path
        else:
            from ..myodyssey_adapter.controller import Controller, weights_path
        checkpoint = weights_path(checkpoint)
    checkpoint = Path(checkpoint) if checkpoint is not None else None
    latest = checkpoint if checkpoint is not None else watch_run / "latest.pt"
    run = watch_run or latest.parent
    specialist = not myodyssey and latest.name == "walking.pt"
    follow = not myodyssey and (watch_run is not None or latest.name == "latest.pt" or specialist)
    if watch_run and not latest.exists():
        checkpoint = None
    track = not myodyssey and (follow or (run / "train.jsonl").exists())
    history = LossHistory(run) if track else None
    requested = skill, level

    def command(data):
        if imitation:
            return (WALK if requested[0] is None else requested[0], requested[1] or 0.)
        if watch_run is None and requested[0] is None:
            return STAND, requested[1] or 0.
        state = data.get("course", {})
        course = course_for(state.get("mode", "markers" if data.get("schema") == MARKER_SCHEMA else "base"))
        if state:
            course.restore(state)
        return tuple(current if override is None else override
                     for current, override in zip(course.current, requested))

    def stamp(path):
        stat = path.stat()
        return stat.st_ino, stat.st_mtime_ns, stat.st_size

    loaded = stamp(checkpoint) if checkpoint == latest else None
    if myodyssey:
        data = {}
    elif checkpoint is None:
        torch.manual_seed(seed if imitation else 713)
        agent, data = MarkerAgent(), {"schema": MARKER_SCHEMA}
    else:
        agent, data = checkpoint_agent(checkpoint)
    imitation = imitation or data.get("kind") == KIND
    skill, level = command(data)
    replay = imitation and skill == WALK and level == 0.
    update = data.get("update", 0)
    label = f"Myodyssey on Miranda ({terrain})" if myodyssey else "Miranda"
    title = (f"{label}  |  {NAMES[skill] if watch_run is None else 'Live training'}  |  "
             "Middle drag orbit    Shift+drag pan    Scroll zoom    Home recenter    "
             "Space pause    R restart    V view    G grip    B boxes    Esc exit")
    window = direct.Window(title=title, width=1024, height=768)
    try:
        world = Simulator if myodyssey else simulator_for(agent)
        env = world(window, 1, seed=seed, terrain=terrain, backend=backend, noise=0. if replay else .005)
        if myodyssey:
            controller = Controller(env, checkpoint, skill, level)
            action = controller_step(env, controller.action)
        else:
            action = policy_step(env, agent.actor.to(env.place).eval())
        def reset_trial():
            if replay:
                env.seed(data.get("seed", seed))
            env.reset([0], [skill], [level])

        env.seed(seed)
        reset_trial()
        sites = getattr(env, "sites", None)
        view = View(window, asset, env.rig, skill, chart=track, sites=sites)

        def current_targets():
            return env.targets(env.task.age)[0].detach().cpu().numpy()

        if skill == REACH:
            view.goal = reach_goal(env).copy()
        service = None
        if track and (watch_run or specialist or (run / "latest.pt").is_file()):
            service = TrainingService(run, backend, walking=specialist, imitation=imitation, seed=seed)
        energy = None
        if specialist:
            from .walk_settings import DEFAULT_WALK_ENERGY, adjust_energy, read_energy
            energy = read_energy(run, data.get("walk_energy", DEFAULT_WALK_ENERGY))

            def change_energy(delta):
                nonlocal energy, next_history
                energy = adjust_energy(run, delta, energy)
                next_history = 0.

        events = None
        if service:
            events = {"startTraining": service.start, "stopTraining": service.stop}
            if specialist:
                events.update(lessEnergy=lambda: change_energy(-.05), moreEnergy=lambda: change_energy(.05))
            if watch_run:
                service.start()
        next_refresh = time.monotonic() + REFRESH_SECONDS
        next_history = 0.
        # The canvas writes the checkbox directly. Keep its value across
        # journal refreshes, trial resets and checkpoint reloads.
        bindings = dict(showChart=track, controls=bool(service), hasTargets=sites is not None, targetY=16,
                        showTargets=False, panelHeight=0, showImitation=replay and track,
                        fullWalk=watch_run is None)
        paused = False
        next_tick = time.monotonic()
        restart_at = None
        while not window.should_close():
            now = time.monotonic()
            window.poll_events()
            # Keep one actor throughout each scored replay. Pick up the
            # newest selected weights just before resetting the fixed start.
            refresh = (restart_at is not None and now >= restart_at and not paused
                       if imitation else now >= next_refresh)
            if follow and refresh:
                next_refresh = now + REFRESH_SECONDS
                if latest.exists() and (published := stamp(latest)) != loaded:
                    data = load(latest, agent)
                    update = data["update"]
                    loaded = published
                    new_skill, new_level = command(data)
                    if (new_skill, new_level) != (skill, level):
                        skill, level = new_skill, new_level
                        view.set_skill(skill)
                        reset_trial()
                        if skill == REACH:
                            view.goal = reach_goal(env).copy()
                        restart_at = None
                        next_tick = now
                    next_history = 0.
            if history is not None and now >= next_history:
                next_history = now + 1.
                if service:
                    service.refresh()
                history.poll()
                progress = (f"Pretraining {data['pretrain_update']}/{data['settings']['pretrain_steps']}"
                            if data.get("phase") == "marker_pretrain" else f"Model {update}")
                label = f"{NAMES[skill].title()}  ·  Level {level:g}  ·  {progress}"
                if replay:
                    phase, ticks = imitation_stage(data)
                    model = "Best" if latest.name == "best.pt" else "Model"
                    label = f"{phase}  ·  {ticks} ticks  ·  {model} {update}" if loaded else "Preparing walk imitation"
                bindings.update(history.bindings(label, None if specialist else NAMES[skill], level))
                if specialist:
                    energy = read_energy(run, data.get("walk_energy", DEFAULT_WALK_ENERGY))
                bindings.update(walking_hud(data, energy, bool(service)))
                if replay:
                    bindings["controlsY"] += 78
                    bindings["panelHeight"] += 78
                if bindings["showValidation"]:
                    bindings["controlsY"] += 116
                    bindings["panelHeight"] += 116
                bindings["targetY"] = 24 + bindings["panelHeight"]

            for event in window.input_events():
                key = event.data
                if not isinstance(key, direct.KeyEvent) or key.action != direct.KeyAction.PRESS:
                    continue
                if key.key == direct.Key.ESCAPE:
                    return
                if key.key == direct.Key.SPACE:
                    paused = not paused
                    next_tick = now
                if key.key == direct.Key.R:
                    restart_at = now
                if key.key == direct.Key.V:
                    view.side = not view.side
                if key.key == direct.Key.HOME:
                    view.camera.preset = None
                if key.key == direct.Key.G:
                    view.closeup = not view.closeup
                if key.key == direct.Key.B:
                    view.boxes = not view.boxes
            if restart_at is not None and now >= restart_at and not paused:
                reset_trial()
                if skill == REACH:
                    view.goal = reach_goal(env).copy()
                restart_at = view.focus = None
                next_tick = now
            for _ in range(4):
                if paused or restart_at is not None or now < next_tick:
                    break
                result = action()
                next_tick += env.dt
                prefix = replay and not bindings["fullWalk"] and result["tick"] >= imitation_stage(data)[1]
                if result["done"] or prefix:
                    verdict = f"success {bool(result['success'])}" if result["done"] else "prefix replay"
                    print(
                        f"{label}  {NAMES[skill]}  {result['tick'] * env.dt:.2f} s  "
                        f"forward {env.state['forward'].item():+.2f} m  {verdict}"
                        f"{marker_summary(env)}",
                        flush=True,
                    )
                    restart_at = time.monotonic() + 0.55
            if service:
                bindings.update(serviceStatus=service.status, startDisabled=not service.can_start,
                                stopDisabled=service.status != "Running")
            view.draw(env.poses[0].detach().cpu().numpy(), bindings, events, targets=current_targets)
            time.sleep(max(0.0, 1 / 45 - (time.monotonic() - now)))
    finally:
        window.wait_idle()
