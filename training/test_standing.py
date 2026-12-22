"""Run with python -m unittest training.test_standing in the 3.14 environment."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import tempfile
import multiprocessing as mp
from types import SimpleNamespace
import threading
import time
import unittest
from unittest.mock import patch

import numpy as np
import torch
from hotfish import direct, pyscene, tensor
from scipy.spatial.transform import Rotation

from . import learn
from .body import Body, Crouching, HoldingCost, DT, Standing, joint_work_joules, perturb_excitation
from .learn import PauseControl, energy_weight, import_legacy, set_energy_weight, actuation_noise, set_actuation_noise, previous_layout, load
from .ppo import Policy, gae, rollout, update
from .preview import Readout, next_preview_action, reset_reason, toggle_action
from .rig import ASSET, Skeleton, load_landmarks


class StandingTests(unittest.TestCase):
    def test_motor_noise_is_bounded_seeded_and_independent_of_policy_commands(self):
        excitation = torch.full((4, 4096), .5)
        generator = torch.Generator().manual_seed(91)
        original_state = generator.get_state()
        self.assertIs(perturb_excitation(excitation, 0., generator), excitation)
        self.assertTrue(torch.equal(original_state, generator.get_state()))
        outputs = perturb_excitation(excitation, 1., generator, paired=True)
        torch.testing.assert_close(outputs[:2], outputs[2:], rtol=0, atol=0)
        self.assertFalse(torch.equal(outputs[0], outputs[1]))
        self.assertAlmostEqual((outputs-excitation).std().item(), .01, delta=.0004)
        generator.set_state(original_state)
        self.assertTrue(torch.equal(outputs, perturb_excitation(excitation, 1., generator, paired=True)))
        self.assertTrue((excitation == .5).all())
        edges = torch.tensor([0., 1.]).expand(400, -1)
        perturbed = perturb_excitation(edges, 10., generator)
        self.assertTrue(((perturbed >= 0) & (perturbed <= 1)).all())

    def test_noise_setting_persists_and_validates_range(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"controller.pt"
            self.assertEqual(actuation_noise(path, 1.), 1.)
            for level in (0., .5, 10.):
                set_actuation_noise(path, level)
                self.assertEqual(actuation_noise(path, 1.), level)
            for invalid in (-1, 11, True, "1", float("nan")):
                path.with_name("actuation-noise.json").write_text(json.dumps(invalid))
                with self.assertRaises(ValueError):
                    actuation_noise(path, 1.)

    def test_joint_work_counts_driving_braking_and_angle_wrap(self):
        before = torch.tensor([[0., 0., torch.pi-.01, 1.]])
        after = torch.tensor([[.2, .3, -torch.pi+.01, 1.]])
        torque = torch.tensor([[10., -20., 50., 90.]])
        torch.testing.assert_close(joint_work_joules(torque, before, after), torch.tensor([9.]))
        np.testing.assert_array_equal(joint_work_joules(torque, before, before), [0.])

    def test_static_arm_and_spine_support_cost(self):
        body = Body(load_landmarks(direct.Device(graphics=True)))
        cost = HoldingCost(body, "cpu")
        pose = np.column_stack((body.centers, body.rest_rotation.as_quat()))

        def rotate_about(poses, bodies, anchor, rotation):
            poses[bodies, :3] = anchor + rotation.apply(poses[bodies, :3] - anchor)
            poses[bodies, 3:] = (rotation * Rotation.from_quat(poses[bodies, 3:])).as_quat()

        # Rotate each unsupported arm about its shoulder. Compare identical
        # activation and zero joint travel in all three frozen poses.
        arms_down, arms_out = pose.copy(), pose.copy()
        arms = []
        for index, hand in zip(cost.indices[1::2].tolist(), body.hands):
            _, _, upper = body.joints[index]
            arm = [upper, body.joints[index+1][2], hand]
            arms.extend(arm)
            anchor = body.anchors[index]
            offset = np.average(body.centers[arm], axis=0, weights=body.masses[arm])-anchor
            for poses, direction in ((arms_down, [0, 0, -1]), (arms_out, [np.sign(anchor[0]), 0, 0])):
                rotation, _ = Rotation.align_vectors([direction], [offset/np.linalg.norm(offset)])
                rotate_about(poses, arm, anchor, rotation)
        lean = arms_down.copy()
        tilt = Rotation.from_euler("x", 20, degrees=True)
        spine = body.anchors[0]
        rotate_about(lean, [1, *arms], spine, tilt)
        for index, hand in zip(cost.indices[1::2].tolist(), body.hands):
            shoulder = spine + tilt.apply(body.anchors[index]-spine)
            rotate_about(lean, [body.joints[index][2], body.joints[index+1][2], hand], shoulder, tilt.inv())
        poses = torch.tensor(np.stack((arms_down, arms_out, lean)), dtype=torch.float32)
        pulls = torch.full((3, len(body.joints)), .05)
        loads = cost.gravity_load(poses)
        watts = cost.power(pulls, pulls, loads)
        self.assertGreater(watts[1], watts[0])
        self.assertGreater(watts[2], watts[0])
        # Symmetric arms cancel at the spine but each shoulder supports its own load.
        self.assertTrue((loads[0][1, 1::2] > 5).all())
        self.assertTrue((loads[0][0, 1::2] < .001).all())
        self.assertGreater(loads[0][2, 0], loads[0][0, 0])
        # More co-contraction at the same net torque increases the holding cost.
        self.assertTrue((cost.power(2*pulls, 2*pulls, loads) > watts).all())

    def test_episode_charges_terminal_work_once_and_can_change_ranking(self):
        env = SimpleNamespace(batch=2, place=torch.device("cpu"), reset=lambda _: None,
                              observe=lambda: torch.zeros(2, 1), valid=torch.ones(2, dtype=torch.bool))
        count = 0

        def step(_):
            nonlocal count
            count += 1
            work = 100. if count == 1 else 200.
            env.work_j = torch.tensor([work, 2*work])
            env.hold_j = torch.tensor([10., 20.])
            return torch.tensor([0., DT]), torch.tensor([True, count >= 2])

        env.step = step
        actor = torch.nn.Identity()
        result, _ = rollout(env, SimpleNamespace(actor=actor), (), .5, lambda: True, champion=actor)
        torch.testing.assert_close(result.work_j, torch.tensor([100., 600.]))
        torch.testing.assert_close(result.hold_j, torch.tensor([10., 40.]))
        torch.testing.assert_close(result.fitness(0), torch.tensor([0., DT]))
        torch.testing.assert_close(result.fitness(.5), torch.tensor([-.055, DT-.32]))
        self.assertNotEqual(result.fitness(0).argmax(), result.fitness(.5).argmax())

    def test_ppo_holds_targets_and_charges_a_fall_once_per_episode(self):
        env = SimpleNamespace(batch=2, place=torch.device("cpu"), reset=lambda _: None,
                              valid=torch.ones(2, dtype=torch.bool), observe=lambda: torch.zeros(2, 3),
                              work_j=torch.zeros(2), hold_j=torch.full((2,), 100.))
        policy = Policy(SimpleNamespace(observe=env.observe, body=SimpleNamespace(actions=2, joints=[])))
        for parameter in policy.critic.parameters():
            torch.nn.init.zeros_(parameter)
        commands = []

        def step(excitation):
            commands.append(excitation.clone())
            return torch.full((2,), DT), torch.tensor([True, len(commands) >= 5])

        env.step = step
        result, batch = rollout(env, policy, (), 10., lambda: True, generator=torch.Generator().manual_seed(2))
        _, _, _, returns, _ = batch
        self.assertEqual(len(returns), 3)
        for command in commands[1:4]:
            torch.testing.assert_close(command, commands[0])
        self.assertFalse(torch.equal(commands[4], commands[0]))
        torch.testing.assert_close(returns[[0, 2]], torch.full((2,), -2. - .5*DT))
        torch.testing.assert_close(result.hold_j, torch.tensor([100., 500.]))

    def test_advantages_stop_at_each_environments_terminal_step(self):
        rewards = torch.tensor([[1., 1.], [2., 2.], [0., 3.]])
        values = torch.tensor([[.1, .1], [.2, .2], [9., .3]])
        continuing = torch.tensor([[True, True], [False, True], [False, False]])
        advantages = gae(rewards, values, continuing, gamma=.5, lam=1.)
        torch.testing.assert_close(advantages + values, torch.tensor([[2., 2.75], [2., 3.5], [0., 3.]]))

    def test_ppo_updates_actor_critic_and_exploration(self):
        generator = torch.Generator().manual_seed(12)
        obs = torch.randn(32, 3, generator=generator)
        env = SimpleNamespace(observe=lambda: obs, body=SimpleNamespace(actions=2, joints=[]))
        policy = Policy(env)
        before = {key: p.detach().clone() for key, p in policy.named_parameters()}
        optimizer = torch.optim.Adam(policy.parameters(), lr=3e-4)
        with torch.no_grad():
            mean = policy.actor(obs)
            noise = torch.randn(mean.shape, generator=generator)
            actions = mean + noise * policy.log_std.exp()
            logp = policy.log_probability(mean, actions)
            returns = policy.value(obs) + 1.
        batch = (obs, actions, logp, returns, noise[:, 0])
        loss = update(policy, optimizer, batch, generator, lambda: True)
        self.assertTrue(np.isfinite(loss))
        params = dict(policy.named_parameters())
        for key in ("actor.2.weight", "critic.2.weight", "log_std"):
            self.assertFalse(torch.equal(params[key], before[key]))
            self.assertEqual(optimizer.state[params[key]]["step"].item(), 4)

    def test_legacy_champion_matches_numpy_actor(self):
        rng = np.random.default_rng(17)
        obs = rng.normal(size=(3, 5)).astype("f")
        full_obs = torch.cat((torch.from_numpy(obs), torch.ones(3, 4)), dim=1)
        env = SimpleNamespace(observe=lambda: full_obs, body=SimpleNamespace(actions=2, joints=[]))
        policy = Policy(env)
        w, b, v, c = [rng.uniform(-.3, .3, shape).astype("f") for shape in ((5, 24), 24, (24, 2), 2)]
        expected = np.tanh(obs @ w + b) @ v + c
        state = {}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"controller.npz"
            np.savez(path, layout=json.dumps(previous_layout(policy)), best=np.concatenate([x.ravel() for x in (w,b,v,c)]),
                     generation=12)
            import_legacy(path, policy, state)
        torch.testing.assert_close(policy.actor(full_obs), torch.from_numpy(expected))
        self.assertEqual(state["generation"], 12)

    def test_old_ppo_preserves_actor_critic_and_champion_on_sensor_expansion(self):
        base = torch.randn(2, 5)
        full = torch.cat((base, torch.rand(2, 4)), dim=1)
        body = SimpleNamespace(actions=2, joints=[])
        old = Policy(SimpleNamespace(observe=lambda: base, body=body))
        new = Policy(SimpleNamespace(observe=lambda: full, body=body))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"controller.pt"
            torch.save(dict(format="ppo-1", layout=previous_layout(new), policy=old.state_dict(),
                            best=old.actor.state_dict()), path)
            state = load(path, new)
        new.load_state_dict(state["policy"])
        torch.testing.assert_close(new.actor(full), old.actor(base))
        torch.testing.assert_close(new.value(full), old.value(base))
        new.actor.load_state_dict(state["best"])
        torch.testing.assert_close(new.actor(full), old.actor(base))

    def test_shoulder_migration_keeps_old_actions_and_discards_stale_scores(self):
        names = ["spine05"]
        for side in ("L", "R"):
            names.extend(f"{part}.{side}" for part in
                         ("upperleg01", "lowerleg01", "foot", "shoulder01", "upperarm01", "lowerarm01"))
        old_names = [name for name in names if not name.startswith("shoulder01.")]
        def policy_for(joints):
            body = SimpleNamespace(actions=2*len(joints), joints=[(name, 0, 1) for name in joints])
            return Policy(SimpleNamespace(observe=lambda: torch.zeros(1, 43+8*len(joints)), body=body))
        old, new = policy_for(old_names), policy_for(names)
        full = torch.randn(3, 147)
        keep = [names.index(n) for n in old_names]
        muscles = [2*i+j for i in keep for j in (0, 1)]
        root, angle, rate, feet, active, goal, strain, tension = full.split((11,13,13,14,26,18,26,26), dim=1)
        source = torch.cat((root, angle[:, keep], rate[:, keep], feet, active[:, muscles], goal,
                            strain[:, muscles], tension[:, muscles]), dim=1)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"controller.pt"
            torch.save(dict(format="ppo-2", layout=dict(old.layout, version=2), policy=old.state_dict(),
                            best=old.actor.state_dict(), champion_eval={"score": 30.}), path)
            migrated = load(path, new)
        self.assertIsNone(migrated["champion_eval"])
        new.load_state_dict(migrated["policy"])
        torch.testing.assert_close(new.value(full), old.value(source))
        torch.testing.assert_close(new.actor(full)[:, muscles], old.actor(source))
        new.actor.load_state_dict(migrated["best"])
        torch.testing.assert_close(new.actor(full)[:, muscles], old.actor(source))
        for side in ("L", "R"):
            j = 2*names.index("shoulder01."+side)
            torch.testing.assert_close(new.actor(full)[:, j:j+2], torch.full((3, 2), -1.))

    def test_shoulders_can_move_both_arms_inward_or_outward(self):
        device = direct.Device(graphics=True)
        body = Body(load_landmarks(device))
        env = Standing(device, body, 2)
        indices = [i for i, (name, _, _) in enumerate(body.joints) if name.startswith("shoulder01.")]
        action = torch.full((2, body.actions), .25)
        for i in indices:
            action[:, 2*i:2*i+2] = torch.tensor([[1., 0.], [0., 1.]])
        for _ in range(20):
            env.step(action)
        positions = env.poses[:, body.hands, 0] - env.poses[:, :1, 0]
        self.assertTrue((positions[0].abs()+.04 < positions[1].abs()).all())
        self.assertTrue((env.joint[0, indices, 0] > env.joint[1, indices, 0]).all())

    def test_weight_zero_survives_restart(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"controller.pt"
            self.assertEqual(energy_weight(path, .5), .5)
            set_energy_weight(path, 0.)
            self.assertEqual(energy_weight(path, .5), 0.)

    def test_preview_episode_boundaries(self):
        self.assertIsNone(reset_reason(False, 119, 2-DT, 2))
        self.assertEqual(reset_reason(False, 120, 1.99, 2), "Reset after 2 seconds")
        self.assertEqual(reset_reason(False, 2, 1., 1), "Reset after 1 second")
        self.assertEqual(reset_reason(False, 600, 30), "Reset after 30 seconds")
        self.assertEqual(reset_reason(True, 2, .04), "Reset after fall")

    def test_action_checkboxes_and_preview_cycle(self):
        hud = Readout()
        size = SimpleNamespace(width=960, height=720)
        window = SimpleNamespace(window_size=lambda: size)
        surface = SimpleNamespace(canvas_extent=(960, 720))

        def click(x):
            point = SimpleNamespace(x=x, y=48)
            window.pointer_events = lambda: [SimpleNamespace(type=kind, position=point)
                                             for kind in (direct.PointerEventType.PRESS, direct.PointerEventType.RELEASE)]
            return hud.click(window, surface, "live")

        both = ("standing", "crouch")
        self.assertEqual(click(80), "standing")
        self.assertEqual(click(210), "crouch")
        self.assertEqual(toggle_action(both, click(80)), ("crouch",))
        self.assertEqual(toggle_action(("crouch",), click(210)), ("crouch",))
        self.assertEqual(toggle_action(("crouch",), click(80)), both)
        self.assertEqual(next_preview_action(both, "standing"), "crouch")
        self.assertEqual(next_preview_action(both, "crouch"), "standing")
        self.assertEqual(next_preview_action(("standing",), "crouch"), "standing")
        with tempfile.TemporaryDirectory() as directory:
            path, _ = learn.cohort_paths(Path(directory))
            self.assertEqual(learn.training_actions(path), both)
            learn.write_setting(path.with_name("training-actions.json"), ["crouch"])
            self.assertEqual(learn.training_actions(path), ("crouch",))

    def test_all_selected_commands_feed_the_same_ppo_update_and_comparison(self):
        class TestWorld:
            goal = 0
            max_reward_per_second = 1.
            def __init__(self, device, body, batch, place):
                self.batch, self.place, self.body = batch, place, body
                self.valid = torch.ones(batch, dtype=torch.bool)
                self.work_j = self.hold_j = torch.zeros(batch)
            def reset(self, tilts):
                pass
            def observe(self):
                return torch.full((self.batch, 3), float(self.goal))
            def step(self, action):
                return torch.full((self.batch,), DT*self.max_reward_per_second), ~self.valid

        class CrouchWorld(TestWorld):
            goal = 1
            max_reward_per_second = 2.5

        seen = []
        def update(policy, optimizer, batch, generator, ready):
            seen.append(batch[0][:, 0].unique(return_counts=True))
            return original(policy, optimizer, batch, generator, ready)

        original = learn.update
        with (tempfile.TemporaryDirectory() as directory, patch.object(learn.direct, "Device"),
              patch.dict(learn.TARGETS, standing=TestWorld, crouch=CrouchWorld),
              patch.object(learn, "Body", return_value=SimpleNamespace(actions=2, joints=[])),
              patch.object(learn, "update", side_effect=update)):
            path = Path(directory)/"cohort.pt"
            learn.set_run_duration(path, 1)
            for selection in (("standing", "crouch"), ("crouch",)):
                learn.train({}, path, 1, 7, 1, threading.Event(), backend="cpu", task=selection)
                state = torch.load(path, weights_only=True, map_location="cpu")
                self.assertEqual(tuple(state["actions"]), selection)
                self.assertEqual(list(state["champion_eval"]["by_action"]), list(selection))
                self.assertAlmostEqual(state["champion_eval"]["score"], 1 if len(selection)==2 else 2.5, places=5)
            self.assertEqual(state["generation"], 2)
            self.assertEqual(state["loss_tasks"], ["standing+crouch", "crouch"])
            self.assertEqual(seen[0][0].tolist(), [0., 1.])
            self.assertEqual(seen[0][1][0], seen[0][1][1])
            self.assertEqual(seen[1][0].tolist(), [1.])

    def test_grounded_reset_and_crouch_objective(self):
        device = direct.Device(graphics=True)
        scene = pyscene.Scene()
        avatar = scene.load_blender(ASSET)
        graph, _ = scene.create_drawables(device, [avatar], device.add_render_pass(device.allocate_image(8, 8)))
        rigs = [graph.rig(0, i) for i in range(graph.rig_count(0))]
        skin = Skeleton(rigs[0])
        body = Body(skin.bind)
        env = Crouching(device, body, 3)
        env.reset(((0., 0.), (.035, -.035), (-.035, .035)))
        for pose in env.poses:
            # Check the deformed shoe vertices after applying the preview's world transform.
            matrix = np.array(skin.drive(body, pose.numpy(), rigs)).T
            shoes = rigs[-1]
            frame = device.draw_context()
            shoes.record(frame)
            buffer, offset, size = shoes.deformed_vertices(frame, 0, "position")
            shape = (size//12, 3)
            vertices = tensor.input("vertices", shape)
            copy = tensor.compile(device, [vertices], [vertices])
            output = tensor.Tensor(device, shape, host_visible=True)
            copy.record(frame, [tensor.TensorView(buffer, shape, offset=offset)], [output.view])
            frame.submit().wait()
            points = np.frombuffer(output.view.buffer.get_data(), np.float32).reshape(-1, 3)
            world = points @ matrix[:3, :3].T + matrix[:3, 3]
            for side in (-1, 1):
                self.assertAlmostEqual(world[points[:, 0]*side > 0, 2].min(), 0., delta=.001)
            for foot in body.feet:
                self.assertAlmostEqual(pose[foot, 2].item() - body.half_sizes[foot][2], 0., places=6)

        env.reset()
        standing, fell = env.task_reward(env.poses[:, 0, :3])
        self.assertFalse(fell.any())
        # Lower the pelvis and head below the standing task's fall threshold.
        env.poses[:, :2, 2] -= .48
        lowered, fell = env.task_reward(env.poses[:, 0, :3])
        self.assertFalse(fell.any())
        self.assertTrue((lowered > standing).all())
        env.poses[:, body.hands[0], 2] = .025
        rejected, fell = env.task_reward(env.poses[:, 0, :3])
        self.assertTrue(fell.all())
        self.assertTrue((rejected == 0).all())

    def test_duration_slider_previews_then_commits_once(self):
        hud = Readout()
        surface = SimpleNamespace(canvas_extent=(960, 720))
        window = SimpleNamespace(window_size=lambda: SimpleNamespace(width=480, height=360))
        left, y, right = hud.slider_track
        y += hud.header_height

        def pointer(kind, x):
            event = SimpleNamespace(type=kind, position=SimpleNamespace(x=x/2, y=y/2))
            window.pointer_events = lambda: [event]
            return hud.click(window, surface, "paused")

        events = direct.PointerEventType
        self.assertIsNone(pointer(events.PRESS, left))
        self.assertEqual(hud.duration_draft, 1)
        self.assertIsNone(pointer(events.MOVE, right+50))
        self.assertEqual(hud.duration_draft, 120)
        self.assertIsNone(pointer(events.CANCEL, right))
        self.assertIsNone(hud.duration_draft)
        pointer(events.PRESS, right)
        self.assertEqual(pointer(events.RELEASE, left-50), 1)
        self.assertIsNone(hud.duration_draft)

    def test_duration_setting_persists_and_validates_range(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"controller.pt"
            self.assertEqual(learn.run_duration(path), 30)
            for seconds in (1, 42, 120):
                learn.set_run_duration(path, seconds)
                self.assertEqual(learn.run_duration(path), seconds)
            for invalid in (0, 121, 1.5, True, "40", float("nan")):
                path.with_name("duration-seconds.json").write_text(json.dumps(invalid))
                with self.assertRaises(ValueError):
                    learn.run_duration(path)

    def test_pause_releases_worker_on_resume_or_shutdown(self):
        ctx = mp.get_context("spawn")
        for shutdown in (False, True):
            with self.subTest(shutdown=shutdown):
                pause, stop = PauseControl(ctx), ctx.Event()
                pause.requested.set()
                result = []
                worker = threading.Thread(target=lambda: result.append(pause.wait(stop)))
                worker.start()
                try:
                    self.assertTrue(pause.acknowledged.wait(2))
                    self.assertTrue(worker.is_alive())
                    if shutdown:
                        stop.set()
                    else:
                        pause.requested.clear()
                    worker.join(2)
                    self.assertEqual(result, [not shutdown])
                    self.assertFalse(pause.acknowledged.is_set())
                finally:
                    stop.set()
                    worker.join(2)

    def test_setting_edits_reassess_while_paused_and_supersede_a_challenge(self):
        class TestWorld:
            label = "Standing"
            max_reward_per_second = 1.
            def __init__(self, device, body, batch, place):
                self.batch, self.place, self.body = batch, place, body
                self.valid = torch.ones(batch, dtype=torch.bool)

            def reset(self, tilts):
                self.action = torch.zeros(self.batch, 2)

            def observe(self):
                return torch.zeros(self.batch, 3)

            def step(self, action):
                self.work_j = (action - self.action).abs().sum(1)
                self.hold_j = action.sum(1)
                self.action = action
                return self.hold_j * DT, ~self.valid

        ctx = mp.get_context("spawn")
        pause, stop = PauseControl(ctx), ctx.Event()
        pause.requested.set()
        solo, paired, training_limits = [], [], []
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"cohort.pt"

            learn.set_run_duration(path, 1)

            def observe_rollout(env, policy, *args, **kwargs):
                if policy is None:
                    solo.append((kwargs["noise_percent"], kwargs["duration_seconds"]))
                elif kwargs.get("champion") is not None:
                    paired.append((kwargs["noise_percent"], kwargs["duration_seconds"]))
                    if len(paired) == 1:
                        set_actuation_noise(path, 3.)
                        learn.set_run_duration(path, 3)
                else:
                    training_limits.append(kwargs["duration_seconds"])
                    if len(training_limits) == 1:
                        learn.set_run_duration(path, 1)
                        time.sleep(.2)  # Allow the worker’s settings poll to see the edit.
                return rollout(env, policy, *args, **kwargs)

            def wait_for_score(weight, noise, duration=1):
                deadline = time.monotonic() + 15
                while time.monotonic() < deadline:
                    if worker.done():
                        worker.result()
                        self.fail("Trainer exited before reassessment")
                    if path.exists():
                        state = torch.load(path, weights_only=True, map_location="cpu")
                        current = state.get("champion_eval") or {}
                        if (current.get("energy_weight"), current.get("noise_percent"),
                                current.get("duration_seconds")) == (weight, noise, duration):
                            return state
                    time.sleep(.02)
                self.fail("Timed out waiting for champion reassessment")

            with (patch.object(learn.direct, "Device"), patch.dict(learn.TARGETS, standing=TestWorld),
                  patch.object(learn, "Body", return_value=SimpleNamespace(actions=2, joints=[])),
                  patch.object(learn, "rollout", side_effect=observe_rollout), ThreadPoolExecutor(1) as pool):
                worker = pool.submit(learn.train, {}, path.with_name("controller.pt"), 2, 7, 1, stop, pause, "cpu")
                try:
                    initial = wait_for_score(.5, 1.)
                    set_energy_weight(path, 2.)
                    weighted = wait_for_score(2., 1.)
                    expected = initial["score"] - 1.5*initial["champion_eval"]["energy_j"]/1000
                    self.assertAlmostEqual(weighted["score"], expected)
                    self.assertEqual(solo, [(1., 1)])
                    set_actuation_noise(path, 2.)
                    wait_for_score(2., 2.)
                    learn.set_run_duration(path, 2)
                    changed = wait_for_score(2., 2., 2)
                    self.assertEqual(solo, [(1., 1), (2., 1), (2., 2)])
                    self.assertAlmostEqual(changed["seconds"], 2.)
                    self.assertTrue(pause.acknowledged.is_set())
                    self.assertEqual(changed["generation"], initial["generation"])
                    self.assertEqual(changed["loss_history"], initial["loss_history"])
                    self.assertTrue(torch.equal(changed["torch_rng"], initial["torch_rng"]))
                    for a, b in zip(initial["members"], changed["members"]):
                        for key in a["policy"]:
                            torch.testing.assert_close(a["policy"][key], b["policy"][key])
                    pause.requested.clear()
                    worker.result(timeout=15)
                finally:
                    stop.set()
                    pause.requested.clear()
            saved = torch.load(path, weights_only=True, map_location="cpu")
            self.assertEqual(training_limits, [2, 1])
            self.assertEqual(paired, [(2., 1), (3., 3)])
            self.assertEqual(saved["loss_durations"], [1])
            self.assertEqual(saved["duration_seconds"], 3)
            self.assertAlmostEqual(saved["mean_stand_s"], 1.)
            self.assertAlmostEqual(saved["seconds"], 3., places=5)
            self.assertEqual(saved["champion_eval"]["noise_percent"], 3.)
            self.assertEqual(saved["loss_noise"], [2.])
            self.assertEqual(saved["generation"], 1)

    def test_shared_goal_input_preserves_legacy_actor_critic_and_adam(self):
        body = SimpleNamespace(actions=4, joints=[("hip", 0, 1), ("knee", 1, 2)])
        obs = torch.randn(2, 59)
        old = Policy(SimpleNamespace(body=body, observe=lambda: obs))
        optimizer = torch.optim.Adam(old.parameters())
        (old.actor(obs).sum()+old.value(obs).sum()).backward()
        optimizer.step()
        source = dict(policy=old.state_dict(), best=old.actor.state_dict(), optimizer=optimizer.state_dict())
        learn.add_crouch_input(source, old)
        col = obs.shape[1]-2*body.actions
        expanded = torch.cat((obs[:, :col], torch.zeros(2, 1), obs[:, col:]), dim=1)
        new = Policy(SimpleNamespace(body=body, observe=lambda: expanded))
        new.load_state_dict(source["policy"])
        torch.testing.assert_close(new.actor(expanded), old.actor(obs))
        torch.testing.assert_close(new.value(expanded), old.value(obs))
        new.actor.load_state_dict(source["best"])
        torch.testing.assert_close(new.actor(expanded), old.actor(obs))
        resumed = torch.optim.Adam(new.parameters())
        resumed.load_state_dict(source["optimizer"])
        for first in (new.actor[0], new.critic[0]):
            moments = resumed.state[first.weight]
            for key in ("exp_avg", "exp_avg_sq"):
                self.assertEqual(moments[key].shape, first.weight.shape)
                self.assertTrue((moments[key][:, col] == 0).all())
        (new.actor(expanded).sum()+new.value(expanded).sum()).backward()
        resumed.step()

    def test_direct_load_upgrades_only_the_known_standing_layout(self):
        from .body import GOAL_FIELDS
        body = SimpleNamespace(joints=[("hip", 0, 1), ("knee", 1, 2)], actions=4)
        obs = torch.randn(2, 59)
        old = Policy(SimpleNamespace(body=body, observe=lambda: obs))
        shared_obs = torch.cat((obs[:, :-8], torch.zeros(2, 1), obs[:, -8:]), dim=1)
        shared = Policy(SimpleNamespace(body=body, observe=lambda: shared_obs, goal_fields=(*GOAL_FIELDS, "crouch")))
        state = dict(format="ppo-3", layout=old.layout, generation=231, optimizer=None,
                     policy=old.state_dict(), best=old.actor.state_dict())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"controller.pt"
            torch.save(state, path)
            restored = load(path, shared)
            self.assertEqual(restored["layout"], shared.layout)
            self.assertEqual(restored["generation"], 231)
            shared.load_state_dict(restored["policy"])
            torch.testing.assert_close(shared.actor(shared_obs), old.actor(obs))
            torch.testing.assert_close(shared.value(shared_obs), old.value(obs))
            self.assertEqual(torch.load(path, weights_only=True)["layout"], old.layout)
            state["layout"] = dict(old.layout, joints=["knee", "hip"])
            torch.save(state, path)
            with self.assertRaisesRegex(ValueError, "Incompatible PPO"):
                load(path, shared)
            expected = learn.cohort_paths(Path(directory))
            self.assertEqual(learn.legacy_run_paths(path, "standing"), expected)
            self.assertEqual(learn.legacy_run_paths(expected[1], "crouch"), expected)

    def test_selection_preserves_elite_and_specialist(self):
        from .cohort import evolve, member, SELECTION_INTERVAL
        body = SimpleNamespace(actions=2, joints=[])
        policy = Policy(SimpleNamespace(body=body, observe=lambda: torch.zeros(1, 3)))
        members = [member(i+1, policy, 0) for i in range(4)]
        results = [dict(seconds=s, score=s, duration_seconds=10) for s in (10, 9, 5, 1)]
        state = dict(members=members, evaluations=results, champion_eval=results[0], champion_id=1,
                     protected_id=4, generation=SELECTION_INTERVAL, pool_updates=SELECTION_INTERVAL-1,
                     next_id=5)
        rng = torch.Generator().manual_seed(42)
        evolve(state, policy, rng)
        self.assertEqual([m["id"] for m in members], [1, 2, 3, 4])
        state["pool_updates"] += 1
        evolve(state, policy, rng)
        self.assertEqual([m["id"] for m in members], [1, 2, 5, 4])
        self.assertEqual(members[2]["parent"], 1)
        self.assertIsNone(results[2])
        self.assertFalse(torch.equal(members[2]["best"]["0.weight"], members[0]["best"]["0.weight"]))

    def test_opposing_muscles_move_separate_physics_instances(self):
        device = direct.Device(graphics=True)
        body = Body(load_landmarks(device))
        env = Standing(device, body, 2)
        net = Policy(env)
        start = env.observe()
        with torch.no_grad():
            excitation = net.actor(start).sigmoid()
        torch.testing.assert_close(excitation[0], excitation[1])
        self.assertTrue(((excitation > 0) & (excitation < 1)).all())
        excitation[:, :2] = torch.tensor([[1, 0], [0, 1]])
        for _ in range(4):
            env.step(excitation)
        self.assertGreater(env.joint[0,0,0], env.joint[1,0,0])
        width = body.actions
        sensors = env.observe()[:, -2*width:]
        strain, tension = sensors.split(width, dim=1)
        torch.testing.assert_close(strain[:, ::2], -strain[:, 1::2])
        torch.testing.assert_close(strain[:, 1::2], (env.joint[:, :, 0]-env.neutral)*env.strain_per_rad)
        self.assertTrue((tension >= 0).all() and (tension <= 1).all())
        self.assertTrue((tension[:, ::2].minimum(tension[:, 1::2]) > 0).any())
        torch.testing.assert_close(tension, env.tension)
        env.reset()
        np.testing.assert_allclose(env.observe(), start, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
