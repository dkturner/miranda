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
from hotfish import direct, physics, pyscene, tensor
from scipy.spatial.transform import Rotation

from . import learn
from .feedback import PackedFeedback, cuda_snapshot
from .body import Body, Crouching, HoldingCost, DT, Standing, control_world, joint_work_joules, perturb_excitation
from .learn import PauseControl, energy_weight, set_energy_weight, actuation_noise, set_actuation_noise, load
from .ppo import Policy, gae, rollout, update
from .preview import Readout, next_preview_action, reset_reason, toggle_action
from .rig import ASSET, Skeleton, load_landmarks


class StandingTests(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for feedback handoff")
    def test_packed_feedback_matches_individual_tensors_after_step_and_partial_reset(self):
        device = direct.Device()
        ordinal = device.cuda_sharing.device_index
        if ordinal is None:
            self.skipTest("Hotfish adapter does not support CUDA sharing")
        place = torch.device("cuda", ordinal)
        model = physics.Model()
        body = model.add_rigid(physics.Sphere(.1), mass=1., position=(0., 0., .09))
        model.add_static(physics.Plane())
        model.add_joint(physics.JointType.SLIDER, None, body, anchor=(0., 0., .09), axis=(0., 0., 1.))
        world = model.compile(device, batch_size=2, cuda_shared=True)
        packed = PackedFeedback(device, world, place)
        sources = (world.pose_tensor, world.joint_tensor, world.contact_force_tensor)
        with torch.cuda.stream(torch.cuda.Stream(device=place)):
            world.step(1 / 240, substeps=2)
            before = packed.read()
            expected = [cuda_snapshot(source, place) for source in sources]
            for result, original in zip(before, expected, strict=True):
                self.assertTrue(torch.equal(result, original))
            self.assertGreater(before[2][0].abs().max().item(), 0.)
            world.reset([0])
            after = packed.read()
            for result, source in zip(after, sources, strict=True):
                self.assertTrue(torch.equal(result, cuda_snapshot(source, place)))
            self.assertTrue(torch.equal(after[2][1], before[2][1]))
            self.assertEqual(after[2][0].count_nonzero().item(), 0)
            self.assertTrue(torch.equal(before[2], expected[2]))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for queued physics")
    @torch.no_grad()
    def test_queued_rigid_contacts_match_blocking_feedback(self):
        device = direct.Device(graphics=True)
        ordinal = device.cuda_sharing.device_index
        if ordinal is None:
            self.skipTest("Hotfish adapter does not support CUDA sharing")
        place = torch.device("cuda", ordinal)
        body = Body(load_landmarks(device), braced=True)
        for batch in (1, 2):
            with self.subTest(batch=batch), torch.cuda.stream(torch.cuda.Stream(device=place)):
                env = Standing(device, body, batch, place, compile_control=False)
                reference = body.model.compile(device, batch_size=batch, cuda_shared=True)
                count = len(body.model.rigid_rest_poses)
                self.assertEqual(env.world.contact_capacity, 8 * count * (count - 1) // 2)
                initial_capacity = reference.contact_capacity
                # Overlap the rig in one lane to force the compact reference
                # beyond its initial capacity. Other lanes start in the bind pose.
                for world in (env.world, reference):
                    world.reset()
                    for handle in body.handles:
                        world.set_rigid_state(handle, physics.Pose((0., 0., .02), (0., 0., 0., 1.)))
                command = torch.full((batch, len(body.joints)), .1, device=place)
                for torques in (command, -command):
                    env.apply_torque(torques, 1 / 180)
                    actual = env.feedback.read()
                    reference.step(1 / 180, substeps=body.substeps, commands=env.commands.view)
                    expected = (reference.pose_tensor, reference.joint_tensor, reference.contact_force_tensor)
                    for result, source in zip(actual, expected, strict=True):
                        self.assertTrue(torch.isfinite(result).all())
                        torch.testing.assert_close(result, cuda_snapshot(source, place), rtol=0, atol=0)
                self.assertGreater(reference.contact_capacity, initial_capacity)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for Inductor control")
    @torch.no_grad()
    def test_compiled_control_matches_eager_after_reset(self):
        from .control import decision_target, voluntary_command, step_controlled
        device = direct.Device(graphics=True)
        ordinal = device.cuda_sharing.device_index
        if ordinal is None:
            self.skipTest("Hotfish adapter does not support CUDA sharing")
        place = torch.device("cuda", ordinal)
        bind = load_landmarks(device)
        for task in ("standing", "crouch"):
            with self.subTest(task=task):
                body = Body(bind, braced=task == "standing")
                eager = control_world(task, device, body, 2, place, compile_control=False)
                fused = control_world(task, device, body, 2, place)
                self.assertIsNone(eager._compiled_feedback)
                self.assertIsNotNone(fused._compiled_feedback)
                target = decision_target(eager, torch.full((2, len(eager.action_spec)), .1, device=place))
                for world in (eager, fused):
                    step_controlled(world, target, 0., None)
                    world.reset(instances=[1])
                    step_controlled(world, target, 0., None)
                # Drive the actuator and the support calculations from identical
                # state, independent of chaotic contact divergence after a step.
                for world in (eager, fused):
                    world.reset()
                results = []
                for world in (eager, fused):
                    u = voluntary_command(world, target)
                    gravity = world.holding_cost.gravity_load(world.poses)
                    results.append(world._actuate(u, 1 / 180, gravity))
                for actual, expected in zip(results[1], results[0], strict=True):
                    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=2e-5)
                _, expected_fall = step_controlled(eager, target, 0., None)
                reward, fell = step_controlled(fused, target, 0., None)
                self.assertTrue(torch.isfinite(fused.observe()).all() and torch.isfinite(reward).all())
                self.assertTrue(torch.equal(fell, expected_fall))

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
        shoulders = [i for i, (name, _, _) in enumerate(body.joints) if name.startswith("shoulder01.")]
        columns = [cost.indices.tolist().index(j) for j in shoulders]
        arms = []
        for index, hand in zip(shoulders, body.hands):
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
        rotate_about(lean, [body.torso, body.names.index("trunk_pitch_frame"),
                            body.names.index("trunk_roll_frame"), *arms], spine, tilt)
        for index, hand in zip(shoulders, body.hands):
            shoulder = spine + tilt.apply(body.anchors[index]-spine)
            rotate_about(lean, [body.joints[index][2], body.joints[index+1][2], hand], shoulder, tilt.inv())
        poses = torch.tensor(np.stack((arms_down, arms_out, lean)), dtype=torch.float32)
        pulls = torch.full((3, len(body.joints)), .05)
        loads = cost.gravity_load(poses)
        watts = cost.power(pulls, pulls, loads)
        self.assertGreater(watts[1], watts[0])
        self.assertGreater(watts[2], watts[0])
        # Symmetric arms cancel at the spine but each shoulder supports its own load.
        self.assertTrue((loads[0][1, columns] > 5).all())
        self.assertTrue((loads[0][0, columns] < .001).all())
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

    def test_advantages_stop_at_each_environments_terminal_step(self):
        rewards = torch.tensor([[1., 1.], [2., 2.], [0., 3.]])
        values = torch.tensor([[.1, .1], [.2, .2], [9., .3]])
        continuing = torch.tensor([[True, True], [False, True], [False, False]])
        advantages = gae(rewards, values, torch.cat((values[1:], torch.zeros_like(values[:1]))),
                         continuing, continuing, gamma=.5, lam=1.)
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
            def __init__(self, device, body, batch, place, *, compile_control=True):
                self.batch, self.place, self.body = batch, place, body
                self.valid = torch.ones(batch, dtype=torch.bool)
                self.work_j = self.hold_j = torch.zeros(batch)
            def reset(self, tilts, instances=None):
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
            def __init__(self, device, body, batch, place, *, compile_control=True):
                self.batch, self.place, self.body = batch, place, body
                self.valid = torch.ones(batch, dtype=torch.bool)

            def reset(self, tilts, instances=None):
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

            collect = learn.Collector.collect
            def observe_collection(collector, *args):
                training_limits.append(learn.run_duration(path))
                learn.set_run_duration(path, 1)
                time.sleep(.2)
                return collect(collector, *args)

            def observe_rollout(env, policy, *args, **kwargs):
                if policy is None:
                    solo.append((kwargs["noise_percent"], kwargs["duration_seconds"]))
                elif kwargs.get("champion") is not None:
                    paired.append((kwargs["noise_percent"], kwargs["duration_seconds"]))
                    if len(paired) == 1:
                        set_actuation_noise(path, 3.)
                        learn.set_run_duration(path, 3)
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
                  patch.object(learn.Collector, "collect", observe_collection),
                  patch.object(learn, "rollout", side_effect=observe_rollout), ThreadPoolExecutor(1) as pool):
                worker = pool.submit(learn.train, {}, path, 2, 7, 1, stop, pause, "cpu")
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
            self.assertEqual(training_limits, [2])
            self.assertEqual(paired, [(2., 1), (3., 3)])
            self.assertEqual(saved["loss_durations"], [2])
            self.assertEqual(saved["duration_seconds"], 3)
            self.assertIsNone(saved["mean_stand_s"])
            self.assertAlmostEqual(saved["seconds"], 3., places=5)
            self.assertEqual(saved["champion_eval"]["noise_percent"], 3.)
            self.assertEqual(saved["loss_noise"], [2.])
            self.assertEqual(saved["generation"], 1)

    def test_resume_requires_matching_motor_dynamics(self):
        body = SimpleNamespace(actions=2, joints=[("hinge", 0, 1)])
        env = SimpleNamespace(body=body, observe=lambda: torch.zeros(1, 3))
        net = Policy(env)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"cohort.pt"
            state = learn.initialize_cohort(env, "standing", path, None)
            learn.save(path, state)
            self.assertEqual(load(path, net)["layout"], net.layout)
            for key in ("hinges", "actions", "observations", "curves", "dynamics", "rewards", "policy_interval"):
                with self.subTest(key=key):
                    learn.save(path, dict(state, layout=dict(net.layout, **{key: "changed"})))
                    with self.assertRaisesRegex(ValueError, "fresh --run-dir"):
                        load(path, net)
            for fmt in ("cohort-1", "ppo-3", "ppo-2", "ppo-1"):
                learn.save(path, dict(state, format=fmt))
                with self.assertRaises(ValueError):
                    load(path, net)
            for name in ("controller.pt", "controller.npz"):
                old = path.with_name(name)
                old.write_bytes(b"original")
                with self.assertRaises(ValueError):
                    learn.initialize_cohort(env, "standing", path, None)
                self.assertEqual(old.read_bytes(), b"original")
                old.unlink()

    def test_cohort_balances_task_quality_with_survival(self):
        from .cohort import rank
        from .learn import series_assessment
        def assess(standing, crouch):
            return series_assessment({"standing": standing, "crouch": crouch}, .5, 1., 30)
        shallow = assess((2., 2., 0.), (2.01, 1., 0.))
        deeper = assess((2., 2., 0.), (2., 3., 0.))
        self.assertGreater(rank(deeper), rank(shallow))
        self.assertGreater(rank(shallow), rank(assess((6., 6., 0.), (0., 0., 0.))))
        self.assertGreater(rank(deeper), rank(assess((2., 2., 400.), (2., 3., 400.))))

    def test_recruitment_offsets_are_matched_across_mirrored_limbs(self):
        from .cohort import recruitment_offsets
        joints = ["spine_roll", "lowerleg01.L", "lowerleg01.R", "spine05"]
        offsets = recruitment_offsets(joints, torch.Generator().manual_seed(42), "cpu")
        self.assertEqual(tuple(offsets.shape), (17, 8))
        torch.testing.assert_close(offsets[0], torch.zeros(8))
        torch.testing.assert_close(offsets[1:9], -offsets[9:])
        torch.testing.assert_close(offsets[:, 2:4], offsets[:, 4:6])
        torch.testing.assert_close(offsets[:, ::2], -offsets[:, 1::2])
        self.assertEqual(offsets[:, :2].count_nonzero(), 0)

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
        torch.testing.assert_close(strain[:, 1::2], (env.joint[:, :, 0]-env.neutral)*env.geometry.S[:, ::2].diagonal())
        self.assertTrue((tension >= 0).all() and tension.isfinite().all())
        self.assertTrue((tension[:, ::2].minimum(tension[:, 1::2]) > 0).any())
        torch.testing.assert_close(tension, env.tension)
        env.reset()
        np.testing.assert_allclose(env.observe(), start, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
