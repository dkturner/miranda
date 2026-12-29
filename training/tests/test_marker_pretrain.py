import unittest
from types import SimpleNamespace

import numpy as np
import torch

from miranda_motor.course import LEVELS, NAMES, MarkerCourse
from miranda_motor.marker_clips import Landmarks, animation
from miranda_motor.muscle import DT, Pairs
from miranda_motor.pretrain import MarkerWindows, WINDOW, TARGET_FRAMES
from miranda_motor.rig import Rig


class MarkerPretraining(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rig = Rig()
        sites = Landmarks(rig)
        clips = [animation(rig, sites, s, d) for s in range(len(NAMES)) for d in LEVELS]
        bank = np.stack([np.pad(c, ((0, max(map(len, clips))-len(c)), (0, 0), (0, 0)), mode="edge") for c in clips])
        env = SimpleNamespace(rig=rig, sites=sites, place=torch.device("cpu"),
                              pairs=Pairs(rig, 1, "cpu"), clips=torch.from_numpy(bank),
                              lengths=torch.tensor([len(c)-1 for c in clips]))
        cls.windows = MarkerWindows(env)

    def test_start_pose_and_future_labels(self):
        w = self.windows
        pose, velocity, labels, _ = w.sample(24, 37)
        self.assertEqual(len(w.poses), 192)
        self.assertEqual(labels.shape, (24, TARGET_FRAMES, len(w.sites), 3))
        rot, shift = w.frames(pose[:, 3:])
        actual = (rot[:, w.sites] @ w.points[..., None]).squeeze(-1) + shift[:, w.sites] + pose[:, None, :3]
        residual = (actual - labels[:, 0]).abs().amax((1, 2))
        self.assertGreaterEqual((residual < 2e-6).sum().item(), 12)
        self.assertGreaterEqual(((residual > .001) & (velocity == 0).all(1)).sum().item(), 6)
        self.assertGreaterEqual(WINDOW * DT, .3)
        for clip in range(len(w.poses)):
            def included(validation):
                frames, counts = w.starts[validation]
                return set((frames[clip, :counts[clip], None] + w.ticks).flatten().tolist())
            self.assertTrue(included(False).isdisjoint(included(True)))

    def test_joint_reference_batch_includes_every_current_action(self):
        w = self.windows
        for level in LEVELS:
            seed = 71
            _, _, targets, _ = w.sample(32, seed, reference_level=level)
            for i in range(len(NAMES)):
                family = (i + seed) % len(NAMES)
                clip = family * w.variants + LEVELS.index(level)
                frames, counts = w.starts[False]
                starts = frames[clip, :counts[clip]]
                ticks = torch.minimum(starts[:, None] + w.ticks, w.clip_lengths[clip])
                self.assertTrue((w.markers[clip, ticks] == targets[i]).flatten(1).all(1).any())

    def test_progressive_ppo_trains_then_rechecks_all_levels(self):
        course = MarkerCourse()
        for level in LEVELS:
            self.assertEqual(course.current[1], level)
            checks = course.checks()
            self.assertEqual(len(set(checks)), 8 * (LEVELS.index(level) + 1))
            good = dict(success=.875, invalid=0, clip_fraction=1., marker_error_m=.045)
            course.record([good] * len(checks))
            _, promoted = course.record([good] * len(checks))
            self.assertTrue(promoted)
        self.assertTrue(course.complete)

    def test_old_marker_curriculum_resumes_at_full_clip_difficulty(self):
        for previous, expected in enumerate((0, 0, 0, 0, 1, 2, 3)):
            with self.subTest(previous=previous):
                course = MarkerCourse()
                course.restore(dict(progressive=True, stage=previous, streak=1, best=.87, weak_commands=[]))
                self.assertEqual(course.stage, expected)
                self.assertEqual(course.complete, previous == 6)
                self.assertEqual(course.streak, int(previous >= 3))
                self.assertEqual(course.best, .87 if previous >= 3 else -1.e9)
                resumed = MarkerCourse()
                resumed.restore(vars(course))
                self.assertEqual(vars(course), vars(resumed))

    def test_physical_starts_preserve_measured_marker_error(self):
        w = self.windows
        pose, velocity, labels, state = w.sample(1, 285)
        world_position = w.pelvis + pose[:, :3]
        quaternion = pose.new_tensor(w.rig.quats[0])[None]
        measured = labels[:, 0].clone()
        measured[:, 0] += .04
        sim = SimpleNamespace(
            poses=torch.cat((world_position, quaternion), 1)[:, None], joint=torch.stack((pose[:, 3:], velocity[:, 3:]), -1),
            clip_shift=torch.zeros_like(world_position), vel=velocity[:, None, :3], ang=state.omega,
            targets=lambda t: labels[:, int(t.item())], positions=lambda: measured, task=SimpleNamespace(age=torch.tensor([0])),
            pairs=w.pairs, force=state.contacts, rig=w.rig, command_skill=torch.zeros(1, dtype=torch.long))
        captured = []
        def actor(obs):
            captured.append(obs)
            return obs.new_zeros((1, 3*w.hinges))
        w.predict(actor, w.physical_window(sim))
        from miranda_motor.marker_clips import LOOKAHEAD_TICKS
        width = 3 * len(LOOKAHEAD_TICKS) * len(w.lookahead_sites)
        observed = captured[0][:, -(3*len(w.sites)+2+width):-(2+width)].reshape_as(measured)
        expected = labels[:, list(LOOKAHEAD_TICKS)] - labels[:, 1:2]
        expected = expected[:, :, w.lookahead_sites, :] @ w.bind_rot[0]
        torch.testing.assert_close(captured[0][:, -width:], expected.flatten(1), atol=1e-6, rtol=0.)
        torch.testing.assert_close(observed, (labels[:, 1] - measured) @ w.bind_rot[0], atol=1e-6, rtol=0.)

    def test_policy_recovery_bank_only_changes_training_rows(self):
        w = self.windows
        fixed = w.sample(16, 983)
        holdout = w.sample(16, 187, validation=True)
        pose, velocity, labels, state = w.sample(16, 792)
        pose[:, 0] = 7.0
        try:
            w.live = {False: fixed}
            w.policy_starts = (pose, velocity, labels, state)
            self.assertEqual(int((w.sample(16, 82)[0][:, 0] == 7.).sum()), 4)
            again = w.sample(16, 187, validation=True)
            for actual, expected in zip(again[:3] + again[3], holdout[:3] + holdout[3]):
                torch.testing.assert_close(actual, expected)
        finally:
            w.live = {}
            w.policy_starts = None

    def test_contact_uses_achieved_sole_height(self):
        w = self.windows
        pose, _, _, state = w.sample(8, 212)
        q = torch.zeros_like(pose[:, 3:])
        root = torch.zeros_like(pose[:, :3])
        root[:, 2] = -.02
        base = state.base
        ground = w.geometry(q, root, base, state.stairs)[4]
        root[:, 2] += .3
        airborne = w.geometry(q, root, base, state.stairs)[4]
        self.assertTrue((ground.amax(1) > 0).all())
        self.assertEqual(airborne.count_nonzero().item(), 0)

    def test_calibrated_rate_sensor_keeps_tick_averaged_motion(self):
        w = self.windows
        pose, velocity, targets, state = w.sample(8, 209)
        batch = (pose, velocity, targets, state._replace(activation=torch.zeros_like(state.activation),
                                                         pull=torch.zeros_like(state.pull)))
        # A fully relaxed muscle produces the same torque at either sensed
        # speed. Applying final-substep rates to integration instead produced
        # a much larger 300 ms error against Hotfish.
        def rollout():
            rates = []
            def release(obs):
                rates.append(obs[:, 9+w.hinges:9+2*w.hinges].clone())
                action = obs.new_zeros((len(obs), 3*w.hinges))
                action[:, 2*w.hinges:] = -1.
                return action
            positions = w.predict(release, batch)
            return torch.stack(rates), positions

        rates, positions = rollout()
        try:
            w.rate_residual = pose.new_zeros((len(w.leg), 3))
            w.rate_residual[:, 0] = -.4
            calibrated, same = rollout()
        finally:
            w.rate_residual = None
        self.assertGreater((calibrated-rates).abs().max().item(), .001)
        torch.testing.assert_close(same, positions)

    def test_position_gradient_matches_finite_difference(self):
        w = self.windows
        batch = w.sample(8, 1902)
        action = torch.zeros(93, requires_grad=True)
        def loss(raw):
            return w.loss(lambda obs: raw.expand(len(obs), -1), batch, energy_weight=0.)
        loss(action).backward()
        grad = action.grad
        self.assertTrue(torch.isfinite(grad).all())
        self.assertGreater(grad.norm().item(), 1e-6)
        direction = grad / grad.norm()
        epsilon = .001
        observed = (loss(epsilon * direction) - loss(-epsilon * direction)) / (2 * epsilon)
        torch.testing.assert_close(observed, grad.norm(), atol=2e-6, rtol=.04)

    def test_energy_cost_reaches_actor_and_keeps_marker_units(self):
        windows = self.windows
        pose, velocity, targets, load = windows.sample(8, 81)
        targets = targets[:, :1].expand_as(targets).clone()
        batch = pose, velocity, targets, load._replace(activation=torch.zeros_like(load.activation),
                                                       pull=torch.zeros_like(load.pull))
        raw = torch.zeros(93, requires_grad=True)

        def terms(action):
            return windows.terms(lambda obs: action.expand(len(obs), -1), batch)

        loaded = terms(raw)
        relaxed_action = raw.detach().clone()
        relaxed_action[62:] = -1.
        relaxed = terms(relaxed_action)
        self.assertEqual(float(relaxed.holding_j), 0.)
        self.assertGreater(float(loaded.holding_j.detach()), 0.)
        self.assertGreaterEqual(float(loaded.work_j.detach()), 0.)
        torch.testing.assert_close(loaded.objective(0.), loaded.marker_mse)
        weight = 4e-4
        increment = loaded.objective(weight) - loaded.marker_mse
        torch.testing.assert_close(increment, weight * (loaded.holding_j + loaded.work_j) / (1000 * DT * WINDOW))
        grad, = torch.autograd.grad(increment, raw)
        self.assertGreater(grad.norm().item(), 0.)
        delta = 1e-3 * grad / grad.norm()
        measured = weight * (terms(delta).mean_power_kw - terms(-delta).mean_power_kw) / .002
        torch.testing.assert_close(measured, grad.norm(), atol=2e-6, rtol=.05)

        # One moving finger cancels both holding and work penalties for the
        # entire body. Physical power and tracking error are still measured.
        targets[:, :, -1, 0] += torch.arange(TARGET_FRAMES) * .001
        moving = terms(raw.detach())
        self.assertGreater(float(moving.mean_power_kw), 0.)
        self.assertEqual(float(moving.penalized_power_kw), 0.)
        torch.testing.assert_close(moving.objective(weight), moving.marker_mse)
