import unittest
from types import SimpleNamespace

import numpy as np
import torch

from miranda_motor.course import LEVELS, NAMES, MarkerCourse
from miranda_motor.marker_clips import Landmarks, animation
from miranda_motor.muscle import Pairs
from miranda_motor.pretrain import MarkerWindows, WINDOW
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
        self.assertEqual(labels.shape, (24, WINDOW+1, 12, 3))
        rot, shift = w.frames(pose[:, 3:])
        actual = (rot[:, w.sites] @ w.points[..., None]).squeeze(-1) + shift[:, w.sites] + pose[:, None, :3]
        torch.testing.assert_close(actual, labels[:, 0], atol=2e-6, rtol=0)
        for clip in range(len(w.poses)):
            def included(validation):
                frames, counts = w.starts[validation]
                return set((frames[clip, :counts[clip], None] + w.ticks).flatten().tolist())
            self.assertTrue(included(False).isdisjoint(included(True)))

    def test_progressive_ppo_trains_then_rechecks_all_levels(self):
        course = MarkerCourse()
        for ticks, level in zip((18, 42, 90, None, None, None), (0, 0, 0, 0, .5, 1), strict=True):
            self.assertEqual((course.trial_ticks, course.current[1]), (ticks, level))
            checks = course.checks()
            self.assertEqual(len(set(checks)), 8 * (LEVELS.index(level) + 1))
            good = dict(success=.875, invalid=0, clip_fraction=1., marker_error_m=.045)
            course.record([good] * len(checks))
            _, promoted = course.record([good] * len(checks))
            self.assertTrue(promoted)
        self.assertTrue(course.complete)
        legacy = MarkerCourse()
        legacy.restore(dict(stage=1, mode="markers"))
        self.assertEqual((legacy.stages, legacy.current[1], legacy.trial_ticks), (3, .5, None))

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
        batch = pose, velocity, targets, torch.zeros_like(load)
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
        torch.testing.assert_close(increment, weight * (loaded.holding_j + loaded.work_j) / 100.)
        grad, = torch.autograd.grad(increment, raw)
        self.assertGreater(grad.norm().item(), 0.)
        delta = 1e-3 * grad / grad.norm()
        measured = weight * (terms(delta).mean_power_kw - terms(-delta).mean_power_kw) / .002
        torch.testing.assert_close(measured, grad.norm(), atol=2e-6, rtol=.05)
