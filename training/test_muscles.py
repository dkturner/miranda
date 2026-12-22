"""Stage 1 actuator acceptance tests. Pure tensor tests need only PyTorch."""
import unittest
from unittest.mock import patch

import torch

from .muscles import Geometry, muscle_step, posture_hinges, reset_activation
from .probe_muscles import hinge_trials, sweep


class MuscleTests(unittest.TestCase):
    def test_neutral_signs_and_coactivation(self):
        g = Geometry.paired(posture_hinges(), dtype=torch.float64)
        a = torch.zeros(3, g.S.shape[1], dtype=torch.float64)
        a[0, ::2], a[1, 1::2], a[2] = 1., 1., .8
        q = g.q0.expand(3, -1)
        *_, raw = muscle_step(q, torch.zeros_like(q), a, a, g.q0, g.S, g.C, 1/180)
        torch.testing.assert_close(raw, torch.stack((g.cap, -g.cap, torch.zeros_like(g.cap))))

    def test_static_envelopes_both_sides(self):
        for side in ("L", "R"):
            for joint, deg, expected in (("lowerleg01", 30, (-135.80, 135.80)),
                                         ("lowerleg01", 90, (-107.35, 105.51)),
                                         ("lowerarm01", -30, (-21.34, 21.34)),
                                         ("lowerarm01", -90, (-16.58, 16.87)),
                                         ("upperleg01", -60, None)):
                h = next(h for h in posture_hinges() if h.name == joint+"."+side)
                _, _, low, high, cap, _, _ = next(row for row in sweep([h]) if row[1] == deg)
                self.assertLess(low, -.2*cap)
                self.assertGreater(high, .2*cap)
                if expected is not None:
                    self.assertAlmostEqual(low, expected[0], delta=.01)
                    self.assertAlmostEqual(high, expected[1], delta=.01)
        for _, _, low, high, cap, _, _ in sweep(posture_hinges()):
            self.assertTrue(-cap <= low < 0 < high <= cap)

    def test_time_constant_and_lane_reset(self):
        g = Geometry.paired(posture_hinges()[:1])
        q = torch.zeros(2, 1)
        a = torch.zeros(2, 2)
        u = torch.ones_like(a)
        def step(a, dt):
            return muscle_step(q, q, a, u, g.q0, g.S, g.C, dt)[0]
        coarse = step(a, 1/60)
        self.assertAlmostEqual(coarse[0, 0].item(), .24, places=6)
        for _ in range(3):
            a = step(a, 1/180)
        torch.testing.assert_close(a, coarse, atol=1e-6, rtol=0)
        other = a[1].clone()
        reset_activation(a, [0])
        torch.testing.assert_close(a[0], torch.full((2,), .25))
        torch.testing.assert_close(a[1], other, rtol=0, atol=0)

    def test_power_identity_multiarticular_and_gradients(self):
        S = torch.tensor([[.3, -.1, 0.], [-.2, 0., .25]], dtype=torch.float64)
        scale = torch.tensor([100., 70., 60.], dtype=S.dtype)
        C = S * scale
        q = torch.tensor([[.4, -.7], [1., .9]], dtype=S.dtype, requires_grad=True)
        qd = torch.tensor([[1., -.5], [-1., 2.]], dtype=S.dtype, requires_grad=True)
        a = torch.full((2, 3), .3, dtype=S.dtype, requires_grad=True)
        u = torch.full_like(a, .7, requires_grad=True)
        _, e, v, active, passive, raw = muscle_step(q, qd, a, u, torch.zeros_like(q[0]), S, C, 1/180)
        self.assertTrue((1+e > 0).all())
        torch.testing.assert_close((raw*qd).sum(1), -((active+passive)*v*scale).sum(1))
        for grad in torch.autograd.grad(raw.square().sum(), (q, qd, a, u)):
            self.assertTrue(grad.isfinite().all())
        for h in posture_hinges():
            self.assertGreater(1-max(abs(q-h.neutral) for q in h.limits)*h.strain_per_rad, 0)

    def test_velocity_passive_threshold_and_motor_limit(self):
        g = Geometry.paired(posture_hinges()[:1])
        q = torch.tensor([[0.], [1.25], [1.5]])
        a = torch.ones(3, 2)
        _, _, v, active, passive, raw = muscle_step(q, torch.ones_like(q)*10, a, a, g.q0, g.S, g.C, 1/180)
        self.assertTrue((v[:, 1] > v[:, 0]).all())
        self.assertGreater(active[0, 1], 1.)
        self.assertLess(raw[0], 0.)  # Equal coactivation damps positive motion.
        self.assertTrue((passive[:2] == 0).all())
        self.assertGreater(passive[2, 1], 0.)
        torch.testing.assert_close(g.command(2*g.cap), torch.ones_like(g.cap))
        torch.testing.assert_close(g.command(-2*g.cap), -torch.ones_like(g.cap))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cpu_cuda_agree(self):
        rng = torch.Generator().manual_seed(713)
        h = posture_hinges()
        q, qd = torch.randn(2, 8, len(h), generator=rng)
        a, u = torch.rand(2, 8, 2*len(h), generator=rng)
        def run(device):
            g = Geometry.paired(h, device)
            return muscle_step(q.to(device), qd.to(device), a.to(device), u.to(device),
                               g.q0, g.S, g.C, 1/180)
        for cpu, gpu in zip(run("cpu"), run("cuda")):
            torch.testing.assert_close(cpu, gpu.cpu(), rtol=1e-5, atol=3e-5)

    def test_task_label_does_not_change_muscle_commands(self):
        from hotfish import direct
        from .body import Body, Standing, Crouching
        from .rig import load_landmarks
        device = direct.Device(graphics=True)
        body = Body(load_landmarks(device))
        for reflexes in (False, True):
            results = []
            for task in (Standing, Crouching):
                env = task(device, body, 1, reflexes=reflexes)
                env.reset((.025, -.01))
                knee = [h.name for h in body.hinges].index("lowerleg01.L")
                excitation = env.activation.clone()
                excitation[:, 2*knee:2*knee+2] = torch.tensor([.30, .20])
                env.activation.copy_(excitation)
                applied = []
                with patch.object(env, "apply_torque", side_effect=lambda c, dt: applied.append(c*env.max_torque)), \
                        patch.object(env, "read"):
                    env.step(excitation)
                for torque in applied:
                    self.assertAlmostEqual(torque[0, knee].item(), 14., places=4)
                results.append((torch.stack(applied), env.activation, env.tension, env.muscle_diagnostics))
                delta = env.muscle_diagnostics[:, :, 4].sum().item()
                self.assertTrue(delta > 0 if reflexes else delta == 0)
            for left, right in zip(*results):
                torch.testing.assert_close(left, right, rtol=0, atol=0)

    def test_visible_knee_gap_under_flexion_and_impact(self):
        import numpy as np
        from hotfish import direct
        from .body import Body, Crouching, rotate
        from .rig import load_landmarks

        device = direct.Device(graphics=True)
        bind = load_landmarks(device)
        body = Body(bind)
        env = Crouching(device, body, 5)
        env.reset([(.018, -.012), (-.024, .013), (0., 0.), (.08, -.03), (-.07, .05)])
        muscles = torch.zeros_like(env.activation)
        legs, local_anchors = [], []
        for side in ("L", "R"):
            names = [f"{bone}.{side}" for bone in ("upperleg01", "lowerleg01", "foot")]
            indices = [body.names.index(name) for name in names]
            legs.append(indices)
            local_anchors.append([body.rest_rotation[i].inv().apply(bind[name] - body.centers[i])
                                  for name, i in zip(names, indices)])
            flexor = body.muscle_names.index(f"lowerleg01.{side}:positive")
            muscles[:3, flexor] = 1.
            muscles[3 if side == "L" else 4, flexor] = 1.

        anchors = env.constant(np.array(local_anchors))
        read = env.read
        gaps = []

        def read_with_knees(*, contacts=True):
            read(contacts=contacts)
            # Skeleton.drive places the mesh joints at these simulated child anchors.
            poses = env.poses[:, legs]
            points = poses[..., :3] + rotate(poses[..., 3:], anchors)
            hip, knee, ankle = points.unbind(dim=2)
            cosine = torch.nn.functional.cosine_similarity(hip - knee, ankle - knee, dim=-1)
            gaps.append(torch.rad2deg(torch.acos(cosine.clamp(-1., 1.))))

        with patch.object(env, "read", side_effect=read_with_knees):
            for _ in range(90):
                env.step(muscles)
        minimum = torch.stack(gaps).amin(dim=(0, 1))
        for side, angle in zip(("L", "R"), minimum.tolist()):
            with self.subTest(side=side):
                self.assertGreaterEqual(angle, 14.5)  # Half a degree of compliance on impact.
                self.assertLess(angle, 20.)  # The stop still permits a deep crouch.

    def test_loaded_elbow(self):
        for load, peak, rms, saturation in hinge_trials():
            with self.subTest(load=load):
                self.assertLess(peak, 5.)
                self.assertLessEqual(rms, peak)
                self.assertEqual(saturation, 0.)


if __name__ == "__main__":
    unittest.main()
