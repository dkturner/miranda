import os
from pathlib import Path
from queue import Queue
from tempfile import TemporaryDirectory
from threading import Event, Thread
from time import monotonic, sleep
import unittest

import numpy as np
import torch

from simple.frames import FRAME_SIZE, FramePool, record
from simple.ik import solve_gait, solve_rest
from simple.loss import CHANGE_WEIGHT, IMPULSE_TICKS, forward_impulse, imitation_loss, teacher_impulse
from simple.model import DT, SUBSTEPS
from simple.nn import MEMORY, N_OBS, REST, UNROLL, WALK, WalkerPolicy
from simple.sensors import Sensors
from simple.trainer import Trainer, TrainingConfig


class TestFrames(unittest.TestCase):
    def test_impulse_sign_timing_and_batch_independence(self):
        pads = torch.zeros((IMPULSE_TICKS+1)*SUBSTEPS, 4, 2, 3)
        # Two feet push for one substep. The other walker brakes at the end.
        pads[0, :2, 0, 1] = -12.
        pads[-1, 2, 1, 1] = 20.
        pads[..., 2] = 100.  # vertical support is not propulsion
        expected = torch.tensor([[24., 0.], [0., -20.]]) * (DT/SUBSTEPS)
        torch.testing.assert_close(forward_impulse(pads), expected)

    def test_loss_penalizes_flattened_pulses_and_mistimed_pushes(self):
        target = torch.zeros(UNROLL, 2, 16)
        target[6, 0, 0] = 1.
        pads = torch.zeros(UNROLL*SUBSTEPS, 4, 2, 3)
        pads[0, 0, 0, 1] = -10.
        reference = forward_impulse(pads)
        self.assertEqual(imitation_loss(target, target, pads, reference).total.item(), 0.)
        # A constant offset has the same activation MSE as a missing pulse
        # of equal squared error. Only the missing pulse changes the slope.
        offset = target.clone()
        offset[:, 1, 0] += 1/UNROLL**.5
        shifted = imitation_loss(offset, target, pads, reference)
        flat = imitation_loss(torch.zeros_like(target), target, pads, reference)
        torch.testing.assert_close(shifted.activation, flat.activation)
        self.assertEqual(shifted.change.item(), 0.)
        self.assertAlmostEqual(flat.change.item(), CHANGE_WEIGHT*2/((UNROLL-1)*2*16))
        # Same total impulse over the trajectory, delivered too late.
        delayed = pads.roll(SUBSTEPS*IMPULSE_TICKS, dims=0).requires_grad_()
        terms = imitation_loss(target, target, delayed, reference)
        self.assertGreater(terms.impulse.item(), 0.)
        grad, = torch.autograd.grad(terms.total, delayed)
        self.assertGreater(grad[..., 1].abs().max().item(), 0.)

    def test_action_follows_observation(self):
        class Simulation:
            torso_position = [0., 0., 0.]
            sensors = Sensors.empty()
            spring_forces = (0.,) * 16
            previous_activations = (0.,) * 16

            def rigid_state(self):
                return tuple(np.full((10, 1, width), self.previous_activations[0], dtype=np.float32)
                             for width in (3, 4, 3, 3))

            def joint_state(self):
                return [(self.previous_activations[0], 0.)] * 8

            def step(self, action):
                self.previous_activations = tuple(action)
                self.spring_forces = tuple(100*x for x in action)

        walker = Simulation()
        actions = np.repeat(np.array([[.25], [.5], [.75]]), 16, axis=1)
        rows = record(walker, WALK, actions, Event())
        np.testing.assert_equal(rows[:, -16:].numpy(), actions)
        np.testing.assert_equal(rows[:, 25:41].numpy(), np.vstack((np.zeros(16), actions[:-1])))
        np.testing.assert_equal(rows[:, 17].numpy(), [0., .25, .5])
        np.testing.assert_equal(rows[:, N_OBS].numpy(), [0., .25, .5])
        stop = record(walker, REST, actions[:1], Event())
        self.assertEqual(stop[0, 0], REST)
        self.assertEqual(stop[0, 1], 75.)
        self.assertEqual(stop[0, 25], .75)

    def test_bounded_shuffled_batches_and_shutdown(self):
        incoming = Queue()
        done = Event()
        pool = FramePool(4*UNROLL+4, 4, 123, done, incoming)

        def episode(command, start, length):
            data = torch.zeros(length, FRAME_SIZE)
            data[:, 0] = command
            data[:, 1] = torch.arange(length) + start
            data[:, N_OBS:-16] = data[:, 1:2] + torch.arange(130)
            data[:, -16] = data[:, 1]/500
            return data

        # Evict the first two ticks, keeping two windows per episode.
        pool._append(episode(WALK, 0, UNROLL+3))
        pool._append(episode(WALK, 100, UNROLL+1))
        pool._append(episode(REST, 200, UNROLL+1))
        incoming.put(episode(REST, 300, UNROLL+1).numpy())
        thread = Thread(target=pool.shuffle)
        thread.start()
        try:
            obs, state, target = pool.next_batch()
            self.assertEqual(obs.shape, (4, N_OBS))
            self.assertEqual(target.shape, (UNROLL, 4, 16))
            self.assertEqual(pool.counts, (2*UNROLL+4, 2*UNROLL+2))
            self.assertEqual(pool.size, pool.capacity)
            self.assertEqual((obs[:, 0] == WALK).sum(), 2)
            torch.testing.assert_close(obs[:, 1]/500, target[0, :, 0])
            self.assertEqual([x.shape for x in state], [(10, 4, n) for n in (3, 4, 3, 3)])
            for field, offset in zip(state, (0, 3, 7, 10), strict=True):
                torch.testing.assert_close(field[1, :, 0], obs[:, 1] + 13 + offset)
            both = torch.cat((target, pool.next_batch()[2]), dim=1)
            ids = (500*both[..., 0]).round()
            self.assertEqual(sorted(ids[0].tolist()), [2, 3, 100, 101, 200, 201, 300, 301])
            self.assertTrue((ids.diff(dim=0) == 1).all())
        finally:
            done.set()
            thread.join(timeout=3)
        self.assertFalse(thread.is_alive())
        self.assertIsNone(pool.next_batch())

    def test_temporal_feedback(self):
        torch.manual_seed(4)
        policy = WalkerPolicy()
        obs = torch.rand(2, N_OBS)
        obs[:, 0] = torch.tensor([WALK, REST])
        ticks = []
        calls = []

        def advance(state, actions):
            calls.append((state, actions))
            # Distinct readings at each substep exercise the final-sample
            # and mean-sample paths separately, including both batch lanes.
            signal = state[0] + actions[:, 0] + torch.arange(SUBSTEPS)[:, None]*.01
            angles = signal[:, None].expand(-1, 8, -1)
            forces = 100*actions
            pads = signal[:, None, :, None].expand(-1, 4, -1, 3)
            gravity = signal[..., None].expand(-1, -1, 3)
            return (signal[-1]*.1,), (angles, forces, pads, None, gravity, None)

        hook = policy.register_forward_hook(lambda _, inputs, outputs: ticks.append((inputs, outputs)))
        result, pads = policy.unroll(obs, (torch.zeros(2),), advance)
        hook.remove()
        self.assertEqual(result.shape, (25, 2, 16))
        self.assertEqual(ticks[0][1][1].shape, (2, MEMORY))
        self.assertEqual(len(calls), UNROLL)
        self.assertEqual(pads.shape, (UNROLL*SUBSTEPS, 4, 2, 3))
        self.assertTrue(((result >= 0) & (result <= 1)).all())
        expected = torch.zeros(2)
        for i, ((state,), actions) in enumerate(calls):
            pulls, memory = ticks[i][1]
            torch.testing.assert_close(state, expected)
            torch.testing.assert_close(actions, pulls.T.expand(SUBSTEPS, -1, -1))
            if i == UNROLL-1:
                break
            inputs, carried = ticks[i+1][0]
            torch.testing.assert_close(carried, memory)
            signal = expected + pulls[:, 0]
            last = signal + (SUBSTEPS-1)*.01
            mean = signal + (SUBSTEPS-1)*.005
            torch.testing.assert_close(inputs[:, 0], obs[:, 0])
            torch.testing.assert_close(inputs[:, 1:17], 100*pulls)
            torch.testing.assert_close(inputs[:, 17:25], last[:, None].expand(-1, 8))
            torch.testing.assert_close(inputs[:, 25:41], pulls)
            torch.testing.assert_close(inputs[:, 41:], mean[:, None].expand(-1, 15))
            expected = last*.1
        # Isolate the sensor path from the direct muscle and memory paths.
        sensor = ticks[1][0][0][:, 17:25]
        grad, = torch.autograd.grad(sensor.sum(), ticks[0][1][0], retain_graph=True)
        torch.testing.assert_close(grad[:, 0], torch.full((2,), 8.))
        for g in torch.autograd.grad(result[-1].square().mean(), ticks[0][1]):
            self.assertTrue(g.isfinite().all())
            self.assertGreater(g.abs().max().item(), 1e-10)

    @unittest.skipUnless(os.getenv("MIRANDA_TEST_HOTFISH"), "requires Vulkan")
    def test_closed_loop_sensor_gradients(self):
        from hotfish import direct
        from simple.model import WalkerSimulation, build_model, compile_rollout
        from simple.nn import live_observation, rollout_observations

        torch.manual_seed(2)
        device = direct.Device()
        try:
            walker = WalkerSimulation(device)
            walker.reset(solve_gait().initial_state(12))
            obs = live_observation(walker, WALK)[None]
            state = tuple(torch.from_numpy(x) for x in walker.rigid_state())
            rollout = compile_rollout(device, build_model(), checkpoint_interval=1).as_torch()
            policy = WalkerPolicy()
            ticks = []
            hook = policy.register_forward_hook(lambda _, x, y: ticks.append((x[0], y[0])))
            predicted, pads = policy.unroll(obs, state, rollout, ticks=IMPULSE_TICKS+1)
            hook.remove()
            # Independent replay of exactly the same actions in one Hotfish call.
            with torch.no_grad():
                actions = predicted[:-1].transpose(1, 2).repeat_interleave(SUBSTEPS, dim=0)
                _, readings = rollout(state, actions)
                expected = rollout_observations(WALK, actions, readings)
                actual = torch.stack([inputs for inputs, _ in ticks[1:]])
                torch.testing.assert_close(actual, expected, rtol=1e-3, atol=1e-3)
            # Only measure angles, excluding direct memory and previous-action inputs.
            grad, = torch.autograd.grad(ticks[-1][0][:, 17:25].square().mean(), ticks[0][1],
                                        retain_graph=True)
            self.assertTrue(grad.isfinite().all())
            self.assertGreater(grad.abs().max().item(), 1e-6)
            replayed = teacher_impulse(rollout, state, predicted)
            self.assertFalse(replayed.requires_grad)
            torch.testing.assert_close(forward_impulse(pads), replayed, rtol=1e-3, atol=1e-3)
            impulse_grad, = torch.autograd.grad(forward_impulse(pads).sum(), ticks[0][1])
            self.assertTrue(impulse_grad.isfinite().all())
            self.assertGreater(impulse_grad.abs().max().item(), 1e-6)
        finally:
            device.wait_idle()

    @unittest.skipUnless(os.getenv("MIRANDA_TEST_HOTFISH"), "requires Vulkan")
    def test_simulate_train_and_resume(self):
        torch.set_num_threads(1)
        with TemporaryDirectory() as directory:
            config = TrainingConfig(workers=3, recovery_iterations=1, batch_size=64,
                                    checkpoint=Path(directory) / "policy.pt")
            gait, rest = solve_gait(), solve_rest()
            trainer = Trainer(config, gait, rest)
            initial = trainer.latest
            deadline = monotonic() + 180
            try:
                trainer.start()
                # One dedicated walk and both lanes of the recovery batch.
                while (not trainer.pool.counts[0] or trainer.pool.counts[1] < 2*108
                       or not trainer.latest.losses):
                    trainer.check()
                    self.assertLess(monotonic(), deadline)
                    sleep(.1)
                # Let SGD consume a batch from the mixed pool.
                step = trainer.latest.losses[-1][0]
                while trainer.latest.losses[-1][0] < step+3:
                    trainer.check()
                    self.assertLess(monotonic(), deadline)
                    sleep(.1)
            finally:
                trainer.close()
            self.assertEqual(len(trainer.simulations), 2)
            self.assertFalse(any(p.is_alive() for p in trainer.simulations))
            self.assertFalse(any(t.is_alive() for t in trainer.threads))
            self.assertTrue(any(not torch.equal(v, initial.weights[k]) for k, v in trainer.latest.weights.items()))
            self.assertTrue(np.isfinite(trainer.latest.losses).all())
            for _, total, pulls, change, impulse in trainer.latest.losses:
                self.assertAlmostEqual(total, pulls + change + impulse, places=6)
            resumed = Trainer(config, gait, rest)
            try:
                self.assertEqual(resumed.latest.losses, trainer.latest.losses)
                torch.testing.assert_close(resumed.latest.weights, trainer.latest.weights)
            finally:
                resumed.close()
