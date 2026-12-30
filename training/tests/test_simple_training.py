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
from simple.model import SUBSTEPS
from simple.nn import MEMORY, N_OBS, REST, UNROLL, WALK, WalkerPolicy
from simple.sensors import Sensors
from simple.trainer import Phase, Trainer, TrainingConfig


class TestFrames(unittest.TestCase):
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
        rows = record(walker, WALK, actions, Event(), start_tick=167)
        np.testing.assert_equal(rows[:, -16:].numpy(), actions)
        np.testing.assert_equal(rows[:, N_OBS-1].numpy(), [167, 168, 169])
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
        obs[:, -1] = torch.tensor([165, 0])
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
        result = policy.unroll(obs, (torch.zeros(2),), advance)
        hook.remove()
        self.assertEqual(result.shape, (25, 2, 16))
        self.assertEqual(ticks[0][1][1].shape, (2, MEMORY))
        self.assertEqual(len(calls), UNROLL-1)
        self.assertTrue(((result >= 0) & (result <= 1)).all())
        expected = torch.zeros(2)
        for i, ((state,), actions) in enumerate(calls):
            pulls, memory = ticks[i][1]
            inputs, carried = ticks[i+1][0]
            torch.testing.assert_close(state, expected)
            torch.testing.assert_close(actions, pulls.T.expand(SUBSTEPS, -1, -1))
            torch.testing.assert_close(carried, memory)
            signal = expected + pulls[:, 0]
            last = signal + (SUBSTEPS-1)*.01
            mean = signal + (SUBSTEPS-1)*.005
            torch.testing.assert_close(inputs[:, 0], obs[:, 0])
            torch.testing.assert_close(inputs[:, 1:17], 100*pulls)
            torch.testing.assert_close(inputs[:, 17:25], last[:, None].expand(-1, 8))
            torch.testing.assert_close(inputs[:, 25:41], pulls)
            torch.testing.assert_close(inputs[:, 41:56], mean[:, None].expand(-1, 15))
            torch.testing.assert_close(inputs[:, -1], obs[:, -1] + i + 1)
            expected = last*.1
        # Isolate the sensor path from the direct muscle and memory paths.
        sensor = ticks[1][0][0][:, 17:25]
        grad, = torch.autograd.grad(sensor.sum(), ticks[0][1][0], retain_graph=True)
        torch.testing.assert_close(grad[:, 0], torch.full((2,), 8.))
        for g in torch.autograd.grad(result[-1].square().mean(), ticks[0][1]):
            self.assertTrue(g.isfinite().all())
            self.assertGreater(g.abs().max().item(), 1e-10)

        # Block boundaries leave the rollout unchanged and stop only the
        # physical and previous-action gradients. Memory still crosses them.
        ticks.clear()
        hook = policy.register_forward_hook(lambda _, inputs, outputs: ticks.append((inputs, outputs)))
        blocked = policy.unroll(obs, (torch.zeros(2),), advance, physics_grad_ticks=2)
        hook.remove()
        torch.testing.assert_close(blocked, result)
        self.assertTrue(ticks[1][0][0].requires_grad)
        self.assertFalse(ticks[2][0][0].requires_grad)
        memory_grad, = torch.autograd.grad(blocked[-1].sum(), ticks[0][1][1])
        self.assertGreater(memory_grad.abs().max().item(), 0.)

    def test_walk_clock_wraps_and_is_silent_at_rest(self):
        policy = WalkerPolicy(gait_ticks=96)
        spectrum = torch.fft.rfft(policy.clock, dim=0).abs()
        self.assertEqual(spectrum.argmax(0).tolist(), [1, 2, 4, 8, 16, 32]*2 + [3, 5, 7, 9]*2)
        torch.testing.assert_close(policy.clock[48:, 12:], -policy.clock[:48, 12:], atol=1e-5, rtol=0.)
        obs = torch.zeros(5, N_OBS)
        obs[:3, 0] = WALK
        obs[:, -1] = torch.tensor([0, 1, 96, 0, 1])
        with torch.no_grad():
            actions, memory = policy(obs)
        for output in (actions, memory):
            torch.testing.assert_close(output[0], output[2])
            self.assertFalse(torch.allclose(output[0], output[1]))
            torch.testing.assert_close(output[3], output[4])

    def test_overfit_feedback_uses_recorded_sensors_and_own_pulls(self):
        torch.manual_seed(4)
        policy = WalkerPolicy()
        obs = torch.rand(UNROLL, 3, N_OBS, requires_grad=True)
        ticks = []
        hook = policy.register_forward_hook(lambda _, x, y: ticks.append((x, y)))
        output = policy.imitate_recording(obs)
        hook.remove()
        self.assertEqual(output.shape, (UNROLL, 3, 16))
        torch.testing.assert_close(ticks[0][0][0], obs[0])
        for t in range(1, UNROLL):
            inputs, memory = ticks[t][0]
            torch.testing.assert_close(inputs[:, :25], obs[t, :, :25])
            torch.testing.assert_close(inputs[:, 41:], obs[t, :, 41:])
            torch.testing.assert_close(inputs[:, 25:41], output[t-1])
            torch.testing.assert_close(memory, ticks[t-1][1][1])
        grad, = torch.autograd.grad(output.square().mean(), obs)
        self.assertEqual(grad[1:, :, 25:41].abs().max().item(), 0.)
        self.assertGreater(grad[0, :, 25:41].abs().max().item(), 0.)

    def test_residual_layer_starts_near_identity_and_learns(self):
        torch.manual_seed(7)
        policy = WalkerPolicy()
        layer = policy.network[5]
        features = torch.randn(32, 1024)
        correction = layer(features) - features
        relative = correction.norm().item() / features.norm().item()
        self.assertGreater(relative, 0.)
        self.assertLess(relative, .002)
        actions, _ = policy(torch.rand(4, N_OBS))
        actions.square().mean().backward()
        for parameter in layer.parameters():
            self.assertGreater(parameter.grad.norm().item(), 0.)

    def test_resume_before_residual_layer_preserves_parameters_and_optimizer(self):
        gait, rest = solve_gait(), solve_rest()
        for step in (1, 3):
            with self.subTest(step=step), TemporaryDirectory() as directory:
                path = Path(directory) / "phases.pt"
                config = TrainingConfig(overfit_steps=2, walk_steps=1, checkpoint=path)
                old = Trainer(config, gait, rest)
                try:
                    del old.policy.network[5]
                    old.step = step - 1
                    old.optimizer = old._optimizer()
                    actions, _ = old.policy(torch.rand(4, N_OBS, device=old.device))
                    old._update(actions, torch.zeros_like(actions))
                    old._save()
                finally:
                    old.close()

                new = Trainer(config, gait, rest)
                try:
                    self.assertEqual(new.step, step)
                    self.assertEqual(new.history, old.history)
                    for name, parameter in new.policy.named_parameters():
                        if name.startswith("network.5."):
                            self.assertNotIn(parameter, new.optimizer.state)
                            continue
                        old_name = name.replace("network.6.", "network.5.").replace("network.8.", "network.7.")
                        original = old.policy.get_parameter(old_name)
                        self.assertTrue(torch.equal(parameter, original))
                        torch.testing.assert_close(new.optimizer.state[parameter],
                                                   old.optimizer.state[original], rtol=0, atol=0)
                    actions, _ = new.policy(torch.rand(4, N_OBS, device=new.device))
                    new._update(actions, torch.zeros_like(actions))
                    for parameter in new.policy.network[5].parameters():
                        self.assertIn(parameter, new.optimizer.state)
                finally:
                    new.close()

    def test_clock_upgrade_preserves_memory_weights_and_optimizer(self):
        gait, rest = solve_gait(), solve_rest()
        for step in (1, 3):
            with self.subTest(step=step), TemporaryDirectory() as directory:
                path = Path(directory) / "phases.pt"
                config = TrainingConfig(overfit_steps=2, walk_steps=1, checkpoint=path)
                old = Trainer(config, gait, rest)
                try:
                    old.policy.clock = old.policy.clock[:, :12].clone()
                    old.policy.network[0] = torch.nn.Linear(80, 1024).to(old.device)
                    old.step = step - 1
                    old.optimizer = old._optimizer()
                    obs = torch.rand(8, N_OBS, device=old.device)
                    obs[:, 0] = WALK
                    obs[:, -1] = torch.arange(8, device=old.device)
                    memory = torch.randn(8, MEMORY, device=old.device)
                    actions, _ = old.policy(obs, memory)
                    old._update(actions, torch.zeros_like(actions))
                    old._save()
                finally:
                    old.close()

                new = Trainer(config, gait, rest)
                try:
                    torch.testing.assert_close(new.policy(obs, memory), old.policy(obs, memory))
                    before = old.policy.network[0].weight
                    after = new.policy.network[0].weight
                    def check_columns(x, y):
                        self.assertTrue(torch.equal(x[:, :68], y[:, :68]))
                        self.assertTrue(torch.equal(x[:, -MEMORY:], y[:, -MEMORY:]))
                        self.assertEqual(y[:, 68:76].count_nonzero().item(), 0)
                    check_columns(before, after)
                    for key, value in old.optimizer.state[before].items():
                        saved = new.optimizer.state[after][key]
                        if value.ndim == 2:
                            check_columns(value, saved)
                        else:
                            self.assertTrue(torch.equal(value, saved))
                    actions, _ = new.policy(obs, memory)
                    new._update(actions, torch.zeros_like(actions))
                    self.assertGreater(after[:, 68:76].norm().item(), 0.)
                finally:
                    new.close()

    def test_phase_boundaries_and_resume(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "phases.pt"
            config = TrainingConfig(overfit_steps=3, walk_steps=5, checkpoint=path)
            gait, rest = solve_gait(), solve_rest()
            trainer = Trainer(config, gait, rest)
            try:
                self.assertIsInstance(trainer.optimizer, torch.optim.Adam)
                trainer.step = 2
                trainer._save()
                trainer.step = 3
                self.assertEqual(trainer.phase, Phase.WALK)
                self.assertEqual(trainer._snapshot().phase_step, 0)
                trainer.step = 8
                self.assertEqual(trainer.phase, Phase.RECOVERY)
            finally:
                trainer.close()
            resumed = Trainer(TrainingConfig(checkpoint=path), gait, rest)
            try:
                self.assertEqual(resumed.phase, Phase.OVERFIT)
                self.assertEqual(resumed.latest.phase_step, 2)
                self.assertEqual(resumed.latest.phase_length, 3)
                self.assertEqual(resumed.walk_steps, 5)
            finally:
                resumed.close()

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
            obs = live_observation(walker, WALK, 12)[None]
            state = tuple(torch.from_numpy(x) for x in walker.rigid_state())
            rollout = compile_rollout(device, build_model(), checkpoint_interval=1).as_torch()
            policy = WalkerPolicy()
            ticks = []
            hook = policy.register_forward_hook(lambda _, x, y: ticks.append((x[0], y[0])))
            predicted = policy.unroll(obs, state, rollout, ticks=4)
            hook.remove()
            # Independent replay of exactly the same actions in one Hotfish call.
            with torch.no_grad():
                actions = predicted[:-1].transpose(1, 2).repeat_interleave(SUBSTEPS, dim=0)
                _, readings = rollout(state, actions)
                expected = rollout_observations(WALK, actions, readings, start_tick=12)
                actual = torch.stack([inputs for inputs, _ in ticks[1:]])
                torch.testing.assert_close(actual, expected, rtol=1e-3, atol=1e-3)
            # Only measure angles, excluding direct memory and previous-action inputs.
            grad, = torch.autograd.grad(ticks[-1][0][:, 17:25].square().mean(), ticks[0][1])
            self.assertTrue(grad.isfinite().all())
            self.assertGreater(grad.abs().max().item(), 1e-6)
        finally:
            device.wait_idle()

    @unittest.skipUnless(os.getenv("MIRANDA_TEST_HOTFISH"), "requires Vulkan")
    def test_simulate_train_and_resume(self):
        torch.set_num_threads(1)
        with TemporaryDirectory() as directory:
            config = TrainingConfig(workers=3, recovery_iterations=1, batch_size=64,
                                    overfit_steps=3, walk_steps=4,
                                    checkpoint=Path(directory) / "policy.pt")
            gait, rest = solve_gait(), solve_rest()
            trainer = Trainer(config, gait, rest)
            initial = trainer.latest
            updates = []
            def log_step(predictions, targets):
                updates.append((trainer.phase, trainer.pool.counts))
                Trainer._update(trainer, predictions, targets)

            trainer._update = log_step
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
            self.assertEqual(updates[:3], [(Phase.OVERFIT, (0, 0))]*3)
            self.assertEqual([phase for phase, _ in updates[3:7]], [Phase.WALK]*4)
            self.assertTrue(all(walk and not rest for _, (walk, rest) in updates[3:7]))
            self.assertTrue(all(phase == Phase.RECOVERY and walk and rest
                                for phase, (walk, rest) in updates[7:]))
            self.assertIsInstance(trainer.optimizer, torch.optim.SGD)
            self.assertTrue(np.isfinite(trainer.overfit_mse))
            self.assertFalse(any(p.is_alive() for p in trainer.simulations))
            self.assertFalse(any(t.is_alive() for t in trainer.threads))
            self.assertTrue(any(not torch.equal(v, initial.weights[k]) for k, v in trainer.latest.weights.items()))
            self.assertTrue(np.isfinite(trainer.latest.losses).all())
            resumed = Trainer(config, gait, rest)
            try:
                self.assertEqual(resumed.phase, Phase.RECOVERY)
                self.assertEqual(resumed.latest.phase_step, len(updates)-7)
                self.assertEqual(resumed.latest.overfit_mse, trainer.overfit_mse)
                self.assertEqual(resumed.latest.losses, trainer.latest.losses)
                torch.testing.assert_close(resumed.latest.weights, trainer.latest.weights)
            finally:
                resumed.close()
