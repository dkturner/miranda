import os
from pathlib import Path
from queue import Queue
from tempfile import TemporaryDirectory
from threading import Event, Thread
from time import monotonic, sleep
import unittest

import numpy as np
import torch

from simple.frames import FramePool, record
from simple.ik import solve_gait, solve_rest
from simple.nn import MEMORY, N_OBS, REST, UNROLL, WALK, WalkerPolicy
from simple.sensors import Sensors
from simple.trainer import Trainer, TrainingConfig


class TestFrames(unittest.TestCase):
    def test_action_follows_observation(self):
        class Simulation:
            torso_position = [0., 0., 0.]
            sensors = Sensors.empty()
            spring_forces = (0.,) * 16
            previous_activations = (0.,) * 16

            def joint_state(self):
                return [(self.previous_activations[0], 0.)] * 8

            def step(self, action):
                self.previous_activations = tuple(action)
                self.spring_forces = tuple(100*x for x in action)

        walker = Simulation()
        actions = np.repeat(np.array([[.25], [.5], [.75]]), 16, axis=1)
        rows = record(walker, WALK, actions, Event())
        np.testing.assert_equal(rows[:, N_OBS:].numpy(), actions)
        np.testing.assert_equal(rows[:, 25:41].numpy(), np.vstack((np.zeros(16), actions[:-1])))
        np.testing.assert_equal(rows[:, 17].numpy(), [0., .25, .5])
        stop = record(walker, REST, actions[:1], Event())
        self.assertEqual(stop[0, 0], REST)
        self.assertEqual(stop[0, 1], 75.)
        self.assertEqual(stop[0, 25], .75)

    def test_bounded_shuffled_batches_and_shutdown(self):
        incoming = Queue()
        done = Event()
        pool = FramePool(4*UNROLL+4, 4, 123, done, incoming)

        def episode(command, start, length):
            data = torch.zeros(length, N_OBS+16)
            data[:, 0] = command
            data[:, 1] = torch.arange(length) + start
            data[:, N_OBS] = data[:, 1]/500
            return data

        # Evict the first two ticks, keeping two windows per episode.
        pool._append(episode(WALK, 0, UNROLL+3))
        pool._append(episode(WALK, 100, UNROLL+1))
        pool._append(episode(REST, 200, UNROLL+1))
        incoming.put(episode(REST, 300, UNROLL+1).numpy())
        thread = Thread(target=pool.shuffle)
        thread.start()
        try:
            obs, target = pool.next_batch()
            self.assertEqual(obs.shape, (UNROLL, 4, N_OBS))
            self.assertEqual(target.shape, (UNROLL, 4, 16))
            self.assertEqual(pool.counts, (2*UNROLL+4, 2*UNROLL+2))
            self.assertEqual(pool.size, pool.capacity)
            self.assertEqual((obs[0, :, 0] == WALK).sum(), 2)
            torch.testing.assert_close(obs[..., 1]/500, target[..., 0])
            both = torch.cat((obs, pool.next_batch()[0]), dim=1)
            self.assertEqual(sorted(both[0, :, 1].tolist()), [2, 3, 100, 101, 200, 201, 300, 301])
            self.assertTrue((both[..., 1].diff(dim=0) == 1).all())
        finally:
            done.set()
            thread.join(timeout=3)
        self.assertFalse(thread.is_alive())
        self.assertIsNone(pool.next_batch())

    def test_temporal_feedback(self):
        torch.manual_seed(4)
        policy = WalkerPolicy()
        obs = torch.rand(UNROLL, 2, N_OBS)
        ticks = []
        hook = policy.register_forward_hook(lambda _, inputs, outputs: ticks.append(outputs))
        result = policy.unroll(obs)
        hook.remove()
        self.assertEqual(result.shape, (25, 2, 16))
        self.assertEqual(ticks[0][1].shape, (2, 12))
        self.assertTrue(((result >= 0) & (result <= 1)).all())
        # An error only at the last tick must teach the first tick's
        # feedback, even though there are no direct targets for memory.
        grads = torch.autograd.grad(result[-1].square().mean(), ticks[0])
        for g in grads:
            self.assertTrue(g.isfinite().all())
            self.assertGreater(g.abs().max().item(), 1e-10)
        with torch.no_grad():
            # No later teacher actions should leak through the observations.
            obs[1:, :, 25:41] = float("nan")
            torch.testing.assert_close(policy.unroll(obs), result)
            memory = torch.zeros(2, MEMORY)
            previous = obs[0, :, 25:41]
            for frame, expected in zip(obs, result, strict=True):
                live = frame.clone()
                live[:, 25:41] = previous
                previous, memory = policy(live, memory)
                torch.testing.assert_close(previous, expected)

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
            resumed = Trainer(config, gait, rest)
            try:
                self.assertEqual(resumed.latest.losses, trainer.latest.losses)
                torch.testing.assert_close(resumed.latest.weights, trainer.latest.weights)
            finally:
                resumed.close()
