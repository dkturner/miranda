import unittest
from types import SimpleNamespace

import numpy as np
import torch

from miranda_motor.course import LEVELS
from miranda_motor.rig import Rig
from miranda_motor.tasks import WALK
from miranda_motor.walk_first_step import FirstStepTeacher
from miranda_motor.walk_cycle import CyclicStepTeacher


class LaunchTests(unittest.TestCase):
    @staticmethod
    def lanes(n):
        rig = Rig()
        joints = len(rig.joints)
        span = torch.tensor(np.ptp(rig.limits, axis=1) * .45, dtype=torch.float32).clamp(.4, 1.1)
        env = SimpleNamespace(n=n, j=joints, rig=rig, place="cpu", dt=1/60,
                              origin=torch.zeros(n, 3), pairs=SimpleNamespace(span=span),
                              task=SimpleNamespace(age=torch.zeros(n, dtype=torch.long), step_count=torch.zeros(n)),
                              joint=torch.zeros(n, joints, 2), vel=torch.zeros(n, 2, 3),
                              ang=torch.zeros(n, 3), foot=torch.zeros(n, 2, 3), com_relative=torch.zeros(n, 3),
                              poses=torch.zeros(n, 2, 7), load=torch.zeros(n, 2, 3),
                              pelvis_site=0, foot_sites=[1, 2], state={"yaw": torch.ones(n) * .25, "speed": torch.zeros(n), "side_speed": torch.zeros(n), "height": torch.ones(n), "lateral": torch.zeros(n)},
                              clips=torch.zeros(WALK*len(LEVELS)+1, 45, 3, 3))
        env.poses[:, :, 6] = 1.
        env.ang[:, 2] = .4
        env.load[:, 0] = 220.
        env.targets = lambda tick: torch.zeros(n, 3, 3)
        return env

    def test_mixed_lanes_and_independent_reset(self):
        single = FirstStepTeacher(self.lanes(1))
        batched = FirstStepTeacher(self.lanes(2))
        values = [single.action(tick) for tick in range(6)]
        for tick in range(6):
            second = max(0, tick-2)
            commands = batched.action(torch.tensor([tick, second]))
            torch.testing.assert_close(commands[0], values[tick][0])
            torch.testing.assert_close(commands[1], values[second][0])
        with self.assertRaises(ValueError):
            single.action(single.ticks)

    def test_cyclic_teacher_switches_on_contact_and_resets_lanes_independently(self):
        env = self.lanes(2)
        teacher = CyclicStepTeacher(env)
        first = teacher.action(0).clone()
        for tick in range(1, 27):
            command = teacher.action(tick)
        self.assertFalse(teacher.mirror.any())
        self.assertEqual(command.shape, (2, env.j * 3))
        env.task.step_count[1] += 1
        teacher.action(27)
        self.assertEqual(teacher.mirror.tolist(), [False, True])
        command = teacher.action(torch.tensor([28, 0]))
        self.assertFalse(teacher.mirror.any())
        torch.testing.assert_close(command[1], first[1])

    def test_mixed_capture_profiles_match_individual_runs(self):
        env = self.lanes(8)
        mixed = CyclicStepTeacher(env, profile="mixed")
        advancing = CyclicStepTeacher(env)
        transfer = CyclicStepTeacher(env, profile="transfer")
        recovery = CyclicStepTeacher(env, profile="recovery")
        for tick in range(65):
            env.task.step_count.fill_(int(tick >= 24))
            command = mixed.action(tick)
            longer_steps = advancing.action(tick)
            stable_transfer = transfer.action(tick)
            catch = recovery.action(tick)
            ordinary = [0, 1, 2, 4, 5, 6]
            torch.testing.assert_close(command[ordinary], longer_steps[ordinary])
            torch.testing.assert_close(command[7], catch[7])
            torch.testing.assert_close(command[3], stable_transfer[3])
        self.assertFalse(torch.allclose(longer_steps, stable_transfer))
        self.assertFalse(torch.allclose(longer_steps, catch))
