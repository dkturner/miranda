"""Deterministic synthetic signal tests for the evaluation criteria, independent of physics."""

import unittest

import torch

from miranda_motor.tasks import COMMAND_NAMES, CROUCH, GRASP, RUN, STAND, WALK, Tasks


def lanes(skills, difficulty=1.0):
    n = len(skills)
    t = Tasks(n, "cpu", 1 / 60, 1.238)
    t.reset(torch.arange(n), torch.tensor(skills), torch.full((n,), float(difficulty)))
    s = {
        k: torch.zeros(n)
        for k in (
            "height",
            "up",
            "pelvis_up",
            "forward",
            "lateral",
            "speed",
            "side_speed",
            "yaw",
            "reach",
            "lift",
            "object_speed",
            "object_clearance",
        )
    }
    for k in ("pinch", "dropped", "invalid", "ground_hit"):
        s[k] = torch.zeros(n, dtype=torch.bool)
    for k in ("clearance", "foot_forward", "slip", "knee"):
        s[k] = torch.zeros(n, 2)
    s["contact"] = torch.ones(n, 2, dtype=torch.bool)
    s["height"][:] = t.height
    s["up"][:] = 1.0
    s["pelvis_up"][:] = 1.0
    return t, s


class SkillTests(unittest.TestCase):
    def test_mixed_lane_reset_and_failures(self):
        t, s = lanes([STAND, CROUCH, WALK, RUN, GRASP])
        self.assertEqual(t.command().shape, (5, len(COMMAND_NAMES)))
        self.assertEqual(t.horizon.tolist(), [360, 300, 420, 420, 360])
        s["ground_hit"][0] = True
        s["height"][1] = float("nan")
        s["dropped"][2:] = True
        s["up"][3] = 0.2
        rate, fail, finished, ok = t.step(s)
        self.assertEqual(fail.tolist(), [True, True, False, True, True])
        self.assertTrue(torch.isfinite(rate).all())
        self.assertFalse(finished.any())
        self.assertFalse(ok.any())
        before = t.command().clone()
        t.reset(torch.tensor([1, 3]), torch.tensor([STAND, WALK]), torch.zeros(2))
        self.assertEqual(t.age.tolist(), [1, 0, 1, 0, 1])
        self.assertEqual(t.horizon.tolist(), [360, 90, 420, 240, 360])
        torch.testing.assert_close(before[[0, 2, 4]], t.command()[[0, 2, 4]])

    def test_stand_finish_and_stability(self):
        t, s = lanes([STAND] * 4, 0)
        s["forward"][1] = 0.44
        s["slip"][2] = 0.9
        for i in range(90):
            if i == 89:
                s["contact"][3] = False
            _, _, finished, ok = t.step(s)
            if i < 89:
                self.assertFalse(ok.any())
        self.assertTrue(finished.all())
        self.assertEqual(ok.tolist(), [True, False, False, False])

    def test_crouch_requires_hold_and_rise(self):
        t, s = lanes([CROUCH] * 4)
        for i in range(300):
            depth = t.command()[0, 7]
            s["height"][[0, 1, 2]] = t.height - depth
            s["knee"][[0, 1, 3]] = 1.0
            if i >= 170:
                s["height"][1] = t.height - 0.36
            _, fail, _, ok = t.step(s)
            self.assertFalse(fail.any())
        self.assertEqual(ok.tolist(), [True, False, False, False])
        self.assertGreater(t.metrics()["crouch_hold_s"][0], 0.8)

    def test_static_shallow_squat_cannot_pass_as_a_crouch_cycle(self):
        t, s = lanes([CROUCH], 0.0)
        s["height"] -= 0.05
        s["knee"] += 0.28
        for _ in range(int(t.horizon[0])):
            _, _, _, ok = t.step(s)
        self.assertFalse(ok.any())

    def test_walk_and_run_need_distinct_strides(self):
        # 0 good walk, 1 good run, 2 walking at running speed, 3 zero lift,
        # 4 sliding, 5 same foot repeatedly, 6 hopping, 7 two feet airborne at walk speed.
        t, s = lanes([WALK, RUN, RUN, WALK, WALK, WALK, RUN, WALK])
        s["speed"][:] = torch.tensor([1.35, 3.2, 3.2, 1.35, 1.35, 1.35, 3.2, 1.35])
        for i in range(420):
            s["forward"] += s["speed"] / 60
            s["contact"][:] = True
            foot = (i // 20) % 2
            if i % 20 >= 3:
                s["contact"][:, foot] = False
                s["contact"][5] = torch.tensor([False, True])
                s["contact"][6] = False
            if i % 20 >= 16:
                s["contact"][[1, 7]] = False
            s["clearance"][:] = 0.05 * (~s["contact"])
            s["clearance"][3] = 0.0
            s["foot_forward"] += (~s["contact"]) * (s["speed"][:, None] / 30)
            s["slip"][4] = 1.0
            _, _, _, ok = t.step(s)
        self.assertEqual(ok.tolist(), [True, True, False, False, False, False, False, False])
        self.assertEqual(t.metrics()["flights"][0], 0)
        self.assertGreater(t.metrics()["flights"][1], 4)

    def test_grasp_requires_antipodal_lift_and_hold(self):
        t, s = lanes([GRASP] * 6)
        s["lift"].fill_(0.16)
        s["object_clearance"].fill_(0.14)
        s["pinch"].fill_(True)
        s["pinch"][1] = False
        s["object_speed"][2] = 2.5
        s["object_clearance"][3] = 0.0
        s["lift"][4] = 0.04
        for i in range(360):
            if i == 350:
                s["pinch"][5] = False
            _, fail, _, ok = t.step(s)
        self.assertFalse(fail.any())
        self.assertEqual(ok.tolist(), [True, False, False, False, False, False])
        self.assertGreater(t.metrics()["grip_hold_s"][0], 0.8)


if __name__ == "__main__":
    unittest.main()
