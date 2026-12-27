import unittest

import numpy as np
import torch

from miranda_motor.course import LEVELS, NAMES, MarkerCourse
from miranda_motor.marker_clips import Landmarks, animation, grip_apertures, MARKER_COUNT
from miranda_motor.marker_policy import MarkerMotor, MarkerAgent, N_OBS
from miranda_motor.rig import Rig


class MarkerTracking(unittest.TestCase):
    def test_whole_pose_settles_after_arm_lowering_and_respects_grasp_offsets(self):
        from types import SimpleNamespace
        from miranda_motor.marker_clips import SETTLE_TICKS, settled_ticks
        from miranda_motor.marker_world import MarkerSimulator
        from miranda_motor.tasks import STAND

        rig = Rig()
        stand = torch.from_numpy(animation(rig, Landmarks(rig), STAND, 0.))
        env = SimpleNamespace(clips=torch.stack((stand, stand[-1:].expand_as(stand))),
                              clip_ids=torch.tensor([0, 1]), clip_shift=torch.zeros(2, 3),
                              hand_shift=torch.tensor([[0., 0., 0.], [.1, 0., 0.]]),
                              grasp_sites=[4, 16, 18], dt=1/60,
                              task=SimpleNamespace(horizon=torch.tensor([90, 90])))
        ticks = torch.arange(90 + SETTLE_TICKS).expand(2, -1)
        mask = settled_ticks(MarkerSimulator.target_frames(env, ticks))
        self.assertEqual(mask.shape, (2, 90))
        torch.testing.assert_close(mask[0], torch.arange(90) >= 48)
        torch.testing.assert_close(mask[1], torch.arange(90) >= 30)

    def test_brief_pause_is_not_a_hold(self):
        from miranda_motor.marker_clips import SETTLE_TICKS, settled_ticks

        targets = torch.zeros(1, 2*SETTLE_TICKS + 1, MARKER_COUNT, 3)
        targets[:, SETTLE_TICKS:, 0, 1] = .01
        mask = settled_ticks(targets)
        self.assertFalse(mask[0, :-1].any())
        self.assertTrue(mask[0, -1])

    def test_standing_variants_settle_into_relaxed_arms(self):
        from miranda_motor.pretrain import animation_variants
        from miranda_motor.tasks import STAND

        rig = Rig()
        sites = Landmarks(rig)
        for i, (q, root) in enumerate(animation_variants(rig, STAND)):
            with self.subTest(clip=i):
                arms = q[:, rig.arm_joints]
                np.testing.assert_allclose(arms[0], 0.)
                # Even the randomized gaze settles before the final hold.
                np.testing.assert_allclose(q[len(q)*2//3:] - q[-1], 0.)
                pose = sites.forward(rig, q[-1:], root[-1:])[0]
                for side in (".L", ".R"):
                    shoulder = pose[sites.names.index("shoulder" + side)]
                    arm = pose[sites.names.index("elbow" + side)] - shoulder
                    hand = pose[sites.names.index("hand" + side)] - shoulder
                    angle = np.degrees(np.arctan2(np.linalg.norm(arm[:2]), -arm[2]))
                    self.assertAlmostEqual(angle, 9.3, delta=1.)
                    self.assertAlmostEqual(abs(hand[0]), .045, delta=.006)
                    self.assertAlmostEqual(hand[2], -.66, delta=.01)

    def test_initial_tension_leaves_arms_nearly_released(self):
        from miranda_motor.muscle import excitation

        rig = Rig()
        actor = MarkerMotor()
        reference, drive, tension = actor.feedback[-1].bias.detach().chunk(3)
        self.assertEqual(torch.count_nonzero(reference).item(), 0)
        self.assertEqual(torch.count_nonzero(drive).item(), 0)
        expected = torch.full_like(tension, .30)
        self.assertEqual(len(rig.arm_joints), 12)
        expected[rig.arm_joints] = .025
        torch.testing.assert_close(excitation(drive, tension), expected[:, None].expand(-1, 2))

    def test_bind_and_trajectories(self):
        rig = Rig()
        sites = Landmarks(rig)
        self.assertEqual(len(set(sites.names)), MARKER_COUNT)
        bind = sites.forward(rig, np.zeros((1, len(rig.joints))), np.zeros((1, 3)))
        np.testing.assert_allclose(bind[0], sites.bind)
        for skill, name in enumerate(NAMES):
            with self.subTest(name=name):
                clip = animation(rig, sites, skill, LEVELS[-1])
                self.assertEqual(clip.shape[1:], (MARKER_COUNT, 3))
                self.assertTrue(np.isfinite(clip).all())
                if name == "stairs":
                    for foot in ("foot.L", "foot.R"):
                        i = sites.names.index(foot)
                        self.assertGreater(clip[-1, i, 2] - clip[0, i, 2], .14)
                if name == "crouch":
                    heights = clip[:, sites.names.index("pelvis"), 2]
                    self.assertGreater(heights[0] - heights.min(), .3)
                    self.assertAlmostEqual(heights[0], heights[-1], places=5)
                if name == "look":
                    self.assertGreater(np.ptp(clip[:, sites.names.index("nose"), 0]), .05)

    def test_upcoming_motion_uses_command_clip_and_clamps_each_lane(self):
        from types import SimpleNamespace
        from miranda_motor.marker_clips import LOOKAHEAD_TICKS
        from miranda_motor.marker_world import MarkerSimulator

        # Stand, walk, a walk two ticks from its deadline, and a completed walk.
        clip = torch.zeros(2, 20, 3, 3)
        rates = torch.diag(torch.tensor([.01, -.02, .03]))
        clip[1] = torch.arange(20.)[:, None, None] * rates
        age = torch.tensor([0, 0, 7, 10])
        env = SimpleNamespace(lookahead_clips=clip, lookahead_ticks=torch.tensor([1, *LOOKAHEAD_TICKS]),
                              clip_ids=torch.tensor([0, 1, 1, 1]),
                              task=SimpleNamespace(age=age, horizon=torch.tensor([19, 19, 10, 10])))
        motion = MarkerSimulator.upcoming_motion(env).reshape(4, 2, 3, 3)
        # The existing observation has the tick+1 target. Lookahead adds
        # travel from there to ticks +6 and +15 in the same site order.
        durations = torch.tensor([[0., 0.], [5., 14.], [2., 2.], [0., 0.]])
        torch.testing.assert_close(motion, durations[:, :, None, None] * rates)

    def test_sole_markers_and_grasp_aperture_follow_hinges(self):
        rig = Rig()
        sites = Landmarks(rig)
        root = np.zeros((1, 3))
        q = np.zeros((1, len(rig.joints)))
        for side in (".L", ".R"):
            for hinge in ("foot", "ankle_roll", "toe1-1", "finger1-1", "finger3-1"):
                with self.subTest(hinge=hinge + side):
                    bent = q.copy()
                    bent[:, rig.index(hinge + side)] = .1
                    delta = sites.forward(rig, bent, root) - sites.forward(rig, q, root)
                    self.assertGreater(abs(delta[:, 12:]).max(), .001)
        grasp = torch.from_numpy(animation(rig, sites, NAMES.index("grasp"), 0.))
        gaps = grip_apertures(grasp)
        self.assertGreater(float(gaps[0, 0] - gaps[:, 0].min()), .005)
        torch.testing.assert_close(gaps[:, 1], gaps[:1, 1].expand_as(gaps[:, 1]))

    def test_legacy_checkpoints_keep_predictions_and_adam_history(self):
        from miranda_motor.marker_policy import LEGACY_MARKER_WIDTHS
        for schema, old_dim in LEGACY_MARKER_WIDTHS.items():
            with self.subTest(schema=schema):
                self.check_migration(schema, old_dim)

    def check_migration(self, schema, old_dim):
        from miranda_motor.marker_policy import SCHEMA
        from miranda_motor.runner import restore_actor

        agent = MarkerAgent()
        actor = agent.actor.state_dict()
        critic = agent.critic.state_dict()
        actor["feedback.0.weight"] = actor["feedback.0.weight"][:, :old_dim].clone()
        critic["0.weight"] = critic["0.weight"][:, :old_dim].clone()
        with torch.no_grad():
            obs = torch.randn(2, N_OBS)
            feature = torch.nn.functional.linear(obs[:, :old_dim], actor["feedback.0.weight"], actor["feedback.0.bias"])
            reference = agent.actor.feedback[1:](feature)
        for supervised in (False, True):
            with self.subTest(supervised=supervised):
                modules = [agent.actor.feedback] if supervised else [agent.actor, agent.critic]
                groups, moments = [], {}
                for k, module in enumerate(modules):
                    ids = []
                    for i, (name, parameter) in enumerate(module.named_parameters()):
                        ident = 50*k + i
                        ids.append(ident)
                        if name in ("feedback.0.weight", "0.weight"):
                            moments[ident] = {"exp_avg": parameter.new_ones(parameter.shape[0], old_dim)}
                    groups.append(dict(params=ids))
                data = dict(schema=schema, actor=actor.copy(), critic=critic.copy(),
                            phase="marker_pretrain" if supervised else "ppo",
                            optimizer=dict(param_groups=groups, state=moments))
                restore_actor(data, agent)
                self.assertEqual(data["schema"], SCHEMA)
                with torch.no_grad():
                    torch.testing.assert_close(agent.actor(obs), reference)
                for val in moments.values():
                    self.assertTrue((val["exp_avg"][:, :old_dim] == 1).all())
                    self.assertEqual(val["exp_avg"].shape[-1], N_OBS)
                    self.assertEqual(torch.count_nonzero(val["exp_avg"][:, old_dim:]).item(), 0)

    def test_mixed_course_and_action_shape(self):
        rng = np.random.default_rng(21)
        course = MarkerCourse()
        skills, levels = course.sample(64, rng)
        np.testing.assert_array_equal(np.bincount(skills), np.full(8, 8))
        self.assertTrue(np.all(levels == 0))
        with torch.no_grad():
            self.assertEqual(MarkerMotor()(torch.zeros(2, N_OBS)).shape, (2, 93))
