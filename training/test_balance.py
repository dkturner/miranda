"""Stage 2 geometry, proprioception and physically loaded balance regressions."""
import unittest
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from hotfish import direct, pyscene, tensor
from scipy.spatial.transform import Rotation

from . import balance
from .body import Body, Crouching, Standing
from .ppo import Policy
from .probe_balance import contact_trials, placement
from .rig import ASSET, Skeleton, load_landmarks


class BalanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.device = direct.Device(graphics=True)
        cls.bind = load_landmarks(cls.device)

    def test_bind_mass_inertia_and_observation_order(self):
        old, new = Body(self.bind, spatial=False), Body(self.bind)
        self.assertEqual(len(new.skin_joints), len({j[0] for j in new.skin_joints}))
        self.assertEqual((len(new.hinges), new.actions), (23, 46))
        self.assertAlmostEqual(new.masses.sum(), 67.3)

        def aggregate(body, names):
            idx = [body.names.index(n) for n in names]
            rot = body.rest_rotation[idx]
            centers = body.centers[idx] + rot.apply(body.com_offsets[idx])
            m = body.masses[idx]
            com = np.average(centers, axis=0, weights=m)
            inertia = np.zeros((3, 3))
            for r, diag, dr, mass in zip(rot.as_matrix(), body.inertias[idx], centers-com, m):
                inertia += r @ np.diag(diag) @ r.T + mass*((dr@dr)*np.eye(3)-np.outer(dr,dr))
            return np.r_[m.sum(), com, inertia.flatten()]

        groups = {"torso": ["trunk_pitch_frame", "trunk_roll_frame"]}
        for side in ("L", "R"):
            groups["upperleg01."+side] = ["hip_abduction."+side, "hip_rotation."+side]
            groups["foot."+side] = ["ankle_frame."+side, "toe1-1."+side]
        for name, added in groups.items():
            np.testing.assert_allclose(aggregate(old, [name]), aggregate(new, [name, *added]), atol=1e-10)
        env = Standing(self.device, new, 1)
        policy = Policy(env)
        self.assertEqual(len(policy.layout["observations"]), env.observe().shape[-1])
        self.assertEqual(policy.layout["actions"], new.muscle_names)

    def test_front_knee_skin_retains_depth_in_deep_flexion(self):
        scene = pyscene.Scene()
        avatar = scene.load_blender(ASSET)
        render_pass = self.device.add_render_pass(self.device.allocate_image(8, 8))
        graph, _ = scene.create_drawables(self.device, [avatar], render_pass)
        rig = graph.rig(0, 0)  # Miranda's body mesh
        skin = Skeleton(rig)
        body = Body(skin.bind)

        def surface(pose):
            skin.drive(body, pose, [rig])
            frame = self.device.draw_context()
            rig.record(frame)
            buffer, offset, size = rig.deformed_vertices(frame, 0, "position")
            shape = (size // 12, 3)
            positions = tensor.input("positions", shape)
            readback = tensor.compile(self.device, [positions], [positions])
            output = tensor.Tensor(self.device, shape, host_visible=True)
            readback.record(frame, [tensor.TensorView(buffer, shape, offset=offset)], [output.view])
            frame.submit().wait()
            return np.frombuffer(output.view.buffer.get_data(), np.float32).reshape(shape).copy()

        pose = np.column_stack((body.centers, body.rest_rotation.as_quat()))
        rest = surface(pose)
        bend = Rotation.from_euler("x", 150, degrees=True)
        for side in ("L", "R"):
            shin = "lowerleg01." + side
            pivot = skin.bind[shin]
            moved = set()
            for joint, parent, child in body.joints:
                if joint == shin or parent in moved:
                    moved.add(child)
                    pose[child, :3] = pivot + bend.apply(body.centers[child] - pivot)
                    pose[child, 3:] = (bend * body.rest_rotation[child]).as_quat()
        bent = surface(pose)
        for side in ("L", "R"):
            pivot = skin.bind["lowerleg01." + side]
            x, y, z = (rest - pivot).T
            front = (abs(x) < .029) & (abs(z) < .028) & (y < -.032)
            self.assertGreaterEqual(front.sum(), 3)
            outward = (bend ** .5).apply((0, -1, 0))
            depth = np.median((bent[front] - pivot) @ outward)
            self.assertGreater(depth, .75 * np.median(-y[front]))

    def test_spine_limits_under_combined_actuation_and_landing(self):
        body = Body(self.bind)
        env = Crouching(self.device, body, 8)
        env.reset([(.018, -.012)] * env.batch)
        excitation = torch.zeros_like(env.activation)
        for lane in range(6):
            excitation[lane, lane] = 1.
        excitation[6, :6:2] = 1.
        excitation[7, 1:6:2] = 1.
        pivot = self.bind["spine05"]
        samples = []
        for _ in range(120):
            env.step(excitation)
            self.assertTrue(env.valid.all())
            p = env.poses.numpy()
            pelvis = Rotation.from_quat(p[:, 0, 3:]) * body.rest_rotation[0].inv()
            chest = Rotation.from_quat(p[:, body.torso, 3:]) * body.rest_rotation[body.torso].inv()
            # Measure the torso endpoints, including off-axis drift in the serial hinges.
            angles = (pelvis.inv()*chest).as_euler("XYZ", degrees=True)
            waist = p[:, 0, :3] + pelvis.apply(pivot-body.centers[0])
            base = p[:, body.torso, :3] + chest.apply(pivot-body.centers[body.torso])
            samples.append(np.column_stack((angles, np.linalg.norm(base-waist, axis=1))))
        readings = np.concatenate(samples)
        self.assertTrue((readings.min(0)[:3] > [-32., -25., -30.]).all(), readings.min(0))
        self.assertTrue((readings.max(0) < [40., 25., 30., .015]).all(), readings.max(0))
        self.assertTrue((readings.max(0)[:3] > [25., 12., 17.]).all(), readings.max(0))

    def test_spine_skin_distributes_bend_and_keeps_head_on_torso(self):
        scene = pyscene.Scene()
        avatar = scene.load_blender(ASSET)
        graph, _ = scene.create_drawables(self.device, [avatar], self.device.add_render_pass(self.device.allocate_image(8, 8)))
        rig = graph.rig(0, 0)
        skin = Skeleton(rig)
        body = Body(skin.bind)
        pose = np.column_stack((body.centers, body.rest_rotation.as_quat()))
        bend = Rotation.from_euler("XYZ", (24., -15., 18.), degrees=True)
        pivot = skin.bind["spine05"]
        shift = np.array([.002, -.003, .001])
        torso = body.torso
        pose[torso, :3] = pivot + shift + bend.apply(body.centers[torso]-pivot)
        pose[torso, 3:] = (bend * body.rest_rotation[torso]).as_quat()
        skin.drive(body, pose, [rig])
        posed = Skeleton(rig)
        for name, fraction in (("spine05", .4), ("spine04", .75), ("spine03", 1.), ("head", 1.)):
            delta = posed.basis[name] * skin.basis[name].inv()
            np.testing.assert_allclose(delta.as_rotvec(), fraction*bend.as_rotvec(), atol=1e-5)
        np.testing.assert_allclose(posed.bind["head"], pivot+shift+bend.apply(skin.bind["head"]-pivot), atol=1e-5)

    def test_waist_reward_depends_on_relative_bend_for_both_actions(self):
        body = Body(self.bind)
        # Lanes include rigid whole-body lean, forward/side bend and pure axial twist.
        lean = Rotation.from_euler("xy", (18., -10.), degrees=True)
        bends = Rotation.from_euler("xyz", [(0, 0, 0), (6, 0, 0), (0, 18, 0),
                                             (30, 0, 0), (0, 0, 28)], degrees=True)
        for task in (Standing, Crouching):
            env = task(self.device, body, len(bends))
            env.reset((0., 0.))
            env.poses[:, 0, 3:] = env.constant((lean * body.rest_rotation[0]).as_quat())
            env.poses[:, body.torso, 3:] = env.constant((lean * body.rest_rotation[body.torso] * bends).as_quat())
            root = env.poses[:, 0, :3]
            env.reward_version = 1
            original, fell = env.task_reward(root)
            self.assertFalse(fell.any())
            env.reward_version = 2
            shaped, fell = env.task_reward(root)
            self.assertFalse(fell.any())
            fraction = shaped / original
            torch.testing.assert_close(fraction[[0, 1, 4]], torch.ones(3))
            self.assertTrue(.8 < fraction[3] < fraction[2] < 1.)
            env.valid[2] = False
            reward, fell = env.task_reward(root)
            self.assertTrue(fell[2])
            self.assertEqual(reward[2], 0.)

    def test_existing_ppo_cohort_is_rescored_only_for_known_spine_revision(self):
        from .learn import validate_cohort
        from .settings import PPOSettings

        path = Path(__file__).parent / "benchmarks/ppo-v3/champion-cohort.pt"
        old = torch.load(path, map_location="cpu", weights_only=True)
        config = PPOSettings(**old["ppo_settings"])
        net = Policy(Standing(self.device, Body(self.bind), 1), config)
        incompatible = deepcopy(old)
        incompatible["layout"]["tick_seconds"] *= 2
        with self.assertRaises(ValueError):
            validate_cohort(incompatible, net, path)
        members = old["members"]
        restored = validate_cohort(old, net, path)
        self.assertIs(restored["members"], members)
        self.assertEqual(restored["layout"], net.layout)
        self.assertEqual(restored["evaluations"], [None]*len(members))
        self.assertIsNone(restored["champion_eval"])

    def test_reward_only_upgrade_invalidates_cached_champion_scores(self):
        from .learn import validate_cohort
        from .settings import PPOSettings

        env = Standing(self.device, Body(self.bind), 1)
        net = Policy(env, PPOSettings())
        old = dict(format="cohort-muscles-v1", layout=dict(net.layout, rewards={"standing": 1, "crouch": 1}),
                   evaluations=[{"score": 2.}], champion_eval={"score": 2.}, members=[{"id": 7}],
                   generation=851, loss_history=[.5])
        unknown = deepcopy(old)
        unknown["layout"]["rewards"]["standing"] = 3
        with self.assertRaises(ValueError):
            validate_cohort(unknown, net, "cohort.pt")
        restored = validate_cohort(old, net, "cohort.pt")
        self.assertEqual(restored["generation"], 851)
        self.assertEqual(restored["members"], [{"id": 7}])
        self.assertEqual(restored["evaluations"], [None])
        self.assertIsNone(restored["champion_eval"])
        self.assertEqual(restored["loss_history"], [])

    def test_compound_hip_drives_one_mesh_rotation(self):
        scene = pyscene.Scene()
        avatar = scene.load_blender(ASSET)
        render_pass = self.device.add_render_pass(self.device.allocate_image(8, 8))
        graph, _ = scene.create_drawables(self.device, [avatar], render_pass)
        rig = graph.rig(0, 0)
        skin = Skeleton(rig)
        body = Body(skin.bind)
        pose = np.column_stack((body.centers, body.rest_rotation.as_quat()))
        root = Rotation.from_euler("z", 35, degrees=True)
        pose[0, 3:] = root.as_quat()
        for side, sign in (("L", 1), ("R", -1)):
            chain = (("hip_abduction."+side, "y", -sign*15),
                     ("hip_rotation."+side, "z", sign*10), ("upperleg01."+side, "x", -25))
            orientation = root
            for name, axis, angle in chain:
                orientation = orientation * Rotation.from_euler(axis, angle, degrees=True)
                idx = body.names.index(name)
                pose[idx, 3:] = (orientation * body.rest_rotation[idx]).as_quat()
        skin.drive(body, pose, [rig])
        for side in ("L", "R"):
            bone = "upperleg01."+side
            idx = body.names.index(bone)
            expected = root.inv() * Rotation.from_quat(pose[idx, 3:]) * body.rest_rotation[idx].inv()
            local = Rotation.from_quat(rig.joint_pose(bone).rotation)
            actual = skin.basis[bone] * skin.local[bone].inv() * local * skin.basis[bone].inv()
            self.assertLess((actual.inv()*expected).magnitude(), 1e-5)

    def test_heading_equivariance_and_command_tracking(self):
        # Rotate a tilted pelvis, COM, all contact patches and a world velocity command.
        env = Standing(self.device, Body(self.bind), 2)
        rot = Rotation.from_euler("xyz", [12, -9, 22], degrees=True)
        yaw = Rotation.from_euler("z", 90, degrees=True)
        orientations = env.constant(np.stack((rot.as_quat(), (yaw*rot).as_quat())))
        frame = balance.heading_frame(orientations)
        def pair(vector):
            return env.constant(np.stack((vector, yaw.apply(vector))))[..., :2]
        com = pair([.1, .2, 1.])
        velocity = pair([.32, -.12, .1])
        goal = pair([.11, .24, 0.])
        patches = pair(np.array([[.12, -.1, 0.], [.12, .1, 0.], [.12, -.2, 0.],
                                 [-.12, -.1, 0.], [-.12, .1, 0.], [-.12, -.2, 0.]])).reshape(2,2,3,2)
        load = env.constant([[[180, 40, 60], [0, 0, 0]]]).expand(2,-1,-1)
        local_velocity = (velocity[:, None] @ frame).squeeze(1)
        local_goal = (goal[:, None] @ frame).squeeze(1)
        response = balance.ankle_response(frame, com, local_velocity, patches, load, local_goal)
        torch.testing.assert_close(response[0], response[1], atol=1e-6, rtol=0)
        self.assertGreater(response[0,0].abs().sum().item(), .01)
        self.assertEqual(response[:,1].abs().max().item(), 0.)
        patches[:,1] += 123  # Moving the airborne foot cannot change stance.
        torch.testing.assert_close(balance.ankle_response(frame, com, local_velocity, patches, load, local_goal), response)
        centre = (patches * load[...,None]).sum((1,2))/load.sum((1,2))[:,None]
        commands = env.goal.expand(2,-1).clone()
        commands[:,4:6] = local_velocity
        env.set_goal(commands)
        env.stance_inputs = frame, centre, local_velocity, patches, load
        u = torch.full_like(env.activation, .25)
        corrected = env.feedback_excitation(u)
        for sign in (0, 1):
            torch.testing.assert_close(corrected[:, 2*env.ankle_joints+sign],
                                       u[:, 2*env.ankle_joints+sign], atol=1e-6, rtol=0)

    def test_contacts_flight_and_duration(self):
        result = contact_trials(self.device, self.bind, "cpu")
        self.assertEqual(result["contact_tensor_shape"], [4,25,3])
        patches = np.array(result["peak_patch_loads_N"])
        reflex = np.array(result["peak_ankle_feedback"])
        expected = np.array([[1,0], [0,1], [0,0], [1,1]], dtype=bool)
        np.testing.assert_array_equal(patches.sum(-1)>0, expected)
        np.testing.assert_array_equal(reflex>0, expected)
        self.assertTrue((patches[3] > 0).all())
        np.testing.assert_allclose(result["contact_seconds"], expected*.1, atol=.006)
        # Residual filtered load must drop on the first airborne feedback sample.
        raw = torch.tensor([[[0., 60., 0.]]])
        filtered, age = balance.update_loads(raw, torch.ones_like(raw), torch.ones_like(raw)*50,
                                             torch.ones(1,1), 1/180)
        self.assertEqual(filtered.sum().item() + age.sum().item(), 0.)

    def test_supported_independent_mirrored_placement(self):
        result = placement(self.device, self.bind, "cpu")
        self.assertLess(result["pelvis_travel_m"], .02)
        self.assertEqual(result["maximum_foot_load_N"], 0.)
        left, right = (np.array(result["foot_x_change_m"]["hip_abduction."+side]) for side in ("L", "R"))
        self.assertGreater(left[0], .08)
        self.assertLess(right[1], -.08)
        self.assertLess(max(abs(left[1]), abs(right[0])), .015)
        self.assertLess(abs(left[0]+right[1]), .025)
        self.assertTrue(all(delta > .04 for delta in result["motion_rad"].values()))


if __name__ == "__main__":
    unittest.main()
