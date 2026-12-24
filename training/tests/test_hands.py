"""Physical isolation test for the opposed digit pair.

The reference moves a kinematic forearm. A dynamic wrist and two independent
digits use the same contractile pairs as training. The block is always a free
rigid body. Run as a module for the live test. Unit discovery checks contacts
and the reference trajectory without a GPU.
"""

import unittest

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from miranda_motor import hands
from miranda_motor.reach import grasp_targets
from miranda_motor.rig import Rig, settings


class ContactTests(unittest.TestCase):
    def setUp(self):
        self.rig = Rig()
        self.p = torch.zeros(5, len(self.rig.names), 7)
        self.p[:, :, 6] = 1.0
        self.p[:, :, :3] = torch.tensor(np.array(self.rig.centers), dtype=torch.float32)
        self.f = torch.zeros_like(self.p[:, :, :3])
        self.x0 = self.p[:, self.rig.object_id, :3].clone()

    def test_antipodal_and_clearance(self):
        t, i = self.rig.grasp_pads
        self.p[:, t, 0] += 0.009
        self.p[:, i, 0] -= 0.009
        self.f[:, t, 0] = -3.0
        self.f[:, i, 0] = 3.0
        self.f[1, i, 0] = 0.0  # one pad only
        self.f[2, i, 0] = -3.0  # equal-direction loads
        self.p[3, self.rig.object_id, 1] += 0.08  # displaced object
        self.p[4, :, 2] += 0.08
        m = hands.sense(self.rig, self.p, self.f, self.x0)
        self.assertEqual(m["pinch"].tolist(), [True, False, False, False, True])
        self.assertEqual(tuple(m["features"].shape), (5, hands.FEATURES))
        self.assertAlmostEqual(float(m["object_clearance"][4]), 0.08, places=5)
        self.assertFalse(m["dropped"].any())

    def test_tilted_block_clearance(self):
        # Rotate 45 degrees about X. A centre-height test would report lift
        # even when a tilted block still has one edge touching the support.
        ext = (hands.BLOCK[1] + hands.BLOCK[2]) / np.sqrt(8)
        i = self.rig.object_id
        self.p[:, i, 3:] = torch.tensor(Rotation.from_euler("x", 45, degrees=True).as_quat())
        self.p[:, i, 2] += ext - hands.BLOCK[2] / 2
        m = hands.sense(self.rig, self.p, self.f, self.x0)
        self.assertTrue((m["lift"] > 0.005).all())
        self.assertTrue((m["object_clearance"].abs() < 1e-6).all())

    def test_reach_kinematics(self):
        r = self.rig
        phase = np.linspace(0.0, 1.0, 101)
        arm = [r.index(n + ".L") for n in ("shoulder01", "upperarm01", "lowerarm01", "wrist")]
        digits = [r.index(n + ".L") for n in ("finger1-1", "finger3-1")]
        other = sorted(set(range(len(r.joints))) - set(arm + digits))
        lo, hi = np.asarray(r.limits).T
        for level, dy in [(0, 0.003), (0.5, -0.035), (1, -0.070)]:
            t = phase * (3 + 3 * level)
            q, drive = grasp_targets(r, t, level, dy)
            np.testing.assert_allclose(q[0], 0, atol=1e-8)
            self.assertTrue(np.all((lo <= q) & (q <= hi)))
            self.assertTrue(np.all(np.abs(np.diff(q, axis=0)) < 2 * t[1]))
            np.testing.assert_allclose(q[:, other], 0)
            np.testing.assert_allclose(drive[:, other], 0)
            np.testing.assert_allclose(q[:, arm].sum(1), 0, atol=1e-8)
            self.assertTrue((drive[34:, digits] > 0).all())
            for j, sign in zip(digits, (-1.0, 1.0), strict=True):
                corner = r.anchors[j] + [-sign * hands.PAD[0] / 2, 0, -hands.PAD[2]]
                # Forward kinematics of each distal inside edge, independent
                # of the inverse solver, before and after the lift.
                for k in [j, *reversed(arm)]:
                    rot = Rotation.from_rotvec(q[:, k, None] * r.axes[k])
                    corner = r.anchors[k] + rot.apply(corner - r.anchors[k])
                block = r.centers[r.object_id] + [0, dy, 0]
                delta = corner[34] - block
                self.assertAlmostEqual(delta[0], sign * hands.BLOCK[0] / 2)
                self.assertLess(abs(delta[1]), 0.016)
                self.assertGreater(hands.BLOCK[2] / 2 - delta[2], 0.024)
                lift = 0.06 + 0.08 * level + 0.024 if level else 0.0
                np.testing.assert_allclose(corner[-1] - corner[34], [0, 0, lift], atol=1e-8)

    def test_rest_and_spawn(self):
        x = hands.spawn(self.rig, np.array([0.0, 1.0]), np.random.default_rng(8992))
        self.assertGreater(x[0, 1] - x[1, 1], 0.033)
        table, dims = self.rig.support
        np.testing.assert_allclose(x[:, 2] - hands.BLOCK[2] / 2, table[2] + dims[2] / 2)
        self.assertTrue(
            (np.abs(x[:, :2] - table[:2]) + hands.BLOCK[:2] * 0.5 <= dims[:2] * 0.5).all()
        )
        m = hands.sense(self.rig, self.p, self.f, self.x0)
        self.assertFalse(m["pinch"].any())
        self.assertTrue(torch.isfinite(m["features"]).all())


def isolate():
    from hotfish import direct, physics, tensor

    from miranda_motor.muscle import DT, INNER, SUBSTEPS, Pairs

    r = Rig()
    dy = -0.070
    palm = r.names.index("wrist.L")
    arm = r.names.index("lowerarm01.L")
    ids = [arm, palm, *r.grasp_pads, r.object_id]
    model = physics.Model()
    handles = {}
    for i in ids:
        collider = physics.Box(r.sizes[i])
        contact = physics.ContactMaterial(friction=r.friction[i])
        if i == arm:
            handles[i] = model.add_kinematic(
                collider, pose=physics.Pose(r.centers[i], r.quats[i]), contact=contact
            )
        else:
            handles[i] = model.add_rigid(
                collider,
                position=r.centers[i] + [0, dy if i == r.object_id else 0, 0],
                mass=r.masses[i],
                contact=contact,
            )
    table, dims = r.support
    model.add_kinematic(
        physics.Box(dims), position=table, contact=physics.ContactMaterial(friction=0.9)
    )
    for j, (name, parent, child) in enumerate(r.joints):
        if parent in (arm, palm):
            joint = model.add_joint(
                physics.JointType.HINGE,
                handles[parent],
                handles[child],
                r.anchors[j],
                r.axes[j],
                r.limits[j],
                settings(name),
            )
            model.add_motor(joint, r.caps[j])
    device = direct.Device()
    world = model.compile(device, batch_size=1)
    world.reset()
    cmd = tensor.Tensor(device, (1, 3), host_visible=True)

    def read(t):
        v = t.view
        return torch.frombuffer(
            bytearray(v.buffer.get_data(v.offset, v.byte_size)), dtype=torch.float32
        ).reshape(tuple(v.shape))

    p = torch.zeros(1, len(r.names), 7)
    f = torch.zeros(1, len(r.names), 3)
    start = torch.tensor(r.centers[r.object_id][None], dtype=torch.float32)
    start[:, 1] += dy
    duration = 0
    peak = 0
    max_height = 0.0
    max_clearance = 0.0

    dt = DT / INNER
    times = np.arange(0, 6 + 1 / 3, dt)
    angles, drive = grasp_targets(r, times, 1, dy)
    shoulder, elbow, wrist, thumb, fingers = [
        r.index(name + ".L")
        for name in ("upperarm01", "lowerarm01", "wrist", "finger1-1", "finger3-1")
    ]

    # Constrain only the forearm to the reference, using forward kinematics.
    a, b = r.anchors[shoulder], r.anchors[elbow]
    tilt = angles[:, shoulder] + angles[:, elbow]
    rot = Rotation.from_euler("x", tilt[:, None])
    elbow_xyz = a + Rotation.from_euler("x", angles[:, shoulder, None]).apply(b - a)
    arm_xyz = elbow_xyz + rot.apply(r.centers[arm] - b)
    arm_rot = (rot * Rotation.from_quat(r.quats[arm])).as_quat()
    velocity = np.gradient(arm_xyz, dt, axis=0)
    rate = np.gradient(tilt, dt)

    # Track through the finite-rate muscle model. Account for the wrist load
    # at level orientation. After the six-second clip, command a release.
    pairs = Pairs(r, 1, "cpu")
    joints = torch.zeros(1, len(r.joints), 2)
    controlled = [wrist, thumb, fingers]
    angles[times >= 6.0, thumb : fingers + 1] = -0.12
    drive[times >= 6.0, thumb : fingers + 1] = 0.0
    gravity = (
        sum(r.masses[i] * (r.centers[i][1] - r.anchors[wrist][1]) for i in (palm, *r.grasp_pads))
        * 9.81
    )
    drive[:, wrist] += gravity / r.caps[wrist]
    differential = torch.from_numpy(drive).float().atanh()
    raw = torch.cat(
        (
            torch.from_numpy(angles).float() / pairs.span,
            differential,
            torch.zeros_like(differential),
        ),
        1,
    )
    lead = round(0.039 / dt)  # Match the reference filter lag.
    for k in range(len(times)):
        world.set_kinematic_pose(
            handles[arm],
            physics.Pose(arm_xyz[k], arm_rot[k]),
            velocity[k],
            [rate[k], 0.0, 0.0],
        )
        if k % INNER == 0:
            pairs.set_target(raw[min(k + lead, len(times) - 1)][None], 0.0)
        out, _ = pairs.forces(joints)
        cmd.view.buffer.set_data(0, out[:, controlled].numpy())
        world.step(dt, substeps=SUBSTEPS, commands=cmd.view)
        joints[:, controlled] = read(world.joint_tensor)
        p[:, ids] = read(world.pose_tensor)[:, : len(ids)]
        f[:, ids] = read(world.contact_force_tensor)[:, : len(ids), :3]
        m = hands.sense(r, p, f, start)
        if m["pinch"]:
            max_height = max(max_height, float(m["lift"]))
            max_clearance = max(max_clearance, float(m["object_clearance"]))
        duration = (
            duration + 1 if m["pinch"] and m["lift"] > 0.14 and m["object_clearance"] > 0.015 else 0
        )
        peak = max(peak, duration)
    device.wait_idle()
    print(
        f"Peak lift {max_height:.3f} m, peak clearance {max_clearance:.3f} m, "
        f"continuous pinch with lift >0.14 m for {peak * dt:.3f} s, "
        f"post-release height {float(m['lift']):.3f} m"
    )
    if peak * dt < 0.8:
        raise AssertionError("No verified hold for at least 0.8 seconds")
    if m["pinch"] or float(m["lift"]) > 0.04:
        raise AssertionError("Object did not fall freely on release")


if __name__ == "__main__":
    isolate()
