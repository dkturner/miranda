"""Free-standing Hotfish humanoid with paired flexor/extensor actuators."""
import numpy as np
import torch
from hotfish import physics, tensor
from scipy.spatial.transform import Rotation

DT = 1 / 60
DEFAULT_DURATION_SECONDS = 30
MIN_DURATION_SECONDS = 1
MAX_DURATION_SECONDS = 120
# Goal inputs use the pelvis frame, metres, m/s and radians/s. Both targets use the same selector and feedback layout.
GOAL_FIELDS = ("stand", "walk", "sit", "grasp", "velocity_x", "velocity_y", "turn_rate",
               "seat_x", "seat_y", "seat_z", "left_target_x", "left_target_y", "left_target_z",
               "right_target_x", "right_target_y", "right_target_z", "left_grip", "right_grip")
STAND = np.zeros(len(GOAL_FIELDS), dtype=np.float32)
STAND[0] = 1
# Lowest skinned vertex of Miranda's ballet flats, in the Blender rig's bind frame (metres).
SOLE_Z = -.008931


class Body:
    def __init__(self, bind):
        self.model = physics.Model()
        self.names = []
        self.handles = []
        self.centers = []
        self.half_sizes = []
        rotations, efforts, masses = [], [], []
        self.ankles = []
        self.strain_per_rad = []
        self.stiffness, self.damping = [], []
        self.joints = []
        self.anchors = []
        self.axes = []
        self.neutral = []
        self.drive = []
        contact = physics.ContactMaterial(friction=.9)
        settings = physics.JointSettings(stiffness=180000, damping=260, angular_stiffness=2400,
                                         angular_damping=14)

        def box(name, center, size, mass, rotation=None):
            rotation = Rotation.identity() if rotation is None else rotation
            handle = self.model.add_rigid(physics.Box(size), mass=mass,
                                          pose=physics.Pose(center, rotation.as_quat()), contact=contact)
            self.names.append(name)
            self.handles.append(handle)
            self.centers.append(np.asarray(center))
            self.half_sizes.append(np.asarray(size) / 2)
            rotations.append(rotation.as_quat())
            masses.append(mass)
            return len(self.handles)-1

        def segment(name, start, end, width, depth, mass):
            delta = end-start
            axis = delta/np.linalg.norm(delta)
            # Rotate local Z to the long axis, retaining the box's approximate frontal width.
            x = np.array([1., 0., 0.]) - axis * axis[0]
            x /= np.linalg.norm(x)
            orient = Rotation.from_matrix(np.column_stack((x, np.cross(axis, x), axis)))
            return box(name, (start+end)/2, (width, depth, np.linalg.norm(delta)*.92), mass, orient)

        def motor(bone, parent, child, limits, effort, stiffness=2., damping=.018, strain_per_rad=.20,
                  axis=(1., 0., 0.), neutral=0., drive=.2):
            hinge = self.model.add_joint(physics.JointType.HINGE, self.handles[parent], self.handles[child],
                                         bind[bone], axis, limits, settings)
            self.model.add_motor(hinge, effort)
            efforts.append(effort)
            # Constant moment arm / resting muscle length. Positive rotation shortens the flexor.
            self.strain_per_rad.append(strain_per_rad)
            self.stiffness.append(stiffness)
            self.damping.append(damping)
            self.joints.append((bone, parent, child))
            self.anchors.append(bind[bone])
            self.axes.append(axis)
            self.neutral.append(neutral)
            self.drive.append(drive)

        hip = (bind["upperleg01.L"]+bind["upperleg01.R"])/2
        pelvis = box("pelvis", hip+[0, 0, .025], (.31, .20, .16), 10)
        spine = bind["spine05"]
        torso = segment("torso", spine, bind["head"]+[0, 0, .15], .28, .17, 23.)
        motor("spine05", pelvis, torso, (-.55, .65), 140)
        self.feet, self.hands, wrists = [], [], []
        self.ankle_pivot = (bind["foot.L"] + bind["foot.R"]) / 2
        for side in ("L", "R"):
            thigh, shin, ankle, toe, arm, elbow, wrist, finger = [
                f"{n}.{side}" for n in ("upperleg01","lowerleg01","foot","toe1-1",
                                        "upperarm01","lowerarm01","wrist","finger3-1")]
            upper = segment(thigh, bind[thigh], bind[shin], .13, .14, 7.5)
            lower = segment(shin, bind[shin], bind[ankle], .095, .10, 3.6)
            foot_center = (bind[toe]+bind[ankle])/2 + [0, .025, 0]
            foot = box(ankle, foot_center, (.105, .26, 2*(foot_center[2]-SOLE_Z)), 1.35)
            self.feet.append(foot)
            motor(thigh, pelvis, upper, (-1.8, .8), 155)
            motor(shin, upper, lower, (-.12, 2.5), 140)
            self.ankles.append(len(self.joints))
            motor(ankle, lower, foot, (-.65, .65), 105, .6, .003, strain_per_rad=.30)
            shoulder = f"shoulder01.{side}"
            # Represent the shoulder girdle, including scapular mass and inertia.
            girdle = box(shoulder, (bind[shoulder]+bind[arm])/2, (.15, .14, .16), 1.)
            humerus = segment(arm, bind[arm], bind[elbow], .085, .085, 2.1)
            forearm = segment(elbow, bind[elbow], bind[finger], .065, .065, 1.6)
            self.hands.append(forearm)
            wrists.append(bind[wrist])
            outward = np.sign(bind[arm][0])
            hang = np.arctan2(outward*(bind[elbow][0]-bind[arm][0]), bind[arm][2]-bind[elbow][2])
            motor(shoulder, torso, girdle, (-1.3, hang+.15), 30, .18, .008,
                  axis=(0., outward, 0.), neutral=hang, drive=.8)
            motor(arm, girdle, humerus, (-1.9, 1.2), 36, .7, .012)
            motor(elbow, humerus, forearm, (-2., .15), 22, .7, .012)
        self.model.add_static(physics.Plane(), contact=contact)
        self.max_torque_nm = np.asarray(efforts)
        self.centers = np.array(self.centers)
        self.rest_rotation = Rotation.from_quat(rotations)
        self.head_offset = self.rest_rotation[torso].inv().apply(bind["head"]-self.centers[torso])
        self.rest_head_z = bind["head"][2]-SOLE_Z
        self.wrist_offsets = self.rest_rotation[self.hands].inv().apply(wrists-self.centers[self.hands])
        self.masses = np.array(masses)
        self.mass_fractions = self.masses / self.masses.sum()
        self.count = len(self.handles)
        self.actions = 2 * len(self.joints)


def perturb_excitation(excitation, noise_percent, generator, *, paired=False, groups=1):
    """Add independent muscle noise before activation dynamics, in percent of full excitation."""
    if noise_percent == 0:
        return excitation
    # Evaluation runs the incumbent and challenger on identical disturbances.
    groups = 2 if paired else groups
    shape = (excitation.shape[0] // groups, excitation.shape[1])
    noise = torch.randn(shape, dtype=excitation.dtype, device=excitation.device, generator=generator)
    if groups > 1:
        noise = noise.repeat(groups, 1)
    return (excitation + noise * (noise_percent / 100)).clamp(0, 1)


def joint_work_joules(torque_nm, angle_before, angle_after):
    displacement = (angle_after - angle_before + torch.pi) % (2*torch.pi) - torch.pi
    return (torque_nm * displacement).abs().sum(dim=1)


def rotate(q, v, *, inverse=False):
    xyz = -q[..., :3] if inverse else q[..., :3]
    xyz, v = torch.broadcast_tensors(xyz, v)
    cross = 2 * torch.linalg.cross(xyz, v)
    return v + q[..., 3:] * cross + torch.linalg.cross(xyz, cross)


def angular_velocity(before, after):
    # Axis-angle of inverse(before) * after, using the shortest quaternion arc.
    a, b = before[:, :3], after[:, :3]
    xyz = before[:, 3:] * b - after[:, 3:] * a - torch.linalg.cross(a, b)
    w = (before * after).sum(1, keepdim=True)
    xyz = torch.where(w < 0, -xyz, xyz)
    norm = torch.linalg.vector_norm(xyz, dim=1, keepdim=True)
    return xyz * (2 * torch.atan2(norm, w.abs()) / norm.clamp_min(1e-9) / DT)


class HoldingCost:
    """Quasi-static muscle maintenance estimate for an unsupported standing body."""

    # Model coefficient in watts per N m of sustained equivalent muscle torque.
    WATTS_PER_NM = .4

    def __init__(self, body, device):
        def constant(values):
            return torch.as_tensor(values, dtype=torch.float32, device=device)

        indices = [i for i, (name, _, _) in enumerate(body.joints)
                   if name == "spine05" or name.startswith(("shoulder01.", "upperarm01."))]
        children = [body.joints[i][2] for i in indices]
        # Accumulate distal mass at each parent, from the hands back to the spine.
        subtree = np.diag(body.masses)
        for _, parent, child in reversed(body.joints):
            subtree[parent] += subtree[child]
        weights = subtree[children]
        self.subtree_mass = constant(weights.sum(1))
        self.mass_fraction = constant(weights / weights.sum(1, keepdims=True))
        rest = body.rest_rotation[children].inv()
        anchors = np.asarray(body.anchors)[indices] - body.centers[children]
        self.local_anchor = constant(rest.apply(anchors))
        parents = [body.joints[i][1] for i in indices]
        self.parents = torch.tensor(parents, device=device)
        self.local_axis = constant(body.rest_rotation[parents].inv().apply(np.asarray(body.axes)[indices]))
        self.single_axis_support = constant([body.joints[i][0] == "spine05" for i in indices])
        self.indices = torch.tensor(indices, device=device)
        self.children = torch.tensor(children, device=device)
        self.capacity = constant(body.max_torque_nm)

    def gravity_load(self, poses):
        joint = poses.index_select(1, self.children)
        anchor = joint[:, :, :3] + rotate(joint[:, :, 3:], self.local_anchor)
        lever = self.mass_fraction @ poses[:, :, :3] - anchor
        x, y, z = lever.unbind(-1)
        moment = torch.stack((-y, x, torch.zeros_like(z)), dim=-1) * (9.81*self.subtree_mass[:, None])
        axis = rotate(poses.index_select(1, self.parents)[:, :, 3:], self.local_axis)
        parallel = (moment*axis).sum(-1)
        transverse = torch.linalg.vector_norm(moment-parallel.unsqueeze(-1)*axis, dim=-1)
        # Each of the two shoulder hinges supports its own projected moment.
        # The single-axis spine additionally supports off-axis gravitational load.
        return parallel.abs(), transverse*self.single_axis_support

    def power(self, flex, extend, gravity_load):
        total_pull = ((flex + extend)*self.capacity).sum(1)
        net = ((flex - extend)*self.capacity).index_select(1, self.indices).abs()
        parallel, transverse = gravity_load
        # The hinge muscles already pay for their net torque. Add only the
        # missing support, including moments carried by the locked hinge axes.
        support = torch.hypot(torch.maximum(net, parallel), transverse)
        return self.WATTS_PER_NM * (total_pull + (support-net).sum(1))


class Standing:
    max_reward_per_second = 1.
    label = "Standing"
    goal_fields = (*GOAL_FIELDS, "crouch")
    goal_command = np.append(STAND, np.float32(0))

    def __init__(self, device, body, batch, place="cpu"):
        self.body, self.batch = body, batch
        self.place = torch.device(place)
        self.shared = self.place.type == "cuda"
        self.world = body.model.compile(device, batch_size=batch, cuda_shared=self.shared)
        self.commands = tensor.Tensor(device, (batch, len(body.joints)), host_visible=not self.shared,
                                      cuda_shared=self.shared)
        self.holding_cost = HoldingCost(body, self.place)
        self.max_torque = self.constant(body.max_torque_nm)
        self.strain_per_rad = self.constant(body.strain_per_rad)
        self.neutral = self.constant(body.neutral)
        self.drive = self.constant(body.drive)
        self.stiffness = self.constant(body.stiffness)
        self.damping = self.constant(body.damping)
        self.mass_fractions = self.constant(body.mass_fractions)
        self.ankles = torch.tensor(body.ankles, device=self.place)
        self.wrists = self.constant(body.wrist_offsets)
        self.end_indices = torch.tensor(body.feet + body.hands, device=self.place)
        self.goal = self.constant(self.goal_command)
        self.spine_axis = self.constant(body.axes[0])
        self.z_axis = self.constant([0, 0, 1])
        self.identity = self.constant([0, 0, 0, 1])
        self.reset()

    def constant(self, a):
        return torch.as_tensor(a, dtype=torch.float32, device=self.place)

    def snapshot(self, storage):
        if self.shared:
            stream = torch.cuda.current_stream(self.place)
            with storage.external_access(stream=stream.cuda_stream) as shared:
                return torch.from_dlpack(shared).clone()
        view = storage.view
        raw = bytearray(view.buffer.get_data(view.offset, view.byte_size))
        return torch.frombuffer(raw, dtype=torch.float32).reshape(tuple(view.shape))

    def reset(self, tilt=(0., 0.)):
        self.world.reset()
        tilts = np.broadcast_to(tilt, (self.batch, 2))
        origins, velocities, spins = [], [], []
        for instance, angles in enumerate(tilts):
            # Pitch about the ankles. A lateral push supplies the second balance
            # disturbance without rolling either sole off the floor at reset.
            rotation = Rotation.from_rotvec([angles[0], 0., 0.])
            pivot = self.body.ankle_pivot
            points = rotation.apply(self.body.centers-pivot) + pivot
            points[self.body.feet] = self.body.centers[self.body.feet]
            points[:, 2] -= SOLE_Z
            orientations = (rotation * self.body.rest_rotation).as_quat()
            orientations[self.body.feet] = self.body.rest_rotation[self.body.feet].as_quat()
            origins.append(points[0])
            omega = np.array([0., angles[1]*3., 0.])
            support = points[self.body.feet].mean(axis=0)
            velocities.append(np.cross(omega, points[0]-support))
            spins.append(rotation.inv().apply(omega))
            for i, (handle, xyz, quat) in enumerate(zip(self.body.handles, points, orientations)):
                angular = np.zeros(3) if i in self.body.feet else omega
                velocity = np.cross(angular, xyz-support)
                self.world.set_rigid_state(handle, physics.Pose(xyz, quat), velocity, angular, instance=instance)
        self.origin = self.constant(np.array(origins))
        self.prev_root = self.origin
        self.activation = torch.full((self.batch, self.body.actions), .25, device=self.place)
        self.velocity = self.constant(np.array(velocities))
        self.spin = self.constant(np.array(spins))
        self.work_j = torch.zeros(self.batch, device=self.place)
        self.hold_j = torch.zeros_like(self.work_j)
        self.ticks = 0
        self.read()
        self.previous_com, _ = self.support_state()
        self.com_speed = torch.zeros_like(self.previous_com)
        self.tension = self.drive.repeat_interleave(2)*self.activation

    def read(self, *, contacts=True):
        b = self.body
        poses = self.snapshot(self.world.pose_tensor).reshape(self.batch, -1, 7)[:, :b.count]
        joint = self.snapshot(self.world.joint_tensor).reshape(self.batch, -1, 2)
        if contacts:
            loads = self.snapshot(self.world.contact_force_tensor).reshape(self.batch, -1, 3)
            self.contacts = loads.index_select(1, self.end_indices[:2])[:, :, 2]
        norm = torch.linalg.vector_norm(poses[:, :, 3:], dim=2, keepdim=True)
        self.valid = (poses.isfinite().all(dim=(1, 2)) & (norm > .5).all(dim=(1, 2))
                      & joint.isfinite().all(dim=(1, 2)) & self.contacts.isfinite().all(1))
        self.poses = poses.nan_to_num()
        self.poses[:, :, 3:] = torch.where(self.valid[:, None, None], poses[:, :, 3:] / norm, self.identity)
        self.joint = joint.nan_to_num()
        self.contacts = self.contacts.nan_to_num()
        self.root = self.poses[:, 0, 3:]
        self.up = rotate(self.root, self.z_axis, inverse=True)
        self.torso_up = 1 - 2*self.poses[:, 1, 3:5].square().sum(1)

    def observe(self, goal=None):
        ends = self.poses.index_select(1, self.end_indices)
        relative = ends[:, :, :3] - self.poses[:, :1, :3]
        relative[:, 2:] += rotate(ends[:, 2:, 3:], self.wrists)
        local = rotate(self.root[:, None], relative, inverse=True)
        command = self.goal if goal is None else self.constant(goal)
        return torch.cat((self.up, rotate(self.root, self.velocity, inverse=True), self.spin*.2,
                          self.poses[:, 0, 2:3], self.torso_up[:, None], self.joint[:, :, 0],
                          self.joint[:, :, 1]*.1, (self.contacts/350).clamp(0, 2), local.flatten(1),
                          self.activation, command.expand(self.batch, -1),
                          self.muscle_strain(), self.tension), dim=1).clamp(-5, 5)

    def muscle_strain(self):
        length_change = (self.joint[:, :, 0] - self.neutral) * self.strain_per_rad
        return torch.stack((-length_change, length_change), dim=-1).flatten(1)

    def support_state(self):
        # Fore/aft coordinates of the mass centre and midpoint of the soles.
        centers = self.poses[:, :, :3]
        com = (centers * self.mass_fractions[None, :, None]).sum(1)
        feet = centers.index_select(1, self.end_indices[:2]).mean(1)
        return com[:, 1:2], feet[:, 1:2]

    def apply_torque(self, command, dt):
        if self.shared:
            stream = torch.cuda.current_stream(self.place)
            with self.commands.external_access(stream=stream.cuda_stream) as shared:
                torch.from_dlpack(shared).copy_(command)
        else:
            self.commands.view.buffer.set_data(0, command.contiguous().numpy())
        self.world.step(dt, substeps=4, commands=self.commands.view)

    def reflex_target(self, flex, extend):
        return self.neutral

    def step(self, excitation):
        self.activation = torch.lerp(self.activation, excitation, .24)
        flex, extend = self.activation[:, ::2], self.activation[:, 1::2]
        # Muscle co-contraction changes joint impedance around the bind posture.
        stiffness = self.stiffness * (.9 + .2*(flex+extend))
        reference = self.reflex_target(flex, extend)
        previous_rotation = self.root
        work = torch.zeros_like(self.work_j)
        hold = torch.zeros_like(work)
        gravity_load = self.holding_cost.gravity_load(self.poses)
        dt = DT / 3
        for substep in range(3):
            angle, rate = self.joint.unbind(-1)
            restoring = stiffness*(reference-angle) - self.damping*rate
            torso_up = rotate(self.poses[:, 1, 3:], self.z_axis)
            # Apply a bounded spinal muscle correction about the pelvis hinge.
            # A pelvis can stay balanced over the feet while the chest slumps.
            align = torch.linalg.cross(torso_up, self.z_axis.expand_as(torso_up))
            pitch_error = (align * rotate(self.root, self.spine_axis)).sum(1)
            restoring[:, 0] += (1.8 + .4*(flex[:, 0]+extend[:, 0]))*pitch_error
            com, feet = self.support_state()
            speed = (com - self.previous_com) / dt
            self.com_speed = torch.lerp(self.com_speed, speed, .18)
            self.previous_com = com
            # Stance reflex shifts pressure under the feet as the body starts to tip.
            restoring[:, self.ankles] -= 10. * (com - feet + .30*self.com_speed)
            # Each antagonist can pull, up to its isometric force capacity. The
            # difference of these measured tensions is exactly the applied torque
            # divided by the joint's maximum torque (constant moment arm).
            flex_tension = (self.drive*flex + restoring.clamp_min(0)).clamp_max(1)
            extend_tension = (self.drive*extend + (-restoring).clamp_min(0)).clamp_max(1)
            self.tension = torch.stack((flex_tension, extend_tension), dim=-1).flatten(1)
            command = flex_tension - extend_tension
            hold += dt*self.holding_cost.power(flex_tension, extend_tension, gravity_load)
            self.apply_torque(command, dt)
            self.read(contacts=substep == 2)
            work += joint_work_joules(command * self.max_torque, angle, self.joint[:, :, 0])
        self.work_j = work
        self.hold_j = hold
        self.spin = angular_velocity(previous_rotation, self.root)
        root = self.poses[:, 0, :3]
        self.velocity = (root-self.prev_root)/DT
        self.prev_root = root
        self.ticks += 1
        return self.task_reward(root)

    def task_reward(self, root):
        height = root[:, 2]/(self.body.centers[0, 2]-SOLE_Z)
        fall = ~self.valid | (height < .67) | (self.torso_up < .5) | (self.up[:, 2] < .45)
        distance = torch.linalg.vector_norm(root[:, :2]-self.origin[:, :2], dim=1)
        quality = (.38*self.torso_up.clamp(0, 1) + .24*torch.exp(-4*(height-1).abs()) +
                   .18*torch.exp(-3*distance) + .1*torch.exp(-(self.joint[:, :, 0]-self.neutral).square().mean(1)) +
                   .1*(1-self.activation.square().mean(1)))
        return torch.where(fall, 0., DT*(.5+.5*quality)), fall


class Crouching(Standing):
    max_reward_per_second = 2.5
    label = "Crouch"
    goal_command = np.array([0.] * len(GOAL_FIELDS) + [1.], dtype=np.float32)

    def __init__(self, device, body, batch, place="cpu"):
        super().__init__(device, body, batch, place)
        self.head_offset = self.constant(body.head_offset)
        self.box_extents = self.constant(np.array(body.half_sizes))
        self.nonfeet = torch.tensor([i for i in range(body.count) if i not in body.feet], device=self.place)
        # Antagonist recruitment shifts the leg stretch-reflex setpoint. Retain
        # stiffness around that angle so a bent knee can still support weight.
        excursions = {"upperleg01": 1.8, "lowerleg01": 2.5, "foot": .65}
        self.excursion = self.constant([excursions.get(name.split(".")[0], 0.)
                                        for name, _, _ in body.joints])

        # Seed a shallow squat so PPO explores depth from a load-bearing posture.
        bias = {"upperleg01": -.06, "lowerleg01": .055, "foot": -.08}
        delta = self.constant([bias.get(name.split(".")[0], 0.) for name, _, _ in body.joints])
        self.initial_excitation = .27 + torch.stack((delta.clamp_min(0), (-delta).clamp_min(0)), 1).flatten()

    def reflex_target(self, flex, extend):
        return self.neutral + self.excursion*(flex-extend)

    def head_height(self):
        torso = self.poses[:, 1]
        return torso[:, 2] + rotate(torso[:, 3:], self.head_offset)[:, 2]

    def task_reward(self, root):
        local_up = rotate(self.poses[:, :, 3:], self.z_axis, inverse=True)
        bottoms = self.poses[:, :, 2] - (local_up.abs()*self.box_extents).sum(-1)
        on_feet = bottoms.index_select(1, self.end_indices[:2]).amin(1) <= .035
        other_body_down = bottoms.index_select(1, self.nonfeet).amin(1) <= .002
        fall = ~self.valid | ~on_feet | other_body_down | (self.torso_up < .4) | (self.up[:, 2] < .25)
        # Reward sustained head lowering. Limit credit for simply bowing at the waist.
        head_drop = self.body.rest_head_z - self.head_height()
        hip_height = self.body.centers[0, 2] - SOLE_Z
        drop = torch.minimum(head_drop, hip_height-root[:, 2]+.08)
        depth = (drop / hip_height).clamp(0, 1)
        return torch.where(fall, 0., DT*(.5 + (self.max_reward_per_second-.5)*depth)), fall


TARGETS = {"standing": Standing, "crouch": Crouching}
