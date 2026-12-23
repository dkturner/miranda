"""Free-standing Hotfish humanoid with paired flexor/extensor actuators."""
from itertools import combinations
from math import comb, radians

import numpy as np
import torch
from hotfish import physics, tensor
from scipy.spatial.transform import Rotation

from .feedback import PackedFeedback, cuda_snapshot
from . import balance
from .muscles import (FEEDBACK_HZ, SUBSTEPS, MIN_KNEE_GAP, KNEE_STOP_ALLOWANCE, SPINE_GAIN, MAX_REFLEX, Geometry, muscle_step,
                      posture_hinges, reset_activation)

# Reward shaping only. Angles are relative to the torso's bind direction in the pelvis frame.
WAIST_FREE_BEND = radians(8)
WAIST_BEND_SCALE = radians(16)
MAX_WAIST_DISCOUNT = .20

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


SPINE_SETTINGS = dict(stiffness=1800000., damping=850., angular_stiffness=65000., angular_damping=225.)
KNEE_SETTINGS = dict(stiffness=1800000., damping=600., angular_stiffness=48000., angular_damping=75.)


def knee_flexion_limit(hip, knee, ankle):
    # Compare the two rays from the knee in the plane perpendicular to its X hinge.
    ty, tz = (hip - knee)[1:]
    sy, sz = (ankle - knee)[1:]
    opening = np.arctan2(tz*sy - ty*sz, ty*sy + tz*sz) % (2*np.pi)
    return float(opening - MIN_KNEE_GAP - KNEE_STOP_ALLOWANCE)


class Body:
    def __init__(self, bind, *, stage1_replay=False, spatial=True, ground_height=0., legacy_spine=False, braced=False):
        self.braced = braced
        self.ground_height = ground_height
        self.spatial = spatial and not stage1_replay
        self.spine_settings = SPINE_SETTINGS if self.spatial and not legacy_spine else None
        self.model = physics.Model()
        self.names = []
        self.handles = []
        self.centers = []
        self.half_sizes = []
        rotations, masses, offsets, inertias = [], [], [], []
        hangs, knee_limits = [], []
        self.substeps = 4 if stage1_replay else SUBSTEPS
        self.knee_settings = None if stage1_replay else KNEE_SETTINGS
        for side in ("L", "R"):
            arm = bind[f"upperarm01.{side}"]
            elbow = bind[f"lowerarm01.{side}"]
            hangs.append(np.arctan2(np.sign(arm[0])*(elbow[0]-arm[0]), arm[2]-elbow[2]))
            hip, knee, ankle = (bind[f"{name}.{side}"] for name in ("upperleg01", "lowerleg01", "foot"))
            knee_limits.append(2.5 if stage1_replay else knee_flexion_limit(hip, knee, ankle))
        self.hinges = posture_hinges(hangs, knee_limits=knee_limits, balance=self.spatial, legacy_spine=legacy_spine)
        self.muscle_names = [f"{h.name}:{sign}" for h in self.hinges for sign in ("positive", "negative")]
        self.joints, self.anchors, self.axes = [], [], []
        contact = physics.ContactMaterial(friction=.9)
        settings = physics.JointSettings(stiffness=180000, damping=260, angular_stiffness=2400,
                                         angular_damping=14)

        knee_settings = physics.JointSettings(**self.knee_settings) if self.knee_settings else settings

        trunk_settings = physics.JointSettings(**self.spine_settings) if self.spine_settings else settings

        def box(name, center, size, mass, rotation=None, *, inertia=None, offset=None):
            rotation = Rotation.identity() if rotation is None else rotation
            offset = np.zeros(3) if offset is None else offset
            properties = dict(mass=mass) if inertia is None else dict(
                mass_properties=physics.MassProperties(mass, inertia, center=offset))
            square = np.square(size)
            inertias.append((square.sum()-square)*mass/12 if inertia is None else inertia)
            offsets.append(offset)
            handle = self.model.add_rigid(physics.Box(size), **properties,
                                          pose=physics.Pose(center, rotation.as_quat()), contact=contact)
            self.names.append(name)
            self.handles.append(handle)
            self.centers.append(np.asarray(center))
            self.half_sizes.append(np.asarray(size) / 2)
            rotations.append(rotation.as_quat())
            masses.append(mass)
            return len(self.handles)-1

        partitions = {}

        def partition(names, center, size, mass, rotation, axis, fractions, main):
            # Tile the original box with collision slabs. Share its bind-space
            # centre of mass and inertia across the serial axes.
            bounds = np.r_[0., np.cumsum(fractions)]
            ids = [None]*len(names)
            for i in [main, *(j for j in range(len(names)) if j != main)]:
                dims = np.array(size)
                offset = np.zeros(3)
                offset[axis] = dims[axis] * ((bounds[i]+bounds[i+1])/2 - .5)
                dims[axis] *= fractions[i]
                # Give each serial rotation a share of the original inertial
                # ellipsoid, independently of its narrow collision slab.
                part_mass = mass / len(names)
                square = np.square(size)
                inertia = (square.sum()-square)*part_mass/12
                ids[i] = box(names[i], center+rotation.apply(offset), dims, part_mass,
                             rotation, inertia=inertia, offset=-offset)
            partitions[ids[main]] = ids
            return ids

        def segment(name, start, end, width, depth, mass, frames=()):
            delta = end-start
            axis = delta/np.linalg.norm(delta)
            # Rotate local Z to the long axis, retaining the box's approximate frontal width.
            x = np.array([1., 0., 0.]) - axis * axis[0]
            x /= np.linalg.norm(x)
            orient = Rotation.from_matrix(np.column_stack((x, np.cross(axis, x), axis)))
            size = (width, depth, np.linalg.norm(delta)*.92)
            if frames:
                return partition((*frames, name), (start+end)/2, size, mass, orient, 2, (.16, .16, .68), 2)
            return box(name, (start+end)/2, size, mass, orient)

        def motor(bone, parent, child, axis=(1., 0., 0.), *, name=None):
            spec = self.hinges[len(self.joints)]
            if spec.name != (name or bone):
                raise ValueError(f"Expected {spec.name} in actuator table, got {bone}")
            joint_settings = trunk_settings if bone == "spine05" else settings
            if bone.startswith("lowerleg01."):
                joint_settings = knee_settings
            hinge = self.model.add_joint(physics.JointType.HINGE, self.handles[parent], self.handles[child],
                                         bind[bone], axis, spec.limits, joint_settings)
            self.model.add_motor(hinge, spec.cap)
            self.joints.append((spec.name, parent, child))
            self.anchors.append(bind[bone])
            self.axes.append(axis)

        hip = (bind["upperleg01.L"]+bind["upperleg01.R"])/2
        pelvis = box("pelvis", hip+[0, 0, .025], (.31, .20, .16), 10)
        spine = bind["spine05"]
        self.skin_joints = []
        if self.spatial:
            pitch, roll, torso = segment("torso", spine, bind["head"]+[0, 0, .15], .28, .17, 23.,
                                        ("trunk_pitch_frame", "trunk_roll_frame"))
            motor("spine05", pelvis, pitch)
            motor("spine05", pitch, roll, (0., 1., 0.), name="spine_roll")
            motor("spine05", roll, torso, (0., 0., 1.), name="spine_twist")
        else:
            torso = segment("torso", spine, bind["head"]+[0, 0, .15], .28, .17, 23.)
            motor("spine05", pelvis, torso)
        self.torso = torso
        self.skin_joints.append(("spine05", pelvis, torso))
        self.feet, self.sole_parts, self.hands, wrists = [], [], [], []
        self.ankle_pivot = (bind["foot.L"] + bind["foot.R"]) / 2
        for side in ("L", "R"):
            thigh, shin, ankle, toe, arm, elbow, wrist, finger = [
                f"{n}.{side}" for n in ("upperleg01","lowerleg01","foot","toe1-1",
                                        "upperarm01","lowerarm01","wrist","finger3-1")]
            outward = float(np.sign(bind[thigh][0]))
            if self.spatial:
                lateral, twist, upper = segment(thigh, bind[thigh], bind[shin], .13, .14, 7.5,
                                                (f"hip_abduction.{side}", f"hip_rotation.{side}"))
                motor(thigh, pelvis, lateral, (0., -outward, 0.), name=f"hip_abduction.{side}")
                motor(thigh, lateral, twist, (0., 0., outward), name=f"hip_rotation.{side}")
                motor(thigh, twist, upper)
            else:
                upper = segment(thigh, bind[thigh], bind[shin], .13, .14, 7.5)
                motor(thigh, pelvis, upper)
            lower = segment(shin, bind[shin], bind[ankle], .095, .10, 3.6)
            motor(shin, upper, lower)
            foot_center = (bind[toe]+bind[ankle])/2 + [0, .025, 0]
            size = (.105, .26, 2*(foot_center[2]-SOLE_Z))
            if self.spatial:
                front = float(np.clip(.5+(bind[toe][1]-foot_center[1])/size[1], .08, .45))
                forefoot, foot, rear = partition((toe, ankle, f"ankle_frame.{side}"), foot_center,
                                                 size, 1.35, Rotation.identity(), 1,
                                                 (front, .8-front, .2), 1)
                motor(ankle, lower, rear)
                motor(ankle, rear, foot, (0., outward, 0.), name=f"ankle_roll.{side}")
                motor(toe, foot, forefoot)
                self.sole_parts.append((foot, rear, forefoot))
            else:
                foot = box(ankle, foot_center, size, 1.35)
                motor(ankle, lower, foot)
            self.feet.append(foot)
            self.skin_joints.extend(((thigh, pelvis, upper), (shin, upper, lower), (ankle, lower, foot)))
            if self.spatial:
                self.skin_joints.append((toe, foot, forefoot))
            shoulder = f"shoulder01.{side}"
            # Represent the shoulder girdle, including scapular mass and inertia.
            girdle = box(shoulder, (bind[shoulder]+bind[arm])/2, (.15, .14, .16), 1.)
            humerus = segment(arm, bind[arm], bind[elbow], .085, .085, 2.1)
            forearm = segment(elbow, bind[elbow], bind[finger], .065, .065, 1.6)
            self.hands.append(forearm)
            wrists.append(bind[wrist])
            outward = np.sign(bind[arm][0])
            motor(shoulder, torso, girdle, axis=(0., outward, 0.))
            motor(arm, girdle, humerus)
            motor(elbow, humerus, forearm)
            self.skin_joints.extend(self.joints[-3:])
        if self.spatial:
            # Hotfish filters collisions between directly jointed bodies. Splitting
            # a collider must not introduce contact between its slabs or across
            # a previously filtered parent/child joint. A zero-wrench joint only
            # registers the pair with the collision filter.
            excluded = {tuple(sorted((p, c))) for _, p, c in self.joints}
            if self.spine_settings:
                # Close the three-axis chain at its common pivot. Zero angular
                # coefficients leave all trunk rotation to the three hinges.
                pivot_settings = physics.JointSettings(stiffness=trunk_settings.stiffness, damping=trunk_settings.damping,
                                                       angular_stiffness=0., angular_damping=0.)
                self.model.add_joint(physics.JointType.FIXED, self.handles[pelvis], self.handles[torso],
                                     spine, settings=pivot_settings)
                excluded.add((pelvis, torso))
            pairs = set()
            for parts in partitions.values():
                pairs.update(combinations(parts, 2))
            for _, p, c in self.skin_joints:
                pairs.update((a, b) for a in partitions.get(p, [p]) for b in partitions.get(c, [c]) if a != b)
            no_force = physics.JointSettings(stiffness=0, damping=0, angular_stiffness=0, angular_damping=0)
            for a, b in sorted({tuple(sorted(pair)) for pair in pairs} - excluded):
                self.model.add_joint(physics.JointType.FIXED, self.handles[a], self.handles[b],
                                     self.centers[a], settings=no_force)
        self.ground_parts = [part for foot in self.sole_parts for part in foot] if self.spatial else self.feet
        self.model.add_static(physics.Plane(), position=(0., 0., ground_height), contact=contact)
        self.max_torque_nm = np.array([h.cap for h in self.hinges])
        self.inertias = np.asarray(inertias)
        self.com_offsets = np.asarray(offsets)
        self.centers = np.array(self.centers)
        self.rest_rotation = Rotation.from_quat(rotations)
        self.head_offset = self.rest_rotation[torso].inv().apply(bind["head"]-self.centers[torso])
        self.rest_head_z = float(bind["head"][2]-SOLE_Z)
        self.wrist_offsets = self.rest_rotation[self.hands].inv().apply(wrists-self.centers[self.hands])
        self.masses = np.array(masses)
        self.mass_fractions = self.masses / self.masses.sum()
        self.count = len(self.handles)
        self.actions = len(self.muscle_names)
        self._geometries = {}

    def muscle_geometry(self, device, dtype):
        key = torch.device(device), dtype
        if key not in self._geometries:
            self._geometries[key] = Geometry.paired(self.hinges, device, dtype)
        return self._geometries[key]


def perturb_excitation(excitation, noise_percent, generator, *, paired=False, groups=1, extra_noise=None, controller=None):
    """Add independent muscle noise before activation dynamics, in percent of full excitation."""
    if noise_percent == 0:
        if controller is not None:
            controller.noise_clipping.zero_()
        return excitation
    # Evaluation runs the incumbent and challenger on identical disturbances.
    groups = 2 if paired else groups
    shape = (excitation.shape[0] // groups, excitation.shape[1])
    if extra_noise is None:
        noise = torch.randn(shape, dtype=excitation.dtype, device=excitation.device, generator=generator)
    else:
        # Keep the original regression leans on their original random stream.
        fixed_count, extra_generator = extra_noise
        options = dict(dtype=excitation.dtype, device=excitation.device)
        fixed = torch.randn((fixed_count, shape[1]), generator=generator, **options)
        extra = torch.randn((shape[0]-fixed_count, shape[1]), generator=extra_generator, **options)
        noise = torch.cat((fixed, extra))
    if groups > 1:
        noise = noise.repeat(groups, 1)
    noisy = excitation + noise * (noise_percent / 100)
    if controller is not None:
        controller.noise_clipping = ((noisy < 0) | (noisy > 1)).float().mean(1)
    return noisy.clamp(0, 1)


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
                   if name in ("spine05", "spine_roll", "spine_twist") or name.startswith(("shoulder01.", "upperarm01."))]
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
        self.com_offsets = constant(body.com_offsets) if body.spatial else None
        self.local_anchor = constant(rest.apply(anchors))
        parents = [body.joints[i][1] for i in indices]
        self.parents = torch.tensor(parents, device=device)
        self.local_axis = constant(body.rest_rotation[parents].inv().apply(np.asarray(body.axes)[indices]))
        self.single_axis_support = constant([body.joints[i][0] == "spine05" and not body.spatial for i in indices])
        self.indices = torch.tensor(indices, device=device)
        self.children = torch.tensor(children, device=device)
        self.capacity = constant(body.max_torque_nm)

    def gravity_load(self, poses):
        joint = poses.index_select(1, self.children)
        anchor = joint[:, :, :3] + rotate(joint[:, :, 3:], self.local_anchor)
        centers = poses[..., :3]
        if self.com_offsets is not None:
            centers = centers + rotate(poses[..., 3:], self.com_offsets)
        lever = self.mass_fraction @ centers - anchor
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
    reward_version = 2
    max_reward_per_second = 1.
    label = "Standing"
    goal_fields = (*GOAL_FIELDS, "crouch")
    goal_command = np.append(STAND, np.float32(0))

    def __init__(self, device, body, batch, place="cpu", *, reflexes=True, compile_control=True):
        self.body, self.batch = body, batch
        self.rest_pelvis_height = float(body.centers[0, 2] - SOLE_Z)
        self.place = torch.device(place)
        self.shared = self.place.type == "cuda"
        self.world = body.model.compile(device, batch_size=batch, cuda_shared=self.shared)
        if self.shared:
            if hasattr(self.world, "reserve_max_contacts"):
                self.world.reserve_max_contacts()
            else:
                # Older Hotfish bindings: our rigid-only model needs at most
                # eight contacts per unordered pair, including the floor.
                self.world.reserve_contacts(8 * comb(len(body.model.rigid_rest_poses), 2))
        self.feedback = PackedFeedback(device, self.world, self.place) if self.shared else None
        self.commands = tensor.Tensor(device, (batch, len(body.joints)), host_visible=not self.shared,
                                      cuda_shared=self.shared)
        self.holding_cost = HoldingCost(body, self.place)
        self.geometry = body.muscle_geometry(self.place, torch.float32)
        self.max_torque, self.neutral = self.geometry.cap, self.geometry.q0
        self.reflexes = reflexes
        self.wrists = self.constant(body.wrist_offsets)
        self.end_indices = torch.tensor(body.feet + body.hands, device=self.place)
        self.goal = self.constant(self.goal_command)
        self.spine_axis = self.constant(body.axes[0])
        self.z_axis = self.constant([0, 0, 1])
        chest_axis = body.rest_rotation[body.torso].apply((0., 0., 1.))
        self.neutral_chest_axis = self.constant(body.rest_rotation[0].inv().apply(chest_axis))
        if body.spatial:
            self.soles = torch.tensor(body.sole_parts, device=self.place)
            self.sole_sizes = self.constant(np.array(body.half_sizes)[body.sole_parts])
            area = np.prod(np.array(body.half_sizes)[body.sole_parts][..., :2], axis=-1)
            self.sole_areas = self.constant(area / area.sum(1, keepdims=True))
            self.com_offsets = self.constant(body.com_offsets)
            self.mass_weights = self.constant(body.mass_fractions)
            names = [h.name for h in body.hinges]
            self.ankle_joints = torch.tensor([[names.index(f"foot.{s}"), names.index(f"ankle_roll.{s}")]
                                              for s in ("L", "R")], device=self.place)
            self.ankle_sign = self.constant([[1., body.axes[names.index(f"ankle_roll.{s}")][1]]
                                             for s in ("L", "R")])
        from .control import ACTION_NAMES, Impedance
        self.stance = Impedance(self) if body.braced else None
        self.action_spec = tuple(ACTION_NAMES if body.braced else body.muscle_names)
        self.identity = self.constant([0, 0, 0, 1])
        self._compiled_feedback = None
        self.reset()
        if self.shared and compile_control:
            self._compile_control()

    def _compile_control(self):
        # Keep Vulkan submissions, random draws and per-lane resets outside
        # the graphs. Each compiled call sees one completed feedback sample.
        def fuse(method):
            return torch.compile(method, fullgraph=True, options={"emulate_precision_casts": True})

        self._compiled_feedback = fuse(self._update_feedback)
        self._actuate = fuse(self._actuate)
        self._finish_tick = fuse(self._finish_tick)
        self.observe = fuse(self.observe)
        self.holding_cost.gravity_load = fuse(self.holding_cost.gravity_load)
        if self.stance is not None:
            self.stance.tick = fuse(self.stance.tick)

    def constant(self, a):
        return torch.as_tensor(a, dtype=torch.float32, device=self.place)

    def snapshot(self, storage):
        if self.shared:
            return cuda_snapshot(storage, self.place)
        view = storage.view
        raw = bytearray(view.buffer.get_data(view.offset, view.byte_size))
        return torch.frombuffer(raw, dtype=torch.float32).reshape(tuple(view.shape))

    def reset(self, tilt=(0., 0.), *, instances=None):
        full = instances is None
        lanes = list(range(self.batch)) if full else list(instances)
        if not lanes:
            return
        if len(set(lanes)) != len(lanes) or min(lanes) < 0 or max(lanes) >= self.batch:
            raise ValueError("Invalid reset lane indices")
        tilts = np.broadcast_to(tilt, (len(lanes), 2))
        if full:
            self.world.reset()
        else:
            self.world.reset(lanes)
        origins, velocities, spins = [], [], []
        for instance, angles in zip(lanes, tilts, strict=True):
            # Pitch about the ankles. A lateral push supplies the second balance
            # disturbance without rolling either sole off the floor at reset.
            rotation = Rotation.from_rotvec([angles[0], 0., 0.])
            pivot = self.body.ankle_pivot
            points = rotation.apply(self.body.centers-pivot) + pivot
            points[self.body.ground_parts] = self.body.centers[self.body.ground_parts]
            points[:, 2] -= SOLE_Z
            orientations = (rotation * self.body.rest_rotation).as_quat()
            orientations[self.body.ground_parts] = self.body.rest_rotation[self.body.ground_parts].as_quat()
            origins.append(points[0])
            omega = np.array([0., angles[1]*3., 0.])
            support = points[self.body.ground_parts].mean(axis=0)
            velocities.append(np.cross(omega, points[0]-support))
            spins.append(rotation.inv().apply(omega))
            com_points = points + Rotation.from_quat(orientations).apply(self.body.com_offsets) if self.body.spatial else points
            for i, (handle, xyz, quat) in enumerate(zip(self.body.handles, points, orientations)):
                angular = np.zeros(3) if i in self.body.ground_parts else omega
                velocity = np.cross(angular, com_points[i]-support)
                self.world.set_rigid_state(handle, physics.Pose(xyz, quat), velocity, angular, instance=instance)
        if full:
            self.origin = self.constant(np.array(origins))
            self.prev_root = self.origin.clone()
            self.activation = torch.empty((self.batch, self.body.actions), device=self.place)
            self.velocity = self.constant(np.array(velocities))
            self.spin = self.constant(np.array(spins))
            self.work_j = torch.zeros(self.batch, device=self.place)
            self.hold_j = torch.zeros_like(self.work_j)
            self.lane_ticks = torch.zeros(self.batch, dtype=torch.long, device=self.place)
            self.ticks = 0
            if self.body.spatial:
                self.previous_com = self.previous_feet = None
                self.support_load = self.work_j.new_zeros(self.batch, 2, 3)
                self.contact_seconds = self.work_j.new_zeros(self.batch, 2)
        else:
            self.origin[lanes] = self.constant(np.array(origins))
            self.prev_root[lanes] = self.origin[lanes]
            self.velocity[lanes] = self.constant(np.array(velocities))
            self.spin[lanes] = self.constant(np.array(spins))
            self.work_j[lanes] = self.hold_j[lanes] = 0.
            self.lane_ticks[lanes] = 0
        reset_lanes = slice(None) if full else lanes
        if self.stance is None:
            reset_activation(self.activation, reset_lanes)
        else:
            self.stance.pushes.reset(lanes, tilts)
            self.stance.reset(reset_lanes)
            self.activation[reset_lanes] = self.stance.preload
        if hasattr(self, "muscle_diagnostics"):
            self.muscle_diagnostics[reset_lanes] = 0.
            self.peak_raw_nm[reset_lanes] = 0.
        if self.goal.ndim == 2:
            self.goal = self.goal.clone()
            self.goal[reset_lanes] = self.constant(self.goal_command)
        self.read(reset_lanes=None if full else lanes, resetting=True)
        _, _, _, active, passive, _ = self.forces(self.activation, 0.)
        if full:
            self.tension = active + passive
        else:
            self.tension[lanes] = active[lanes] + passive[lanes]
        # World.reset clears solver motor commands. The external command buffer
        # is overwritten in full before each physics step.

    def read(self, *, contacts=True, reset_lanes=None, resetting=False):
        b = self.body
        if self.feedback is None:
            poses = self.snapshot(self.world.pose_tensor)
            joint = self.snapshot(self.world.joint_tensor)
            loads = self.snapshot(self.world.contact_force_tensor) if contacts else None
        else:
            poses, joint, loads = self.feedback.read()
        process = self._update_feedback if resetting or self._compiled_feedback is None else self._compiled_feedback
        process(poses, joint, loads, contacts, reset_lanes)

    def _update_feedback(self, poses, joint, loads, contacts, reset_lanes):
        b = self.body
        poses = poses[:, :b.count]
        joint = joint[:, :len(b.joints)]
        if contacts:
            if b.spatial:
                raw = loads[:, self.soles, 2]
                self.contacts = raw.sum(-1)
            else:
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
        self.torso_up = 1 - 2*self.poses[:, self.body.torso, 3:5].square().sum(1)

        if b.spatial and contacts:
            self.read_support(raw.nan_to_num(), reset_lanes)

    def read_support(self, raw, reset_lanes=None):
        self.heading = balance.heading_frame(self.root)
        parts = self.poses[:, self.soles]
        pos = parts[..., :3]
        up = rotate(parts[..., 3:], self.z_axis, inverse=True)
        heights = pos[..., 2] - self.body.ground_height - (up.abs()*self.sole_sizes).sum(-1)
        self.foot_height = heights.amin(-1)
        feet = (pos*self.sole_areas[..., None]).sum(2)
        centers = self.poses[..., :3] + rotate(self.poses[..., 3:], self.com_offsets)
        com = (centers*self.mass_weights[:, None]).sum(1)
        first = self.previous_com is None
        dt = 1/FEEDBACK_HZ
        velocity = torch.zeros_like(com) if first else (com-self.previous_com)/dt
        foot_velocity = torch.zeros_like(feet) if first else (feet-self.previous_feet)/dt
        self.previous_com, self.previous_feet = com, feet
        if reset_lanes is None:
            self.foot_velocity = torch.cat((foot_velocity[..., :2] @ self.heading, foot_velocity[..., 2:]), -1)
            self.support_load, self.contact_seconds = balance.update_loads(
                raw, heights, self.support_load, self.contact_seconds, 0. if first else dt)
            self.com_velocity = (velocity[:, None, :2] @ self.heading).squeeze(1)
        else:
            # Reading the new poses is not another feedback interval for surviving lanes.
            self.foot_velocity[reset_lanes] = 0.
            self.com_velocity[reset_lanes] = 0.
            self.support_load[reset_lanes] = 0.
            self.contact_seconds[reset_lanes] = 0.
        self.contacts = self.support_load.sum(-1)
        self.stance_inputs = (self.heading, com[:, :2], self.com_velocity, pos[..., :2], self.support_load)

    def set_goal(self, command):
        self.goal = self.constant(command).expand(self.batch, len(self.goal_fields))

    def observe(self, goal=None):
        ends = self.poses.index_select(1, self.end_indices)
        relative = ends[:, :, :3] - self.poses[:, :1, :3]
        if self.body.spatial:
            relative[:, :2] = self.previous_feet - self.poses[:, :1, :3]
        relative[:, 2:] += rotate(ends[:, 2:, 3:], self.wrists)
        local = rotate(self.root[:, None], relative, inverse=True)
        command = self.goal if goal is None else self.constant(goal)
        support = ()
        if self.body.spatial:
            patch = torch.stack((self.support_load[..., :2].sum(-1), self.support_load[..., 2]), -1)
            support = (self.com_velocity, (patch/350).flatten(1), self.foot_velocity.flatten(1),
                       self.foot_height, self.contact_seconds)
        reference = self.stance.features(self) if self.stance is not None else ()
        return torch.cat((self.up, rotate(self.root, self.velocity, inverse=True), self.spin*.2,
                          self.poses[:, 0, 2:3], self.torso_up[:, None], self.joint[:, :, 0],
                          self.joint[:, :, 1]*.1, (self.contacts/350).clamp(0, 2), local.flatten(1),
                          self.activation, command.expand(self.batch, -1), *support,
                          self.muscle_strain(), self.tension, *reference), dim=1).clamp(-5, 5)

    def muscle_strain(self):
        return -(self.joint[:, :, 0]-self.neutral) @ self.geometry.S

    def forces(self, excitation, dt):
        angle, rate = self.joint.unbind(-1)
        return muscle_step(angle, rate, self.activation, excitation, self.neutral,
                           self.geometry.S, self.geometry.C, dt,
                           **({} if self.stance is None else dict(speed_scale=self.stance.speed, stretch_gain=self.stance.gain,
                               hold_strain=self.stance.hold)))

    def feedback_excitation(self, voluntary):
        if not self.reflexes:
            return voluntary
        if self.stance is not None:
            return self.stance.feedback(self, voluntary)
        torso_up = rotate(self.poses[:, self.body.torso, 3:], self.z_axis)
        align = torch.linalg.cross(torso_up, self.z_axis.expand_as(torso_up))
        pitch = (align * rotate(self.root, self.spine_axis)).sum(1)
        correction = (SPINE_GAIN*pitch).clamp(-MAX_REFLEX, MAX_REFLEX)
        excitation = voluntary.clone()
        excitation[:, 0] += correction.clamp_min(0)
        excitation[:, 1] += (-correction).clamp_min(0)
        if self.body.spatial:
            response = balance.ankle_response(*self.stance_inputs, self.goal[..., 4:6])
            response = response * self.ankle_sign
            excitation[:, 2*self.ankle_joints] += response.clamp_min(0)
            excitation[:, 2*self.ankle_joints+1] += (-response).clamp_min(0)
        return excitation.clamp(0, 1)

    def apply_torque(self, command, dt):
        if self.shared:
            stream = torch.cuda.current_stream(self.place)
            with self.commands.external_access(stream=stream.cuda_stream) as shared:
                torch.from_dlpack(shared).copy_(command)
            # PackedFeedback queues its read on the same Vulkan queue. The CUDA
            # stream acquires the finished result through the shared buffer.
            self.world.submit(dt, substeps=self.body.substeps, commands=self.commands.view)
        else:
            self.commands.view.buffer.set_data(0, command.contiguous().numpy())
            self.world.step(dt, substeps=self.body.substeps, commands=self.commands.view)

    def _actuate(self, excitation, dt, gravity_load):
        u = self.feedback_excitation(excitation)
        self.activation, _, _, active, passive, raw = self.forces(u, dt)
        self.tension = active + passive
        command = self.geometry.command(raw)
        active_sum = active[:, ::2] + active[:, 1::2]
        passive_sum = passive[:, ::2] + passive[:, 1::2]
        reflex = (u-excitation).abs()
        diagnostics = torch.stack((
            active_sum, passive_sum, raw, (raw.abs() > self.max_torque).to(raw.dtype),
            reflex[:, ::2] + reflex[:, 1::2],
            self.holding_cost.WATTS_PER_NM * active_sum * self.max_torque), dim=-1)
        hold = dt*self.holding_cost.power(self.tension[:, ::2], self.tension[:, 1::2], gravity_load)
        return command, raw.abs(), diagnostics, hold

    def step(self, excitation):
        if self.stance is not None:
            self.stance.pushes.step(self)
        previous_rotation = self.root
        work = torch.zeros_like(self.work_j)
        hold = torch.zeros_like(work)
        gravity_load = self.holding_cost.gravity_load(self.poses)
        dt = 1 / FEEDBACK_HZ
        intervals = round(DT * FEEDBACK_HZ)
        diagnostics = 0.
        peak = None
        for substep in range(intervals):
            angle = self.joint[:, :, 0]
            command, magnitude, report, cost = self._actuate(excitation, dt, gravity_load)
            peak = magnitude if peak is None else torch.maximum(peak, magnitude)
            diagnostics = diagnostics + report
            hold += cost
            self.apply_torque(command, dt)
            self.read(contacts=self.body.spatial or substep == intervals-1)
            work += joint_work_joules(command * self.max_torque, angle, self.joint[:, :, 0])
        self.ticks += 1
        return self._finish_tick(work, hold, diagnostics, intervals, peak, previous_rotation)

    def _finish_tick(self, work, hold, diagnostics, intervals, peak, previous_rotation):
        self.muscle_diagnostics = diagnostics / intervals
        self.peak_raw_nm = peak
        self.work_j = work
        self.hold_j = hold
        self.spin = angular_velocity(previous_rotation, self.root)
        root = self.poses[:, 0, :3]
        self.velocity = (root-self.prev_root)/DT
        self.prev_root = root
        self.lane_ticks += 1
        return self.task_reward(root)

    def posture_reward(self, rate, fall):
        if self.reward_version == 2:
            expected = rotate(self.poses[:, 0, 3:], self.neutral_chest_axis)
            actual = rotate(self.poses[:, self.body.torso, 3:], self.z_axis)
            self.waist_bend = torch.acos((expected * actual).sum(-1).clamp(-1., 1.))
            excess = (self.waist_bend - WAIST_FREE_BEND).clamp_min(0.) / WAIST_BEND_SCALE
            discount = -MAX_WAIST_DISCOUNT * torch.expm1(-excess.square())
            rate = rate * (1. - discount)
        return torch.where(fall, 0., DT * rate), fall

    def task_reward(self, root):
        height = root[:, 2]/self.rest_pelvis_height
        self.failure_tests = {"invalid": ~self.valid, "low_pelvis": height < .67,
                              "torso_tilt": self.torso_up < .5, "pelvis_tilt": self.up[:,2] < .45}
        fall = ~self.valid | (height < .67) | (self.torso_up < .5) | (self.up[:, 2] < .45)
        if self.stance is not None:
            m = self.stance.measures(self)
            self.stance.last_measures = m
            quality = (.25 * torch.exp(-(m["tilt"]/.18).square()) +
                       .20 * torch.exp(-(m["height_error"]/.06).square()) +
                       .20 * torch.exp(-(m["error"]/.08).square()) +
                       .15 * torch.exp(-(m["speed"]/.25).square()) +
                       .10 * m["supported"] * torch.exp(-(m["slip"]/.08).square()) +
                       .10 * (1-m["near_stop"]))
            return torch.where(fall,0.,DT*(.5+.5*quality)), fall
        distance = torch.linalg.vector_norm(root[:, :2]-self.origin[:, :2], dim=1)
        quality = (.38*self.torso_up.clamp(0, 1) + .24*torch.exp(-4*(height-1).abs()) +
                   .18*torch.exp(-3*distance) + .1*torch.exp(-(self.joint[:, :, 0]-self.neutral).square().mean(1)) +
                   .1*(1-self.activation.square().mean(1)))
        return self.posture_reward(.5 + .5*quality, fall)


class Crouching(Standing):
    max_reward_per_second = 2.5
    label = "Crouch"
    goal_command = np.array([0.] * len(GOAL_FIELDS) + [1.], dtype=np.float32)

    def __init__(self, device, body, batch, place="cpu", *, reflexes=True, compile_control=True):
        super().__init__(device, body, batch, place, reflexes=reflexes, compile_control=compile_control)
        if body.braced:
            raise ValueError("The impedance-v1 protocol is standing only")
        self.head_offset = self.constant(body.head_offset)
        self.box_extents = self.constant(np.array(body.half_sizes))
        self.nonfeet = torch.tensor([i for i in range(body.count) if i not in body.ground_parts], device=self.place)
        self.ground_indices = torch.tensor(body.ground_parts, device=self.place)
        bias = {"upperleg01": -.06, "lowerleg01": .055, "foot": -.08}
        delta = self.constant([bias.get(name.split(".")[0], 0.) for name, _, _ in body.joints])
        self.initial_excitation = .27 + torch.stack((delta.clamp_min(0), (-delta).clamp_min(0)), 1).flatten()

    def head_height(self):
        torso = self.poses[:, self.body.torso]
        return torso[:, 2] + rotate(torso[:, 3:], self.head_offset)[:, 2]

    def task_reward(self, root):
        local_up = rotate(self.poses[:, :, 3:], self.z_axis, inverse=True)
        bottoms = self.poses[:, :, 2] - (local_up.abs()*self.box_extents).sum(-1)
        on_feet = bottoms.index_select(1, self.ground_indices).amin(1) <= .035
        other_body_down = bottoms.index_select(1, self.nonfeet).amin(1) <= .002
        self.failure_tests = {"invalid": ~self.valid, "airborne": ~on_feet, "body_contact": other_body_down,
                              "torso_tilt": self.torso_up < .4, "pelvis_tilt": self.up[:,2] < .25}
        fall = ~self.valid | ~on_feet | other_body_down | (self.torso_up < .4) | (self.up[:, 2] < .25)
        # Reward sustained head lowering. Limit credit for simply bowing at the waist.
        head_drop = self.body.rest_head_z - self.head_height()
        hip_height = self.rest_pelvis_height
        drop = torch.minimum(head_drop, hip_height-root[:, 2]+.08)
        depth = (drop / hip_height).clamp(0, 1)
        return self.posture_reward(.5 + (self.max_reward_per_second-.5)*depth, fall)


TARGETS = {"standing": Standing, "crouch": Crouching}


def control_world(task, device, body, batch, place, *, compile_control=True):
    return TARGETS[task](device, body, batch, place, compile_control=compile_control)
