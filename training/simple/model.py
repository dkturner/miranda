"""A four-legged Hotfish model and its live scene."""

from collections.abc import Sequence
from dataclasses import dataclass
from math import cos, pi, sin
from struct import Struct, iter_unpack
from typing import cast, overload

import numpy as np
from hotfish import direct, geom, linalg, physics, pyscene, tensor

from .sensors import GRAVITY, Sensors, read_sensors, rollout_sensors, torso_velocity


DT = 1 / 120
SUBSTEPS = 4
_TORSO = physics.Box([1.0, 3.0, 1.0])
_UPPER = physics.Box([0.2, 0.2, 0.75])
# The shin starts at the knee and ends at the original sole position.
_LOWER = physics.Box([0.2, 0.2, 0.625])
_FLOOR = physics.Box([4.0, 50.0, 0.2])
_FLOOR_POSITION = [0.0, 0.0, -1.5]
_FRICTION = 0.9
_HIPS = ((0.6, -1.0), (-0.6, -1.0), (0.6, 1.0), (-0.6, 1.0))
_HIP_REST = -0.75
_KNEE_REST = 0.9
_HIP_TO_KNEE = 1.0
_UPPER_CENTER = 0.5
_LOWER_CENTER = _LOWER.size[2] / 2
_HIP_LIMITS = [-0.85, 1.3]
_KNEE_LIMITS = [-_KNEE_REST, pi - _KNEE_REST]
_TORSO_MASS = 8.0
_SEGMENT_MASS = 1.0
_POSE = Struct("=7f")

# Each hinge has a positive and negative pull, in that order. A muscle
# wraps around the hinge at a fixed radius, so length changes by r * angle.
_MOMENT_ARM = 0.1  # m
_PRESTRETCH = 0.16  # m at the bent rest pose
_DAMPING_TIME = 0.048  # s, damping coefficient divided by spring stiffness
_COCONTRACTION_STIFFNESS = 8.0
_COCONTRACTION_DAMPING = 1.6
_HIP_TORQUE = 80.0  # N m
_KNEE_TORQUE = 60.0
_MAX_FORCE = tuple(t / _MOMENT_ARM for t in (_HIP_TORQUE, _KNEE_TORQUE) * len(_HIPS))
MUSCLE_COUNT = 2 * len(_MAX_FORCE)


@overload
def _unit(value: float) -> float: ...


@overload
def _unit(value: tensor.Expr) -> tensor.Expr: ...


@overload
def _unit(value: np.ndarray) -> np.ndarray: ...


def _unit(value: float | tensor.Expr | np.ndarray):
    if isinstance(value, np.ndarray):
        return np.clip(value, 0.0, 1.0)
    if isinstance(value, tensor.Expr):
        return tensor.minimum(tensor.maximum(value, tensor.Expr(0.0)), tensor.Expr(1.0))
    return min(1.0, max(0.0, value))


def _muscle_pair(a, b, angle, speed, capacity):
    """Return the normalized hinge torque and both muscle tensions in N."""
    stretch = angle * (_MOMENT_ARM / _PRESTRETCH)
    rate = speed * (_MOMENT_ARM / _PRESTRETCH)
    # At zero speed the unloaded balance point is stretch = (a-b)/(a+b).
    # Scaling both activations together stiffens that same pose. Writing
    # the error this way also permits complete release without division.
    error = (a - b) - (a + b) * stretch
    coactivation = a * b
    damping = _DAMPING_TIME * (1 + _COCONTRACTION_DAMPING * coactivation)
    shift = _COCONTRACTION_STIFFNESS * coactivation * error - stretch - damping * rate
    positive = a * (1 + shift)
    negative = b * (1 - shift)

    # Scale both pulls together at the force limit. Clipping the loaded
    # muscle alone halves the restoring slope at full co-contraction.
    if isinstance(positive, tensor.Expr):
        scale = tensor.maximum(tensor.Expr(1.0), tensor.maximum(positive, negative))
    elif isinstance(positive, np.ndarray):
        scale = np.maximum(1.0, np.maximum(positive, negative))
    else:
        scale = max(1.0, positive, negative)
    positive = capacity * _unit(positive / scale)
    negative = capacity * _unit(negative / scale)
    return (positive - negative) / capacity, positive, negative


def _muscle_step(activations: Sequence[float], joints: Sequence[tuple[float, float]]):
    forces = []
    commands = []
    for i, ((angle, speed), capacity) in enumerate(zip(joints, _MAX_FORCE, strict=True)):
        command, positive, negative = _muscle_pair(
            activations[2*i], activations[2*i + 1], angle, speed, capacity
        )
        forces.extend((positive, negative))
        commands.append(command)
    return commands, tuple(forces)


def pair_power(a, b, positive, negative, speed, capacity):
    """Estimated W per joint, including isometric effort and gross work.

    The heat coefficient (0.4/s) is a tuning parameter. Both muscles pay
    for activation and movement, even when their net torque is zero.
    """
    heat = 0.4 * capacity * _MOMENT_ARM * (a*a + b*b)
    return heat + _MOMENT_ARM * abs(speed) * (positive + negative)


def _joint_speeds(orientation: tensor.Expr, spin: tensor.Expr) -> tensor.Expr:
    """Project relative angular velocity onto each parent's rotated X axis."""
    parents = tensor.constant([0, 1, 0, 3, 0, 5, 0, 7])
    children = tensor.constant(list(range(1, 9)))
    q = orientation[parents]
    x, y, z, w = (q[:, :, i] for i in range(4))
    axis = tensor.stack([1 - 2*(y*y + z*z), 2*(x*y + w*z), 2*(x*z - w*y)])
    return tensor.sum(axis * (spin[children] - spin[parents]), axis=2)


def _down(anchor: list[float], angle: float, distance: float) -> list[float]:
    """Move along local -Z after a rotation about X."""
    x, y, z = anchor
    return [x, y + distance * sin(angle), z - distance * cos(angle)]


def build_model() -> physics.Model:
    """Build the walker without a window for simulation or differentiation.

    Bodies are torso, four upper/lower pairs, then floor. The eight internal
    motors apply the net torques from the sixteen muscle forces.
    """
    model = physics.Model(gravity=GRAVITY)
    torso = model.add_rigid(_TORSO, mass=_TORSO_MASS)
    settings = physics.JointSettings(
        stiffness=100_000, damping=200, angular_stiffness=4000, angular_damping=12
    )
    grip = physics.ContactMaterial(friction=_FRICTION)

    def segment(
        parent: physics.RigidBody, anchor: list[float], angle: float,
        shape: physics.Box, offset: float, limits: list[float], torque: float,
    ) -> physics.RigidBody:
        pose = physics.Pose(_down(anchor, angle, offset), [sin(angle / 2), 0, 0, cos(angle / 2)])
        body = model.add_rigid(shape, mass=_SEGMENT_MASS, pose=pose, contact=grip)
        hinge = model.add_joint(
            physics.JointType.HINGE, parent, body, anchor, axis=[1, 0, 0],
            limits=limits, settings=settings,
        )
        model.add_motor(hinge, max_effort=torque)
        return body

    # Hotfish needs the composed body poses when it creates the hinges.
    for x, y in _HIPS:
        hip = [x, y, 0.0]
        knee = _down(hip, _HIP_REST, _HIP_TO_KNEE)
        upper = segment(torso, hip, _HIP_REST, _UPPER, _UPPER_CENTER, _HIP_LIMITS, _HIP_TORQUE)
        segment(upper, knee, _HIP_REST + _KNEE_REST, _LOWER, _LOWER_CENTER, _KNEE_LIMITS, _KNEE_TORQUE)

    model.add_static(_FLOOR, position=_FLOOR_POSITION, contact=grip)
    return model


def compile_rollout(d: direct.ResourceGroup, model: physics.Model, batch_size: int = 1,
                    *, include_motion: bool = False, checkpoint_interval: int | None = None):
    """Compile differentiable physics with joint angles and spring forces.

    State fields are position, XYZW orientation, linear and angular velocity.
    Activations have shape (substeps, 16, batch_size). Repeat each input
    SUBSTEPS times to match SimpleWalker.step. Observations are joint angles,
    spring tensions, world pad forces (4, batch, 3), pad angles (4, batch),
    torso-frame apparent gravity (batch, 3) and its tilt (batch,).
    With include_motion, append the joint speeds used for the pulls and
    the torso's post-step position, orientation, velocity and spin.
    """
    bodies = (len(model.rigid_rest_poses), batch_size)
    state = (
        tensor.input("position", (*bodies, 3)),
        tensor.input("orientation", (*bodies, 4)),
        tensor.input("velocity", (*bodies, 3)),
        tensor.input("spin", (*bodies, 3)),
    )
    activations = tensor.input("activations", (MUSCLE_COUNT, batch_size))
    pairs = _unit(activations).reshape(model.action_count, 2, batch_size)
    angle = model.joint_coordinates(state[0], state[1])
    speed = _joint_speeds(state[1], state[3])
    capacity = tensor.constant(list(_MAX_FORCE))[:, None]
    commands, positive, negative = _muscle_pair(pairs[:, 0], pairs[:, 1], angle, speed, capacity)
    forces = tensor.stack([positive, negative]).transpose(1, 2).reshape(MUSCLE_COUNT, batch_size)
    # Smooth the friction transition so foot contact has stable derivatives.
    contact = physics.RigidContactSettings(stiffness=24_000, damping=100, slip_speed=0.4)
    after = model.rigid_step(*state, commands, dt=DT / SUBSTEPS, contact=contact)
    angles = model.joint_coordinates(after[0], after[1])
    sensors = rollout_sensors(state, after, DT / SUBSTEPS, _LOWER, _FLOOR, _FRICTION, contact)
    motion = (speed, *(field[0] for field in after)) if include_motion else ()
    return tensor.compile_rollout(d, state, activations, after, observations=(angles, forces, *sensors, *motion),
                                  checkpoint_interval=checkpoint_interval)


@dataclass
class LimbTransforms:
    upper: pyscene.Transform
    lower: pyscene.Transform

    def set_angles(self, hip: float, knee: float) -> None:
        """Apply hinge displacements in each joint's parent frame."""
        for node, angle in ((self.upper, _HIP_REST + hip), (self.lower, _KNEE_REST + knee)):
            rotation = linalg.rotation_from_axis_angle(linalg.Vec3f(1, 0, 0), angle)
            node.matrix = cast(list[list[float]], memoryview(rotation).tolist())


@dataclass
class BodyTransforms:
    torso: pyscene.Transform
    front_left: LimbTransforms
    front_right: LimbTransforms
    back_left: LimbTransforms
    back_right: LimbTransforms

    @property
    def limbs(self):
        return self.front_left, self.front_right, self.back_left, self.back_right


def _joint_sphere(radius: float) -> geom.TriangleMesh:
    """Shared visual mesh from evenly distributed points on a sphere."""
    i = np.arange(768)
    z = 1 - 2 * (i + 0.5) / len(i)
    r = np.sqrt(1 - z*z)
    azimuth = i * pi * (3 - np.sqrt(5))
    points = np.column_stack((r*np.cos(azimuth), r*np.sin(azimuth), z))
    mesh = geom.TriangleMesh.convex_hull((radius * points).tolist())
    normals = np.asarray(mesh.positions) / radius
    mesh.vertex_attributes.set("normal", geom.AttributeType.VEC3, normals.tolist())
    return mesh


def _build_scene(scene: pyscene.Scene) -> tuple[pyscene.Container, BodyTransforms]:
    def matte(color):
        surface = scene.add_material("pbr").set_param("roughnessFactor", .9)
        return surface.set_param("metallicFactor", 0.).set_param("baseColorFactor", (*color, 1.))

    root = scene.add_container()
    floor = matte((.065, .12, .17))
    ground = scene.add_apply().set(floor).set(scene.add_transform().translate(*_FLOOR_POSITION))
    root.add(ground.then(scene.add_mesh(geom.PolygonMesh.cuboid(*_FLOOR.size))))
    # Metre marks make forward travel visible under the tracking camera.
    stripe = matte((.18, .30, .37))
    mark = scene.add_mesh(geom.PolygonMesh.cuboid(_FLOOR.size[0], .012, .001))
    half_track = int(_FLOOR.size[1]/2)
    for y in range(1 - half_track, half_track):
        line = scene.add_transform().translate(0, y, _FLOOR_POSITION[2] + _FLOOR.size[2]/2)
        root.add(scene.add_apply().set(stripe).set(line).then(mark))

    torso = scene.add_transform()
    shell = matte((.62, .77, .86))
    body = scene.add_apply().set(torso).set(shell)
    body.then(scene.add_mesh(geom.PolygonMesh.cuboid(*_TORSO.size)))
    root.add(body)

    # Mesh centres are offsets from the pivots, outside the joint chain.
    def link(shape, offset):
        mesh = scene.add_mesh(geom.PolygonMesh.cuboid(*shape.size))
        return scene.add_apply().set(scene.add_transform().translate(0, 0, -offset)).then(mesh)

    limb_material = matte((.2, .56, .68))
    upper_box = link(_UPPER, _UPPER_CENTER)
    lower_box = link(_LOWER, _LOWER_CENTER)
    joint = scene.add_apply().set(matte((.95, .52, .16))).then(scene.add_mesh(_joint_sphere(.175)))
    limbs = []
    for x, y in _HIPS:
        limb = LimbTransforms(scene.add_transform(), scene.add_transform())
        limb.set_angles(0.0, 0.0)
        limbs.append(limb)
        hip = scene.add_apply().set(scene.add_transform().translate(x, y, 0)).set(limb.upper)
        knee = scene.add_apply().set(scene.add_transform().translate(0, 0, -_HIP_TO_KNEE)).set(limb.lower)
        body.then(hip.set(limb_material))
        hip.then(joint).then(upper_box).then(knee)
        knee.then(joint).then(lower_box)
    return root, BodyTransforms(torso, *limbs)


class WalkerSimulation:
    """Control each leg with hip +/- and knee +/- activations in [0, 1].

    Leg order is front left, front right, back left, back right.
    previous_activations holds the last control tick's clamped inputs.
    spring_forces holds the last applied tensions in N, in the same order.
    sensors averages the last control interval. sensor_samples preserves its
    individual substeps, including brief impacts. energy_j is the estimated
    energy spent during that interval, in joules.
    """

    action_count = MUSCLE_COUNT

    def __init__(self, d: direct.Device) -> None:
        self.model = build_model()
        self.world = self.model.compile(d, contact_report=True)
        self.previous_activations = (0.0,) * MUSCLE_COUNT
        self.spring_forces = (0.0,) * MUSCLE_COUNT
        self.sensors = Sensors.empty()
        self.sensor_samples: list[Sensors] = []
        self.energy_j = 0.0

    def reset(self, state=None) -> None:
        self.world.reset()
        self.previous_activations = (0.0,) * MUSCLE_COUNT
        self.spring_forces = (0.0,) * MUSCLE_COUNT
        self.sensors = Sensors.empty()
        self.sensor_samples = []
        self.energy_j = 0.0
        if state is not None:
            pos, quat, vel, spin = state
            for i in range(len(pos) - 1):
                pose = physics.Pose(pos[i, 0].tolist(), quat[i, 0].tolist())
                self.world.set_rigid_state(physics.RigidBody(i), pose, vel[i, 0].tolist(), spin[i, 0].tolist())
            # Refresh joint readings after installing independent body poses.
            self.world.set_motor_commands([0.] * len(_MAX_FORCE))
            self.world.step(DT / SUBSTEPS)

    def rigid_state(self):
        """Snapshot a live single-lane world in differentiable rollout order."""
        view = self.world.pose_tensor.view
        poses = np.frombuffer(view.buffer.get_data(view.offset, view.byte_size), np.float32).reshape(-1, 1, 7)
        velocity = np.zeros_like(poses[..., :3])
        spin = np.zeros_like(velocity)
        for i in range(len(poses) - 1):
            v = self.world.rigid_velocity(physics.RigidBody(i))
            data = np.frombuffer(v.buffer.get_data(v.offset, v.byte_size), np.float32)
            velocity[i, 0], spin[i, 0] = data[:3], data[-3:]
        return poses[..., :3].copy(), poses[..., 3:].copy(), velocity, spin

    def joint_state(self) -> list[tuple[float, float]]:
        """Return (angle from rest, angular velocity) in motor order."""
        view = self.world.joint_tensor.view
        return list(iter_unpack("=2f", view.buffer.get_data(view.offset, view.byte_size)))

    @property
    def torso_position(self) -> list[float]:
        view = self.world.pose(physics.RigidBody(0))
        return np.frombuffer(view.buffer.get_data(view.offset, 12), np.float32).tolist()

    def step(self, activations: Sequence[float]) -> list[tuple[float, ...]]:
        """Advance one DT and return the applied forces for every substep."""
        if len(activations) != MUSCLE_COUNT:
            raise ValueError(f"Expected {MUSCLE_COUNT} muscle activations")
        inputs = [_unit(float(value)) for value in activations]
        samples = []
        speeds = []
        self.sensor_samples = []
        velocity = torso_velocity(self.world)
        for _ in range(SUBSTEPS):
            joints = self.joint_state()
            speeds.append([speed for _, speed in joints])
            commands, forces = _muscle_step(inputs, joints)
            self.world.set_motor_commands(commands)
            self.world.step(DT / SUBSTEPS)
            self.spring_forces = forces
            samples.append(forces)
            new_velocity = torso_velocity(self.world)
            acceleration = (new_velocity - velocity) / (DT / SUBSTEPS)
            velocity = new_velocity
            self.sensor_samples.append(read_sensors(self.world, acceleration, _LOWER, _FLOOR))
        self.previous_activations = tuple(inputs)
        self.sensors = Sensors.average(self.sensor_samples)
        pulls = np.asarray(samples)
        power = pair_power(np.asarray(inputs[::2]), np.asarray(inputs[1::2]),
                           pulls[:, ::2], pulls[:, 1::2], np.asarray(speeds), np.asarray(_MAX_FORCE))
        self.energy_j = float(power.sum() * (DT / SUBSTEPS))
        return samples


class SimpleWalker(WalkerSimulation):
    """A simulation with a live scene for the preview window."""

    def __init__(self, d: direct.Device, subpass: direct.Subpass | None = None) -> None:
        super().__init__(d)
        scene = pyscene.Scene()
        root, self._transforms = _build_scene(scene)
        lights = scene.add_parallel()
        lights.add(scene.add_light("Key", direction=[-0.8, 1, -1.1], intensity=2.8))
        lights.add(scene.add_light("Fill", direction=[0.7, -1, -0.5], intensity=1.6))
        self.renderer, self._lights, self._body = scene.create_drawables(d, [lights, root], subpass)

    @property
    def torso_position(self) -> list[float]:
        return self._transforms.torso.matrix[3][:3]

    def reset(self, state=None) -> None:
        super().reset(state)
        self._sync_transforms()

    def step(self, activations: Sequence[float]) -> list[tuple[float, ...]]:
        samples = super().step(activations)
        self._sync_transforms()
        return samples

    def _sync_transforms(self) -> None:
        view = self.world.pose_tensor.view
        x, y, z, qx, qy, qz, qw = _POSE.unpack(view.buffer.get_data(view.offset, _POSE.size))
        matrix = linalg.rotation_from_quaternion(linalg.Vec4f(qx, qy, qz, qw))
        matrix[3] = linalg.Vec4f(x, y, z, 1.0)
        self._transforms.torso.matrix = cast(list[list[float]], memoryview(matrix).tolist())

        joints = self.joint_state()
        for limb, (hip, _), (knee, _) in zip(self._transforms.limbs, joints[::2], joints[1::2], strict=True):
            limb.set_angles(hip, knee)

    def draw(self, dc: direct.DrawContext) -> None:
        self._lights.draw(dc)
        self._body.draw(dc)
