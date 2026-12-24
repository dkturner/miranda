"""Direct marker supervision from short windows of the rig's reference animations."""
from typing import NamedTuple

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from .course import LEVELS, NAMES
from .tasks import GRASP
from .transfer import REACH
from .marker_clips import animation_pose
from .marker_world import marker_observation
from .muscle import DT, INNER

WINDOW = 6  # control ticks, 100 ms


DEFAULT_ENERGY_WEIGHT = 4e-4  # m² per kW of mean muscle power


class WindowLoss(NamedTuple):
    marker_mse: torch.Tensor
    holding_j: torch.Tensor
    work_j: torch.Tensor

    @property
    def mean_power_kw(self):
        return (self.holding_j + self.work_j) / (1000 * WINDOW * DT)

    def objective(self, weight):
        return self.marker_mse + weight * self.mean_power_kw


def cross_matrix(v):
    """Matrix whose product with a vector is v cross that vector."""
    x, y, z = v.unbind(-1)
    zero = torch.zeros_like(x)
    return torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), -1).unflatten(-1, (3, 3))


def animation_variants(rig, skill):
    """Keep the original three clips and add repeatable, rig-limited variations."""
    for level in LEVELS:
        yield animation_pose(rig, skill, level)
    rng = np.random.default_rng(8011 + skill)
    lo, hi = np.asarray(rig.limits).T
    # Vary demand across the whole range and retime joints and root together.
    for i in range(21):
        q, root = animation_pose(rig, skill, (i + rng.random()) / 21)
        time = np.linspace(0, len(q)-1, round(len(q) / rng.uniform(.75, 1.25)))
        left = time.astype(int)
        right = np.minimum(left + 1, len(q)-1)
        fraction = (time - left)[:, None]
        q = q[left] + fraction * (q[right] - q[left])
        root = root[left] + fraction * (root[right] - root[left])
        phase = np.linspace(0, 1, len(q))
        # Keep the reaching hand on its authored path and the soles on the
        # terrain. Vary upper-body posture, arm swing and gaze independently.
        names = ["head", "neck01"]
        for side in (".L", ".R"):
            if side == ".L" and skill in (GRASP, REACH):
                continue
            names.extend(name + side for name in ("shoulder01", "upperarm01", "lowerarm01"))
        for name in names:
            wave = np.sin(2*np.pi*phase*rng.uniform(.4, 1.8) + rng.uniform(-np.pi, np.pi))
            amplitude = rng.uniform(.06, .24) * np.sin(np.pi*phase)**2
            q[:, rig.index(name)] += wave * amplitude
        yield q.clip(lo, hi), root


class MarkerWindows:
    def __init__(self, env):
        self.rig, self.pairs = env.rig, env.pairs
        rig = env.rig
        self.device = env.place
        def floats(values):
            return torch.as_tensor(np.asarray(values), dtype=torch.float32, device=env.place)
        def indices(values):
            return torch.as_tensor(values, dtype=torch.long, device=env.place)

        self.hinges = len(rig.joints)
        self.anchors, self.axes = floats(rig.anchors), floats(rig.axes)
        self.skew = cross_matrix(self.axes)
        self.skew2 = self.skew @ self.skew
        self.eye = torch.eye(3, device=env.place)
        self.pelvis = floats(rig.centers[0])
        self.bind_rot = floats(Rotation.from_quat(rig.quats[:rig.human]).as_matrix())
        self.mass = floats(rig.masses[:rig.human])
        self.inertia = floats(rig.inertias[:rig.human])
        self.com = floats(rig.centers[:rig.human]) + (self.bind_rot @ floats(rig.com[:rig.human]).unsqueeze(-1)).squeeze(-1)
        self.sites = indices(env.sites.bodies)
        self.points = floats(env.sites.bind)
        self.soles = indices(rig.soles.flatten())
        self.feet = indices([env.sites.names.index("foot" + side) for side in (".L", ".R")])
        sole_ids = rig.soles.flatten()
        bottom = np.zeros((len(sole_ids), 3))
        bottom[:, 2] = -np.asarray(rig.sizes)[sole_ids, 2] / 2
        self.sole_points = floats(np.asarray(rig.centers)[sole_ids] +
                                  Rotation.from_quat(np.asarray(rig.quats)[sole_ids]).apply(bottom))
        parents = [0] * rig.human
        joint_for_body = [0] * rig.human
        descendants = np.zeros((rig.human, self.hinges))
        for i, (_, parent, child) in enumerate(rig.joints):
            parents[child], joint_for_body[child] = parent, i + 1
            descendants[child] = descendants[parent]
            descendants[child, i] = 1.
        self.influence = floats(descendants)
        self.parents = indices([p for _, p, _ in rig.joints])
        self.joint_for_body = indices(joint_for_body)
        self.ancestors = []
        ancestor = np.asarray(parents)
        while np.any(ancestor):
            self.ancestors.append(indices(ancestor))
            ancestor = ancestor[ancestor]

        poses, markers = [], []
        for skill in range(len(NAMES)):
            for q, root in animation_variants(rig, skill):
                poses.append(np.concatenate((root, q), axis=1))
                markers.append(env.sites.forward(rig, q, root))
        lengths = [len(p)-1 for p in poses]
        def padded(rows):
            longest = max(map(len, rows))
            return floats(np.stack([np.pad(row, [(0, longest-len(row))] + [(0, 0)]*(row.ndim-1),
                                           mode="edge") for row in rows]))
        self.poses, self.markers = padded(poses), padded(markers)
        self.variants = len(poses) // len(NAMES)
        # Hold out whole 16-frame segments. No label in a validation window
        # occurs in a training window of the same animation.
        self.starts = {}
        for validation in (False, True):
            by_clip = []
            for clip, last in enumerate(lengths):
                frame = np.arange(last - WINDOW + 1)
                segment = frame // 16
                valid = (frame + WINDOW) // 16 == segment
                by_clip.append(frame[valid & (((segment + clip) % 5 == 0) == validation)])
            counts = [len(frames) for frames in by_clip]
            packed = np.stack([np.pad(f, (0, max(counts) - len(f))) for f in by_clip])
            self.starts[validation] = indices(packed), indices(counts)
        self.ticks = indices(list(range(WINDOW + 1)))

    def sample(self, batch, seed, *, validation=False):
        generator = torch.Generator(device=self.device).manual_seed(seed)
        # Uniform over skill and difficulty, then uniform over valid start frames.
        frames, counts = self.starts[validation]
        families = torch.arange(batch, device=self.device) % len(NAMES)
        families = (families + seed) % len(NAMES)
        variants = torch.randint(self.variants, (batch,), device=self.device, generator=generator)
        clips = families * self.variants + variants
        draw = torch.rand(batch, device=self.device, generator=generator)
        starts = frames[clips, (draw * counts[clips]).long()]
        pose = self.poses[clips, starts]
        previous = self.poses[clips, (starts - 1).clamp_min(0)]
        velocity = (pose - previous) / DT
        targets = self.markers[clips[:, None], starts[:, None] + self.ticks]
        # The animation specifies no activation state. Include relaxed resets
        # and already-loaded muscle pairs at the exact same starting poses.
        load = torch.rand(batch, 1, 1, device=self.device, generator=generator) * .85
        load[::8] = 0.
        return pose, velocity, targets, load

    def frames(self, q):
        """Accumulate hinge transforms in bind coordinates by tree doubling."""
        angle = q[..., None, None]
        rotation = self.eye + angle.sin() * self.skew + (1 - angle.cos()) * self.skew2
        shift = self.anchors - (rotation @ self.anchors[..., None]).squeeze(-1)
        rotation = torch.cat((self.eye.expand(len(q), 1, 3, 3), rotation), 1)[:, self.joint_for_body]
        shift = torch.cat((torch.zeros_like(shift[:, :1]), shift), 1)[:, self.joint_for_body]
        for ancestor in self.ancestors:
            parent = rotation[:, ancestor]
            shift = (parent @ shift.unsqueeze(-1)).squeeze(-1) + shift[:, ancestor]
            rotation = parent @ rotation
        return rotation, shift

    def geometry(self, q, targets):
        """Local articulated dynamics, with stance contacts fixed over this short window."""
        rot, shift = self.frames(q)
        parent = rot[:, self.parents]
        axes = (parent @ self.axes[..., None]).squeeze(-1)
        pivots = (parent @ self.anchors[..., None]).squeeze(-1) + shift[:, self.parents]

        def jacobian(points, body_mask):
            delta = points[:, :, None] - pivots[:, None]
            hinges = torch.linalg.cross(axes[:, None], delta) * body_mask[None, :, :, None]
            base = self.eye.expand(*points.shape[:2], 3, 3)
            return torch.cat((base, -cross_matrix(points - self.pelvis), hinges.transpose(-1, -2)), -1)

        com = (rot @ self.com[..., None]).squeeze(-1) + shift
        linear = jacobian(com, self.influence)
        identity = self.eye.expand(*com.shape[:2], 3, 3)
        angular = torch.cat((torch.zeros_like(identity), identity,
                             (axes[:, None] * self.influence[None, :, :, None]).transpose(-1, -2)), -1)
        inertial_frame = rot @ self.bind_rot
        angular = inertial_frame.transpose(-1, -2) @ angular
        def gram(jac, weight):
            flat = jac.flatten(1, 2)
            return flat.transpose(1, 2) @ (weight * jac).flatten(1, 2)
        mass = gram(linear, self.mass[None, :, None, None]) + gram(angular, self.inertia[None, :, :, None])
        gravity = -9.81 * (linear[:, :, 2] * self.mass[None, :, None]).sum(1)
        sole = (rot[:, self.soles] @ self.sole_points[..., None]).squeeze(-1) + shift[:, self.soles]
        contact = jacobian(sole, self.influence[self.soles])
        # Infer planted feet from the current and first commanded marker only.
        speed = (targets[:, 1, self.feet] - targets[:, 0, self.feet]).norm(dim=-1) / DT
        support = (1 - speed / .30).clamp(0, 1)
        support = support.repeat_interleave(len(self.soles) // 2, dim=1)
        # Implicitly damp support-point motion. Rotor inertia bounds acceleration
        # of the very light auxiliary hinge frames in the reduced dynamics.
        rotor = torch.cat((mass.new_full((6,), .01), self.pairs.capacity / 180))
        mass = mass + torch.diag(rotor)
        damping = gram(contact, support[:, :, None, None] * 1750.) + torch.diag(rotor * 5.)
        factor = torch.linalg.cholesky(mass + DT * damping)
        response = torch.cholesky_inverse(factor)
        contacts = torch.zeros_like(com)
        contacts[:, self.soles, 2] = 9.81 * self.mass.sum() * support / support.sum(1, keepdim=True).clamp_min(1.)
        return response @ mass, response * DT, gravity, contacts

    def rollout(self, actor, batch):
        pose, velocity, targets, initial_load = batch
        root, q = pose.split((3, self.hinges), dim=1)
        root_speed, qd = velocity.split((3, self.hinges), dim=1)
        propagate, impulse, gravity, contacts = self.geometry(q, targets)
        zero = torch.zeros_like(root)
        v = torch.cat((root_speed, zero, qd), 1)
        base = self.eye.expand(len(q), 3, 3)
        down = zero.clone()
        down[:, 2] = -1.
        pairs = self.pairs
        reference = q
        # Animation contains joint poses, not a muscle recording. Initialise a
        # symmetric pair from its sampled level of initial muscle loading.
        active = initial_load.expand(*q.shape, 2)
        _, _, pull = pairs.contraction(reference, active, q, qd)

        predicted = []
        holding_j = q.new_zeros(len(q))
        work_j = torch.zeros_like(holding_j)
        for tick in range(WINDOW + 1):
            rot, shift = self.frames(q)
            sites = (rot[:, self.sites] @ self.points[..., None]).squeeze(-1) + shift[:, self.sites]
            actual = (base[:, None] @ (sites - self.pelvis).unsqueeze(-1)).squeeze(-1) + self.pelvis + root[:, None]
            if tick:
                predicted.append(actual)
            if tick == WINDOW:
                break
            local = (base @ self.bind_rot[0]).transpose(1, 2)
            vectors = (local @ torch.stack((down, v[:, :3], v[:, 3:6]), 2)).unbind(2)
            obs = marker_observation(*vectors, q, v[:, 6:], reference, active, pull,
                                     contacts @ local.transpose(1, 2),
                                     (targets[:, tick + 1] - actual) @ local.transpose(1, 2))
            raw = actor(obs)
            reference, excitation = pairs.targets(reference, raw, 0.)
            # Use the same excitation filter and force law as the live muscles.
            torque = 0.
            absolute_torque = 0.
            for _ in range(INNER):
                active = torch.lerp(active, excitation, pairs.alpha)
                command, watts, pull = pairs.contraction(reference, active, q, v[:, 6:])
                joint_torque = command * pairs.capacity
                torque = torque + joint_torque / INNER
                absolute_torque = absolute_torque + joint_torque.abs() / INNER
                holding_j = holding_j + watts.sum(1) * (DT / INNER)
            effort = torch.cat((torch.zeros_like(v[:, :6]), torque), 1) + gravity
            v = (propagate @ v.unsqueeze(-1) + impulse @ effort.unsqueeze(-1)).squeeze(-1)
            root = root + DT * v[:, :3]
            # Cayley rotation update keeps the floating base orthonormal at rest and in motion.
            turn = DT * v[:, 3:6]
            skew = cross_matrix(turn)
            denominator = 1 + .25 * turn.square().sum(1)[:, None, None]
            base = (self.eye + (skew + .5 * (skew @ skew)) / denominator) @ base
            next_q = (q + DT * v[:, 6:]).clamp(pairs.lo, pairs.hi)
            # The reduced solver advances the joint once per control tick.
            work_j = work_j + (absolute_torque * (next_q - q).abs()).sum(1)
            q = next_q
        return torch.stack(predicted, 1), holding_j, work_j

    def predict(self, actor, batch):
        positions, _, _ = self.rollout(actor, batch)
        return positions

    def terms(self, actor, batch):
        positions, holding_j, work_j = self.rollout(actor, batch)
        residual = positions - batch[2][:, 1:]
        return WindowLoss(residual.square().sum(-1).mean(), holding_j.mean(), work_j.mean())

    def loss(self, actor, batch, energy_weight=DEFAULT_ENERGY_WEIGHT):
        return self.terms(actor, batch).objective(energy_weight)
