"""Direct marker supervision from short windows of the rig's reference animations."""
from typing import NamedTuple

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from .course import LEVELS, NAMES
from .gait import _smooth
from .tasks import GRASP, STAND, WALK
from .transfer import REACH
from .marker_clips import (animation_pose, grip_apertures, settled_ticks, target_motion,
                           LOOKAHEAD_TICKS, STAND_LOWER_SECONDS, TREADS)
from .rig import FLOOR
from .marker_world import marker_observation
from .muscle import DT, INNER

WINDOW = 18  # 300 ms of closed-loop feedback
# The last actor call is at WINDOW-1. Include its actual future targets.
TARGET_FRAMES = WINDOW + max(LOOKAHEAD_TICKS)


DEFAULT_ENERGY_WEIGHT = 4e-4  # m² per kW of mean muscle power


class WindowLoss(NamedTuple):
    marker_mse: torch.Tensor
    holding_j: torch.Tensor
    work_j: torch.Tensor
    settled_j: torch.Tensor

    @property
    def mean_power_kw(self):
        return (self.holding_j + self.work_j) / (1000 * WINDOW * DT)

    @property
    def penalized_power_kw(self):
        return self.settled_j / (1000 * WINDOW * DT)

    def objective(self, weight):
        return self.marker_mse + weight * self.penalized_power_kw


class InitialState(NamedTuple):
    base: torch.Tensor  # rotation from bind-world axes into the live world
    omega: torch.Tensor
    reference: torch.Tensor
    activation: torch.Tensor
    pull: torch.Tensor
    contacts: torch.Tensor  # measured or synthetic at the initial tick
    stairs: torch.Tensor
    marker_offset: torch.Tensor  # measured FK discrepancy in each marker's bind frame


def quaternion_matrix(q):
    xyz, w = q[..., :3], q[..., 3:]
    skew = cross_matrix(xyz)
    return torch.eye(3, device=q.device) + 2 * (w[..., None] * skew + skew @ skew)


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
        level = (i + rng.random()) / 21
        q, root = animation_pose(rig, skill, level, balance=False)
        tempo = rng.uniform(.75, 1.25)
        if skill == WALK:
            # The hardest walk is already at full cadence. Speeding it up
            # further can unload the feet and turn a walk into a flight phase.
            tempo = min(tempo, 1. + .25 * (1. - level))
        time = np.linspace(0, len(q)-1, round(len(q) / tempo))
        left = time.astype(int)
        right = np.minimum(left + 1, len(q)-1)
        fraction = (time - left)[:, None]
        q = q[left] + fraction * (q[right] - q[left])
        root = root[left] + fraction * (root[right] - root[left])
        phase = np.linspace(0, 1, len(q))
        # Keep standing arms relaxed and the reaching hand on its authored path.
        names = ["head", "neck01"]
        for side in (".L", ".R"):
            if skill == STAND or (side == ".L" and skill in (GRASP, REACH)):
                continue
            names.extend(name + side for name in ("shoulder01", "upperarm01", "lowerarm01"))
        for name in names:
            if skill == STAND:
                # A continuously wandering gaze would prevent the entire
                # target pose from ever entering its resting phase.
                q[:, rig.index(name)] += rng.uniform(-.24, .24) * _smooth(time * DT / STAND_LOWER_SECONDS)
                continue
            wave = np.sin(2*np.pi*phase*rng.uniform(.4, 1.8) + rng.uniform(-np.pi, np.pi))
            amplitude = rng.uniform(.06, .24) * np.sin(np.pi*phase)**2
            q[:, rig.index(name)] += wave * amplitude
        q = q.clip(lo, hi)
        if skill == WALK:
            from .walking_support import balance_walk, walking_clock

            q, root = balance_walk(rig, q, root, walking_clock(time * DT, level), level)
        yield q, root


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
        self.lookahead_sites = env.sites.lookahead_sites
        self.points = floats(env.sites.bind)
        self.soles = indices(rig.soles.flatten())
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
        # Reserve a contiguous part of each clip, long enough for the new horizon.
        # Alternate its location so both sets contain starts, landings and finishes.
        self.starts = {}
        for validation in (False, True):
            by_clip = []
            for clip, last in enumerate(lengths):
                frame = np.arange(last - WINDOW + 1)
                held = max(TARGET_FRAMES, round((last + 1) / 4))
                if clip % 2:
                    valid = frame >= last + 1 - held if validation else frame + TARGET_FRAMES <= last + 1 - held
                else:
                    valid = frame + TARGET_FRAMES <= held if validation else frame >= held
                by_clip.append(frame[valid])
            counts = [len(frames) for frames in by_clip]
            packed = np.stack([np.pad(f, (0, max(counts) - len(f))) for f in by_clip])
            self.starts[validation] = indices(packed), indices(counts)
        self.ticks = indices(list(range(TARGET_FRAMES)))
        self.clip_lengths = indices(lengths)
        self.lookahead_ticks = indices((1, *LOOKAHEAD_TICKS))
        self.leg = indices([i for i, (name, _, _) in enumerate(rig.joints)
                            if any(token in name for token in ("leg", "hip", "ankle", "foot", "toe"))])
        self.rate_residual = None
        self.rotor_scale = 1.
        self.contact_damping = 1750.
        self.live = {}
        self.policy_starts = None
        if hasattr(env, "solver"):
            self.ground_in_hotfish(env, seed=4193)

    def physical_window(self, env):
        """Capture a live controller input and its complete requested marker path."""
        base = quaternion_matrix(env.poses[:, 0, 3:]) @ self.bind_rot[0].T
        root = env.poses[:, 0, :3] - self.pelvis - env.clip_shift
        q, qd = env.joint.unbind(-1)
        target = torch.stack([env.targets(env.task.age + t) - env.clip_shift[:, None]
                              for t in range(TARGET_FRAMES)], 1)
        # Constraint compliance shifts achieved markers away from ideal hinge
        # FK. Anchor their positions to actual rigid bodies at the sampled tick.
        rot, shift = self.frames(q)
        measured = env.positions() - env.clip_shift[:, None]
        relative = measured - (self.pelvis + root)[:, None]
        bind = (base.transpose(1, 2)[:, None] @ relative.unsqueeze(-1)).squeeze(-1)
        bind = bind + self.pelvis - shift[:, self.sites]
        offset = (rot[:, self.sites].transpose(-1, -2) @ bind.unsqueeze(-1)).squeeze(-1) - self.points
        state = InitialState(base, env.ang, env.pairs.reference, env.pairs.active, env.pairs.pull,
                             env.force[:, :env.rig.human, :3], env.command_skill == NAMES.index("stairs"),
                             offset)
        return torch.cat((root, q), 1), torch.cat((env.vel[:, 0], qd), 1), target, state

    @staticmethod
    def take_rows(window, indices):
        # Advanced indexing snapshots mutable simulator tensors.
        pose, velocity, targets, state = window
        return pose[indices], velocity[indices], targets[indices], InitialState(*(x[indices] for x in state))

    @staticmethod
    def archive(records):
        fields = (torch.cat([record[k] for record in records]) for k in range(3))
        state = InitialState(*(torch.cat(col) for col in zip(*(record[3] for record in records), strict=True)))
        return (*fields, state)

    @torch.no_grad()
    def refresh_policy_starts(self, env, actor, seed, gain):
        """Replace training-only recovery starts with trajectories from the current policy."""
        from .physical_validation import scale_commands
        previous_rng, previous_torch = env.rng, env.noise_rng
        lanes = np.arange(env.n)
        records = []
        released = torch.zeros((), device=self.device)
        channels = torch.zeros_like(released)
        try:
            # A separate screen selects the gain. Include the raw network's
            # saturated commands and the gain-adjusted trajectories that can
            # reach later animation phases. Each reset uses an independent seed.
            for group in range(int(np.ceil(len(NAMES) / env.n))):
                sequence = np.arange(env.n) + group * env.n
                skill = sequence % len(NAMES)
                level = np.asarray(LEVELS)[(sequence // len(NAMES) + seed) % len(LEVELS)]
                gains = np.where((sequence // len(NAMES) + skill + seed//128) % 2, gain, 1.)
                scale = env.origin.new_tensor(gains)[:, None]
                env.seed(seed + group)
                env.reset(lanes, skill, level)
                live = torch.ones(env.n, device=self.device, dtype=torch.bool)
                for tick in range(120):
                    if tick % 3 == 0:
                        use = live & (env.task.age + WINDOW <= env.task.horizon)
                        if use.any():
                            records.append(self.take_rows(self.physical_window(env), use))
                    raw = scale_commands(actor(env.observe()), scale)
                    common = raw[:, 2*self.hinges:]
                    released += ((common <= -1.) & live[:, None]).sum()
                    channels += live.sum() * self.hinges
                    _, failed, done, _ = env.step(raw)
                    ended = failed | done
                    live &= ~ended
                    if not live.any():
                        break
                    restart = ended.nonzero().flatten().cpu().numpy()
                    if len(restart):
                        env.reset(restart, np.zeros(len(restart), int), np.zeros(len(restart)))
        finally:
            env.rng, env.noise_rng = previous_rng, previous_torch
        self.policy_starts = self.archive(records)
        return dict(policy_starts=len(self.policy_starts[0]), policy_released_fraction=float(released/channels))

    @torch.no_grad()
    def ground_in_hotfish(self, env, seed):
        """Measure plant response and archive states for launch & recovery training.

        Keep identification and its independent check on separate disturbance
        seeds. Even a one-lane trainer visits each skill across the probes.
        """
        examples = {}
        transitions = {}
        lanes = np.arange(env.n)
        previous_rng, previous_torch = env.rng, env.noise_rng
        try:
            for validation in (False, True):
                records, steps = [], []
                for run in range(max(2, int(np.ceil(len(NAMES) / env.n)))):
                    probe_seed = seed + 12037 + 5423*validation + run
                    env.seed(probe_seed)
                    gen = torch.Generator(device=self.device).manual_seed(probe_seed)
                    release_probe = torch.as_tensor((lanes + run) % 3 == 0, device=self.device)
                    skills = (lanes + run * env.n) % len(NAMES)
                    levels = np.asarray(LEVELS)[(lanes // len(NAMES) + run) % len(LEVELS)]
                    env.reset(lanes, skills, levels)
                    live = torch.ones(env.n, device=self.device, dtype=torch.bool)
                    for tick in range(48):
                        if tick % 4 == 0:
                            amplitude = (.04, .14, .32, .08)[(tick//4 + run) % 4]
                            raw = amplitude * torch.randn((env.n, env.actions), device=self.device, generator=gen)
                            # Gaussian .32 pulses almost never fully release
                            # the muscle pair. Cover unloading and reloading
                            # independently of the policy used for supervision.
                            if 12 <= tick < 28:
                                raw[release_probe, 2*self.hinges:] = -1.
                        capture = tick % 3 == 0
                        if capture:
                            window = self.physical_window(env)
                            pose, velocity, _, state = window
                            records.append(self.take_rows(window, live))
                            v0 = torch.cat((velocity[:, :3], state.omega, velocity[:, 3:]), 1)
                        _, failed, done, _ = env.step(raw)
                        if capture:
                            valid = live & ~failed
                            if valid.any():
                                v1 = torch.cat((env.vel[:,0], env.ang, env.joint[:,:,1]), 1)
                                steps.append(tuple(x[valid] for x in (pose, state.base, state.stairs, v0,
                                                                      env.last_torque, v1)))
                        live &= ~(failed | done)
                        if not live.any():
                            break
                examples[validation] = self.archive(records)
                transitions[validation] = tuple(torch.cat(items) for items in zip(*steps, strict=True))
        finally:
            env.rng, env.noise_rng = previous_rng, previous_torch
        self.live = examples

        def rates(rows):
            # Deterministic spread across ticks and lanes, limiting peak memory.
            index = torch.linspace(0, len(rows[0])-1, min(768,len(rows[0])), device=self.device).long()
            pose, base, stairs, v0, torque, v1 = (x[index] for x in rows)
            geometry = self.geometry(pose[:,3:], pose[:,:3], base, stairs)
            predicted, _ = self.step_dynamics(v0, torque, geometry)
            return v0, torque, predicted, v1

        def rms(predicted, actual):
            return float((predicted[:, 6 + self.leg] - actual[:, 6 + self.leg]).square().mean().sqrt())

        original = (self.rotor_scale, self.contact_damping)
        baseline = rms(*rates(transitions[True])[2:])
        scores = []
        for rotor in (.025, .1, .35, 1.):
            for damping in (350., 1000., 1750.):
                self.rotor_scale, self.contact_damping = rotor, damping
                scores.append((rms(*rates(transitions[False])[2:]), rotor, damping))
        _, self.rotor_scale, self.contact_damping = min(scores)
        if not rms(*rates(transitions[True])[2:]) <= baseline:
            self.rotor_scale, self.contact_damping = original

        # Effective joint damping and motor response depend on inertia omitted
        # by the reduction. Regress the measured velocity impulse on pre-step
        # rate, predicted impulse and motor torque; all vanish at unforced rest.
        v0, torque, predicted, actual = rates(transitions[False])
        x = self.rate_features(v0, torque, predicted).transpose(0,1)
        y = (actual - predicted)[:,6+self.leg].T
        xx = x.transpose(1,2) @ x
        penalty = torch.diag_embed(xx.diagonal(dim1=1,dim2=2)*.15 + 1.)
        self.rate_residual = torch.linalg.solve(xx+penalty, x.transpose(1,2) @ y[...,None]).squeeze(-1)
        v0, torque, predicted, actual = rates(transitions[True])
        heldout = rms(self.sensed_rates(v0, torque, predicted), actual)
        if not np.isfinite(heldout) or heldout > rms(predicted, actual):
            self.rate_residual = None
            heldout = rms(predicted, actual)
        print(f"Hotfish leg-rate check {baseline:.3f} -> {heldout:.3f} rad/s RMS; "
              f"rotor scale {self.rotor_scale:g}, contact damping {self.contact_damping:g} Ns/m; "
              f"{len(self.live[False][0])} training and {len(self.live[True][0])} held-out physical states.",
              flush=True)

    def rate_features(self, v, torque, prediction):
        return torch.stack((v[:,6+self.leg], (prediction-v)[:,6+self.leg],
                            torque[:,self.leg] / self.pairs.capacity[self.leg]), dim=-1)

    def sensed_rates(self, v, torque, prediction):
        if self.rate_residual is None:
            return prediction
        # Limit extrapolation beyond the short calibration pulses.
        dv = (self.rate_features(v, torque, prediction) * self.rate_residual).sum(-1).clamp(-8.,8.)
        sensed = prediction.clone()
        sensed[:, 6 + self.leg] += dv
        return sensed

    def sample(self, batch, seed, *, validation=False, reference_level=None):
        gen = torch.Generator(device=self.device).manual_seed(seed)
        frames, counts = self.starts[validation]
        families = (torch.arange(batch, device=self.device) + seed) % len(NAMES)
        variants = torch.randint(self.variants, (batch,), device=self.device, generator=gen)
        if reference_level is not None:
            # Keep one complete set of current commands alongside varied clips.
            # The joint trainer adds live samples separately, without replacing
            # any of the balanced reference windows.
            variants[:len(NAMES)] = LEVELS.index(reference_level)
        clips = families * self.variants + variants
        draw = torch.rand(batch, device=self.device, generator=gen)
        starts = frames[clips, (draw * counts[clips]).long()]
        ticks = torch.minimum(starts[:, None] + self.ticks, self.clip_lengths[clips, None])
        targets = self.markers[clips[:, None], ticks]
        order = torch.randperm(batch, device=self.device, generator=gen)
        # Include delayed postures, rest starts, and undisturbed continuation.
        lagged, rest = order[:batch//4], order[batch//4:batch//2]
        initial = starts.clone()
        initial[lagged] = (starts[lagged] - torch.randint(3, WINDOW+1, (len(lagged),), device=self.device,
                                                       generator=gen)).clamp_min(0)
        pose = self.poses[clips, initial].clone()
        velocity = (pose - self.poses[clips, (initial-1).clamp_min(0)]) / DT
        velocity[rest] = 0.
        # Angular displacement and lateral root error expose the controller to
        # off-reference feedback, including load transfer to the opposite leg.
        perturb = torch.randn((len(rest), self.hinges), device=self.device, generator=gen)
        pose[rest, 3:] = (pose[rest, 3:] + .04 * perturb).clamp(self.pairs.lo, self.pairs.hi)
        pose[rest, 0] += .035 * torch.randn(len(rest), device=self.device, generator=gen)
        q = pose[:, 3:]
        active = torch.rand(batch, 1, 1, device=self.device, generator=gen).expand(-1,self.hinges,2).clone() * .85
        active[rest] = 0.
        _, _, pull = self.pairs.contraction(q, active, q, velocity[:,3:])
        state = InitialState(self.eye.expand(batch,-1,-1).clone(), torch.zeros_like(pose[:,:3]),
                             q.clone(), active, pull, q.new_zeros((batch,self.rig.human,3)),
                             families == NAMES.index("stairs"), torch.zeros_like(targets[:, 0]))
        # Physical starts carry actual load distribution, pelvis motion,
        # motor activation and velocity, including pre-fall recovery states.
        if reference_level is None and validation in self.live:
            archives = [(self.live[validation], order[batch//2:3*batch//4])]
            if not validation and self.policy_starts is not None:
                archives = [(self.live[False], order[batch//2:5*batch//8]),
                            (self.policy_starts, order[5*batch//8:7*batch//8])]
            for archive, lanes in archives:
                index = torch.randint(len(archive[0]), (len(lanes),), device=self.device, generator=gen)
                pose[lanes], velocity[lanes], targets[lanes], sampled = self.take_rows(archive, index)
                for dest, src in zip(state, sampled, strict=True):
                    dest[lanes] = src
        return pose, velocity, targets, state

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

    def geometry(self, q, root, base, stairs):
        """Linearised articulated dynamics about the current achieved pose."""
        rot, shift = self.frames(q)
        shift = (base[:,None] @ (shift - self.pelvis)[..., None]).squeeze(-1) + self.pelvis
        rot = base[:,None] @ rot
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
        # Ground engagement uses the achieved sole position. A moving target
        # cannot pin a foot in midair. The same tread geometry is used in PPO.
        world = sole + root[:,None]
        floor = torch.full_like(world[:,:,2], FLOOR)
        for front, depth, height in TREADS:
            on_tread = stairs[:,None] & (-world[:,:,1] >= front) & (-world[:,:,1] <= front+depth)
            floor = torch.where(on_tread, FLOOR + height, floor)
        gap = world[:,:,2] - floor
        support = (1 - (gap - .002) / .016).clamp(0,1)
        rotor = self.pairs.capacity / 180
        rotor = rotor.clone()
        rotor[self.leg] *= self.rotor_scale
        rotor = torch.cat((mass.new_full((6,), .01), rotor))
        mass = mass + torch.diag(rotor)
        friction = self.contact_damping * support
        damping = gram(contact, friction[:,:,None,None]) + torch.diag(rotor * 5.)
        spring = (-gap).clamp(0,.025) * 15000.
        gravity = gravity + (spring[...,None] * contact[:,:,2]).sum(1)
        response = torch.cholesky_inverse(torch.linalg.cholesky(mass + DT * damping))
        return response @ mass, response * DT, gravity, contact, friction, spring

    def step_dynamics(self, v, torque, geometry):
        propagate, impulse, gravity, contact, friction, spring = geometry
        effort = torch.cat((torch.zeros_like(v[:, :6]), torque), 1) + gravity
        prediction = (propagate @ v.unsqueeze(-1) + impulse @ effort.unsqueeze(-1)).squeeze(-1)
        sole_velocity = (contact @ prediction[:,None,:,None]).squeeze(-1)
        raw = -friction[...,None] * sole_velocity
        raw = torch.cat((raw[...,:2], raw[...,2:] + spring[...,None]), dim=-1)
        normal = raw[...,2:].clamp_min(0.)
        xy = raw[...,:2]
        xy = xy * (.9 * normal / xy.norm(dim=-1,keepdim=True).clamp_min(.01)).clamp_max(1.)
        forces = torch.cat((xy, normal), dim=-1)
        # Respect unilateral support and sliding friction in the plant as well
        # as in the sensor returned at the next control tick.
        correction = (contact.transpose(-1,-2) @ (forces - raw).unsqueeze(-1)).sum(1)
        prediction = prediction + (impulse @ correction).squeeze(-1)
        return prediction, forces

    def rollout(self, actor, batch):
        pose, velocity, targets, state = batch
        root, q = pose.split((3, self.hinges), dim=1)
        root_speed, qd = velocity.split((3, self.hinges), dim=1)
        v = torch.cat((root_speed, state.omega, qd), 1)
        # Hotfish reports the final substep rate. Impact and hinge constraint
        # impulses can make it very different from the tick-averaged motion.
        # Apply the measured correction to the sensor and muscle feedback only.
        sensed_qd = qd
        base = state.base
        down = torch.zeros_like(root)
        down[:,2] = -1.
        pairs = self.pairs
        reference, active, pull, contacts = state.reference, state.activation, state.pull, state.contacts
        predicted = []
        holding, work = [], []
        preview_targets = targets[:, :, self.lookahead_sites, :]
        for tick in range(WINDOW + 1):
            rot, shift = self.frames(q)
            sites = (rot[:, self.sites] @ (self.points + state.marker_offset).unsqueeze(-1)).squeeze(-1) + shift[:, self.sites]
            actual = (base[:, None] @ (sites - self.pelvis).unsqueeze(-1)).squeeze(-1) + self.pelvis + root[:, None]
            if tick:
                predicted.append(actual)
            if tick == WINDOW:
                break
            if tick % 3 == 0:
                geometry = self.geometry(q, root, base, state.stairs)
            local = (base @ self.bind_rot[0]).transpose(1, 2)
            vectors = (local @ torch.stack((down, v[:, :3], v[:, 3:6]), 2)).unbind(2)
            motion = target_motion(preview_targets[:, tick + self.lookahead_ticks])
            obs = marker_observation(*vectors, q, sensed_qd, reference, active, pull,
                                     contacts @ local.transpose(1, 2),
                                     (targets[:, tick + 1] - actual) @ local.transpose(1, 2),
                                     grip_apertures(targets[:, tick + 1]) - grip_apertures(actual),
                                     motion @ local.transpose(1, 2))
            raw = actor(obs)
            reference, excitation = pairs.targets(reference, raw, 0.)
            # Use the same excitation filter and force law as the live muscles.
            torque = 0.
            mean_pull = 0.
            holding_j = 0.
            for _ in range(INNER):
                active = torch.lerp(active, excitation, pairs.alpha)
                command, watts, pull = pairs.contraction(reference, active, q, sensed_qd)
                joint_torque = command * pairs.capacity
                torque = torque + joint_torque / INNER
                mean_pull = mean_pull + pull / INNER
                holding_j = holding_j + watts.sum(1) * (DT / INNER)
            predicted_rate, forces = self.step_dynamics(v, torque, geometry)
            sensed_qd = self.sensed_rates(v, torque, predicted_rate)[:, 6:]
            v = predicted_rate
            contacts = torch.zeros_like(contacts)
            contacts[:,self.soles] = forces
            root = root + DT * v[:, :3]
            # Cayley rotation update keeps the floating base orthonormal at rest and in motion.
            turn = DT * v[:, 3:6]
            skew = cross_matrix(turn)
            denominator = 1 + .25 * turn.square().sum(1)[:, None, None]
            base = (self.eye + (skew + .5 * (skew @ skew)) / denominator) @ base
            next_q = (q + DT * v[:, 6:]).clamp(pairs.lo, pairs.hi)
            # The reduced solver advances the joint once per control tick.
            holding.append(holding_j)
            work.append(pairs.active_work(mean_pull, next_q - q).sum(1))
            v = torch.cat((v[:,:6], torch.where((next_q <= pairs.lo) | (next_q >= pairs.hi), 0., v[:,6:])), 1)
            q = next_q
        return torch.stack(predicted, 1), torch.stack(holding, 1), torch.stack(work, 1)

    def predict(self, actor, batch):
        positions, _, _ = self.rollout(actor, batch)
        return positions

    def terms(self, actor, batch):
        positions, holding_j, work_j = self.rollout(actor, batch)
        labels = batch[2][:, 1:WINDOW + 1]
        residual = positions - labels
        grip_error = grip_apertures(positions) - grip_apertures(labels)
        # Treat each hand opening as a further tracked Cartesian distance.
        distances = torch.cat((residual.square().sum(-1), grip_error.square()), dim=-1)
        settled = settled_ticks(batch[2])[:, :WINDOW]
        charged = torch.where(settled, holding_j + work_j, 0.)
        return WindowLoss(distances.mean(), holding_j.sum(1).mean(), work_j.sum(1).mean(),
                          charged.sum(1).mean())

    def loss(self, actor, batch, energy_weight=DEFAULT_ENERGY_WEIGHT):
        return self.terms(actor, batch).objective(energy_weight)


class TrajectoryTeacher:
    """Supervise every command and recovery from the current Hotfish rollout."""
    def __init__(self, windows, seed, energy_weight):
        self.windows = windows
        self.seed = seed
        self.energy_weight = energy_weight

    def begin(self, update, level):
        self.draw = self.seed + update * 1009
        self.level = level
        self.records = []
        self.errors = []

    @torch.no_grad()
    def capture(self, env):
        # Snapshot before the action. Dropping near-deadline starts prevents
        # the reduced solver from rehearsing fictitious post-episode holds.
        valid = env.task.age + WINDOW <= env.task.horizon
        if valid.any():
            self.records.append(self.windows.take_rows(self.windows.physical_window(env), valid))

    def loss(self, actor):
        w = self.windows
        seed = self.draw + len(self.errors)
        batch = w.sample(4 * len(NAMES), seed, reference_level=self.level)
        if self.records:
            if len(self.records) > 1:
                self.records = [w.archive(self.records)]
            live = self.records[0]
            gen = torch.Generator(device=w.device).manual_seed(seed + 17011)
            indices = torch.randperm(len(live[0]), generator=gen, device=w.device)[:len(batch[0])]
            batch = w.archive([batch, w.take_rows(live, indices)])
        terms = w.terms(actor, batch)
        self.errors.append(terms.marker_mse.detach())
        return terms.objective(self.energy_weight)

    @torch.no_grad()
    def metrics(self, actor):
        if not self.errors:
            return {}
        # Use the same reference windows after each update so the plot is
        # independent of the changing mix of live recovery states.
        check = self.windows.sample(8 * len(NAMES), self.seed + 51991,
                                    validation=True, reference_level=self.level)
        return dict(trajectory_rmse_m=float(torch.stack(self.errors).mean().sqrt()),
                    trajectory_check_m=float(self.windows.terms(actor, check).marker_mse.sqrt()),
                    trajectory_live_starts=sum(len(record[0]) for record in self.records))
