"""Closed-loop level-zero walk using Hotfish's differentiable rigid-body step."""
import numpy as np
import torch
from hotfish import physics, tensor

from .marker_clips import grip_apertures, target_motion
from .marker_world import marker_observation
from .muscle import DT, INNER, SUBSTEPS
from .tasks import WALK
from .world import rotate


def batch_markers(env, state):
    pos, quat = (x[env.site_ids].transpose(0, 1) for x in state[:2])
    return pos + rotate(quat, env.offsets.expand_as(pos))


def markers(env, state):
    return batch_markers(env, state)[0]


def angular_velocity(previous, current):
    omega = (current[..., :3] * previous[..., 3:] - previous[..., :3] * current[..., 3:] +
             torch.linalg.cross(previous[..., :3], current[..., :3])) * (2. / DT)
    return omega * torch.sign((previous * current).sum(-1, keepdim=True))


def snapshot(env, obs):
    # The simulator replaces poses and joint tensors, but mutates the muscle
    # buffers and can overwrite velocity during reset.
    return (env.poses[0], env.vel[0].clone(), env.joint[0], env.pairs.reference[0].clone(),
            env.pairs.active[0].clone(), obs[0])


class HotfishWalk:
    """One fixed reset, the AVBD rig and the same three muscle updates per tick."""

    def __init__(self, env, seed):
        if env.n != 1 or env.noise:
            raise ValueError("Imitation needs one noise-free lane")
        self.env = env
        self.seed = seed
        self.reset()
        rig = env.rig
        model = rig.model
        self.targets = env.clips[env.clip_ids[0], :int(env.task.horizon[0]) + 1]
        ticks = torch.arange(len(self.targets)-1, device=env.place)[:, None]
        look = (ticks + env.lookahead_ticks).clamp_max(len(self.targets)-1)
        self.motion = target_motion(self.targets[:, env.sites.lookahead_sites][look])
        self.parents = torch.tensor([p for _, p, _ in rig.joints], device=env.place)
        self.children = torch.tensor([c for _, _, c in rig.joints], device=env.place)
        bind = env.origin.new_tensor(np.asarray(rig.quats))[self.parents]
        self.axes = rotate(torch.cat((-bind[:, :3], bind[:, 3:]), 1),
                           env.origin.new_tensor(np.asarray(rig.axes)))
        # Preserve the static floor/treads. The walk reset moves the box and
        # kinematic table away from the character, just as in MarkerSimulator.
        rest = model.rigid_rest_poses
        pos = env.origin.new_tensor([p.position for p in rest])
        quat = env.origin.new_tensor([p.orientation for p in rest])
        velocity = torch.zeros_like(pos)
        spin = torch.zeros_like(pos)
        n = len(rig.names)
        pos[:n], quat[:n] = env.poses[0].split((3, 4), -1)
        pos[n] = pos.new_tensor([10., 3., -3.])
        velocity[:n] = env.vel[0]
        # Rig.start rotates all non-foot links around the ankle pivot.
        spin[:rig.human] = env.ang[0]
        spin[env.feet.flatten()] = 0.
        self.initial = tuple(x[:, None] for x in (pos, quat, velocity, spin))
        self.joint = env.joint.clone()
        self.reference = env.pairs.reference.clone()
        self.activation = env.pairs.active.clone()
        self.first = env.observe()

        self.solvers = {}

    def solver(self, batch):
        if batch in self.solvers:
            return self.solvers[batch]
        env = self.env
        model = env.rig.model
        state = tuple(tensor.input(name, (len(x), batch, x.shape[-1])) for name, x in
                      zip(("origin", "orientation", "velocity", "spin"), self.initial, strict=True))
        command = tensor.input("command", (model.action_count, batch))
        # A sharp friction transition makes the explicit tangential response
        # unstable at 1/1440 s on the light ankle slabs. Check this setting
        # against a finite difference when changing the rig or timestep.
        contact = physics.RigidContactSettings(stiffness=60000., damping=200., slip_speed=.45)
        after = model.rigid_step(*state, command, dt=DT / INNER / SUBSTEPS, contact=contact)
        angles = model.joint_coordinates(*after[:2])
        self.solvers[batch] = tensor.compile_rollout(
            env.device, state, command, after, observations=(angles,), cuda_shared=env.shared).as_torch()
        return self.solvers[batch]

    def reset(self):
        self.env.seed(self.seed)
        self.env.reset([0], [WALK], [0.])

    def observe(self, tick, state, previous, joints, reference, active, pull):
        pos, quat = state[:2]
        root = quat[0]
        inv = torch.cat((-root[:, :3], root[:, 3:]), 1)
        omega = angular_velocity(previous[1][0], root)
        actual = batch_markers(self.env, state)
        goal = self.targets[tick + 1]
        batch = len(root)
        gravity = pos.new_tensor([[0., 0., -1.]]).expand(batch, -1)
        # rigid_step returns state, without AVBD's contact impulse sensors.
        # The imitation actor's contact input columns are zero on both paths.
        return marker_observation(
            rotate(inv, gravity), rotate(inv, (pos[0] - previous[0][0]) / DT), rotate(inv, omega),
            *joints, reference, active, pull, pos.new_zeros((batch, self.env.rig.human, 3)),
            rotate(inv[:, None], goal - actual), grip_apertures(goal) - grip_apertures(actual),
            rotate(inv[:, None], self.motion[tick]))

    def rollout(self, actor, ticks, *, train_from=0):
        if not 1 <= ticks < len(self.targets):
            raise ValueError("Walk horizon outside the clip")
        starts = self.env.clip_ids.new_zeros(1)
        return self._run(actor, starts, ticks, self.initial, self.joint, self.reference,
                         self.activation, self.first, train_from)[0]

    def windows(self, actor, samples, starts, ticks):
        """Differentiate several short intervals from measured AVBD states."""
        poses, velocity, joints, reference, activation, obs = zip(*samples)
        pose = torch.stack(poses)
        state = [x.expand(-1, len(starts), -1).clone() for x in self.initial]
        bodies = pose.shape[1]
        pos, quat = pose[starts].split((3, 4), -1)
        spin = angular_velocity(pose[starts - 1, :, 3:], quat)
        for target, measured in zip(state, (pos, quat, torch.stack(velocity)[starts], spin), strict=True):
            target[:bodies] = measured.transpose(0, 1)
        initial = [torch.stack(values)[starts] for values in (joints, reference, activation, obs)]
        return self._run(actor, starts, ticks, tuple(state), *initial)

    def _run(self, actor, starts, ticks, state, joint, reference, active, obs, train_from=0):
        pairs = self.env.pairs
        joints = joint.unbind(-1)
        advance = self.solver(len(starts))
        axes = self.axes[:, None].expand(-1, len(starts), -1)
        path = []
        for tick in range(ticks):
            previous = state
            action = actor(obs)
            # Keep the physical state reached by the learned prefix, without
            # backpropagating a later swing through every earlier contact.
            if tick < train_from:
                action = action.detach()
            reference, excitation = pairs.targets(reference, action, 0.)
            for _ in range(INNER):
                active = torch.lerp(active, excitation, pairs.alpha)
                command, _, pull = pairs.contraction(reference, active, *joints)
                commands = command.T.expand(SUBSTEPS, -1, -1).contiguous()
                state, (angles,) = advance(state, commands)
                axis = rotate(state[1][self.parents], axes)
                spin = state[3][self.children] - state[3][self.parents]
                joints = (angles[-1, :self.env.j].T, (spin * axis).sum(-1).T)
            path.append(batch_markers(self.env, state))
            if tick + 1 < ticks:
                obs = self.observe(starts + tick + 1, state, previous, joints, reference, active, pull)
        return torch.stack(path, dim=1)
