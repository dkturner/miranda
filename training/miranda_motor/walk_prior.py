"""A marker-conditioned muscle prior with an ordinary trainable neural residual."""
import torch
from torch import nn
from torch.nn import functional as F

from .muscle import DT


def signatures(travel):
    # Target displacements rotate with the observer. Pairwise dot products
    # identify the requested motion independently of pelvis orientation.
    return (travel @ travel.transpose(-1, -2)).flatten(1)


class WalkPrior(nn.Module):
    fields = ("motion", "readout", "tuning", "groups", "joints", "soles", "anchor_weight", "anchor_bias")

    def __init__(self, motion, readout, tuning, groups, joints, soles, anchor_weight, anchor_bias):
        super().__init__()
        args = (motion, readout, tuning, groups, joints, soles, anchor_weight, anchor_bias)
        for name, value in zip(self.fields, args, strict=True):
            self.register_buffer(name, value.detach().clone())
        self.memory = None
        # Absent in older priors. These buffers introduce no optimizer parameters.
        self.register_buffer("phase_offsets", None)
        self.register_buffer("effort_controls", None)
        # The prior's joint groups cover the arms and hands (5), trunk/head
        # (4) and legs (0..3). Each maps to its damping/release coefficients.
        group = self.groups[:31]
        limb = torch.where(group == 5, 0, torch.where(group == 4, 1, 2))
        self.register_buffer("limb", limb, persistent=False)
        hip, knee, _, abduct, ankle, roll = self.joints.unbind()
        legs = torch.stack((hip, knee, ankle, abduct, roll), dim=1).flatten()
        self.register_buffer("phase_channels", torch.cat((legs, 31 + legs)), persistent=False)
        t = torch.arange(len(motion), device=motion.device, dtype=motion.dtype)[:, None] * DT
        centers = motion.new_tensor((.67, .86, 1.42, 2.12))
        widths = motion.new_tensor((.095, .105, .24, .37))
        starts = motion.new_tensor((.47, .47, .95, .95))
        fade = ((t - starts) / motion.new_tensor((.10, .10, .24, .24))).clamp(0, 1)
        windows = torch.exp(-.5 * ((t - centers) / widths).square()) * fade.square() * (3 - 2*fade)
        self.register_buffer("phase_windows", windows, persistent=False)
        self.register_buffer("signatures", signatures(self.motion), persistent=False)

    @classmethod
    def from_state(cls, state, prefix):
        prior = cls(*(state[prefix + field] for field in cls.fields))
        if prefix + "phase_offsets" in state:
            prior.phase_offsets = state[prefix + "phase_offsets"].detach().clone()
            if prior.phase_offsets.shape != (prior.phase_windows.shape[1], len(prior.phase_channels)):
                raise ValueError("Incompatible phase-dependent muscle coefficients")
        if prefix + "effort_controls" in state:
            controls = state[prefix + "effort_controls"]
            if controls.shape != (6,) or not controls.isfinite().all():
                raise ValueError("Incompatible walking effort controls")
            prior.effort_controls = controls.detach().clone()
        if prefix + "memory.states" in state:
            from .walk_memory import WalkMemory
            prior.memory = WalkMemory(*(state[prefix + "memory." + field] for field in WalkMemory.fields))
        return prior

    @classmethod
    def create(cls, env, actor, motion, readout, tuning):
        def group(name):
            for i, prefixes in enumerate((("upperleg",), ("lowerleg",), ("foot","toe"),
                                          ("hip_","ankle_"), ("spine","neck","head"))):
                if name.startswith(prefixes):
                    return i
            return 5
        groups = env.feet.new_tensor([group(j[0]) for j in env.rig.joints] * 3)
        joints = env.feet.new_tensor([[env.rig.index(name+s) for s in (".L",".R")]
                                      for name in ("upperleg01","lowerleg01","hip_rotation",
                                                   "hip_abduction","foot","ankle_roll")])
        if env.pelvis_site != 10 or env.j != 31 or env.rig.human != 32:
            raise ValueError("Unexpected marker actor geometry for the walking prior")
        head = actor.feedback[-1]
        return cls(motion, readout, tuning, groups, joints, env.feet, head.weight, head.bias)

    @staticmethod
    def readout_width(phases, joints):
        return phases + joints + 6 + 8*((phases + 23)//24) + joints + 24

    def features(self, obs):
        travel = obs[:, -18:].reshape(-1, 6, 3)
        distances = torch.cdist(signatures(travel), self.signatures,
                                compute_mode="donot_use_mm_for_euclid_dist")
        distance, idx = distances.min(1)
        reference = self.motion[idx]
        # Use the longest horizontal target vector and observed gravity to
        # express local velocities and errors along the reference route.
        rows = torch.arange(len(obs), device=obs.device)
        site = reference[:,:,:2].square().sum(-1).argmax(1)
        world = F.normalize(reference[rows, site, :2], dim=1)
        up = F.normalize(-obs[:,:3], dim=1)
        line = travel[rows, site]
        along = F.normalize(line - (line*up).sum(1, keepdim=True)*up, dim=1)
        across = torch.linalg.cross(up, along)
        ex = world[:,:1]*along - world[:,1:]*across
        ey = world[:,1:]*along + world[:,:1]*across
        def planar(vector):
            return torch.stack(((vector*ex).sum(1), (vector*ey).sum(1)), dim=1)
        vel = planar(obs[:,3:6])
        # 9 floating + 7*31 joint/muscle + 3*32 contact features, pelvis marker 10.
        error = -planar(obs[:,352:355])
        forces = obs[:,226:322].reshape(-1,32,3)
        vertical = (forces * up[:,None]).sum(-1).clamp_min(0.)
        loads = vertical[:,self.soles].sum(2)
        fractions = loads / loads.sum(1, keepdim=True).clamp_min(.0025)
        speed = (-vel[:,1] - .30 + 2*error[:,1]).clamp(-1.5, 1.5)
        lateral = (vel[:,0] + 2*error[:,0]).clamp(-1.5, 1.5)
        phases = F.one_hot(idx, num_classes=len(self.motion))
        sections = F.one_hot(idx//24, num_classes=(len(self.motion)+23)//24)
        feedback = torch.cat((speed[:,None]*fractions, speed[:,None], lateral[:,None], error, vel), 1)
        phi = torch.cat((phases, obs[:,9:40], vel, error, fractions,
                         (sections[:,:,None]*feedback[:,None]).flatten(1)), dim=1)
        if self.readout.shape[0] != phi.shape[1]:
            # Roll/pitch, angular rate, joint damping, and marker error relative
            # to the pelvis distinguish an upright transfer from the start of a fall.
            # The existing compact readouts preserve their original feature order.
            marker = obs[:,322:382].reshape(-1,20,3)
            relative = marker[:, (0,1,2,3,8,9)] - marker[:,10:11]
            posture = torch.cat((up[:,:2], obs[:,6:9], (obs[:,3:6]*up).sum(1,keepdim=True),
                                 obs[:,40:71], relative.flatten(1)), 1)
            phi = torch.cat((phi, posture), 1)
        # At a stationary command no travel vector defines a horizontal axis.
        # Supply a finite neutral direction on the inactive branch of autograd.
        has_heading = ex[:,1].square() + ey[:,1].square() > 1.e-8
        heading = torch.atan2(torch.where(has_heading, -ex[:,1], 0.),
                              torch.where(has_heading, ey[:,1], 1.)).clamp(-1.8, 1.8)
        yaw_rate = ((obs[:,6:9] * up).sum(1) * 5).clamp(-3., 3.)
        active = (distance < 2.e-6) & (travel.abs().amax((1,2)) > .0005)
        return phi, active, idx, fractions, speed, lateral, heading, yaw_rate

    def search_parameters(self):
        offsets = self.phase_offsets
        if offsets is None:
            offsets = self.tuning.new_zeros((self.phase_windows.shape[1], len(self.phase_channels)))
        effort = self.effort_controls
        if effort is None:
            effort = self.tuning.new_zeros(6)
        return torch.cat((self.tuning.flatten(), offsets.flatten(), effort))

    @torch.no_grad()
    def set_search_parameters(self, parameters):
        values = torch.as_tensor(parameters, device=self.tuning.device, dtype=self.tuning.dtype)
        shape = (self.phase_windows.shape[1], len(self.phase_channels))
        end = 16 + shape[0]*shape[1]
        if values.shape not in ((16,), (end,), (end+6,)) or not values.isfinite().all():
            raise ValueError("Invalid walking feedback and phase coefficients")
        self.tuning.copy_(values[:16])
        offsets = values[16:end]
        self.phase_offsets = offsets.reshape(shape).detach().clone() if offsets.count_nonzero() else None
        effort = values[end:]
        self.effort_controls = effort.detach().clone() if effort.count_nonzero() else None

    def correction(self, obs, hidden, tuning=None):
        phi, active, idx, loads, speed, lateral, heading, yaw_rate = self.features(obs)
        learned = phi @ self.readout
        if self.memory is not None:
            learned = self.memory(obs, idx, learned)
        # Local adjustments act on the result of either readout. Search lanes
        # carry independent offsets, while a deployed actor shares one table.
        phase_end = 16 + self.phase_windows.shape[1] * len(self.phase_channels)
        if tuning is not None and tuning.shape[1] >= phase_end:
            offsets = tuning[:,16:phase_end].reshape(len(obs), self.phase_windows.shape[1], len(self.phase_channels))
            delta = torch.bmm(self.phase_windows[idx, None], offsets).squeeze(1)
            learned = learned.index_add(1, self.phase_channels, delta)
        elif self.phase_offsets is not None:
            delta = self.phase_windows[idx] @ self.phase_offsets
            learned = learned.index_add(1, self.phase_channels, delta)
        controls = self.effort_controls
        if tuning is not None:
            controls = tuning[:,phase_end:] if tuning.shape[1] > phase_end else None
        if controls is not None:
            # Viscous feedback opposes measured joint rotation. Reduce opposing
            # excitation while allowing the existing differential to deliver torque.
            controls = controls.expand(len(obs), 6)
            damping = controls[:,:3].clamp(0., .5)[:,self.limb]
            local = F.pad(controls[:,3:5].clamp(0., 1.), (0,1))[:,self.limb]
            total = controls[:,5:6].clamp(0., 1.)
            release = local + total - local*total
            reference, drive, common = learned.chunk(3, dim=1)
            rate = (10 * obs[:,40:71]).clamp(-10.,10.)
            learned = torch.cat((reference, drive - damping*rate, common - release*(1+common)), 1)
        anchor = F.linear(hidden, self.anchor_weight, self.anchor_bias)
        p = self.tuning.expand(len(obs), -1) if tuning is None else tuning
        launch = (idx / 26.).clamp(0, 1)
        later = ((idx-40.) / 45.).clamp(0, 1)
        blend = (1 + p[:,:1] + p[:,1:2]*later[:,None] + p[:,2:8])[:,self.groups]
        change = blend * (learned - anchor)
        hip, knee, twist, abduct, ankle, roll = self.joints.unbind()
        side = obs.new_tensor([1., -1.])
        support = side * loads * launch[:,None]
        change[:,31+twist] += (p[:,8]*heading + p[:,9]*yaw_rate)[:,None] * support
        change[:,twist] += (p[:,10]*heading)[:,None] * support
        change[:,31+roll] += (p[:,11]*lateral)[:,None] * support
        change[:,31+abduct] += (p[:,12]*lateral)[:,None] * support
        swing = (-8*self.motion[idx,3:5,1]).clamp(0, 1) * launch[:,None]
        change[:,hip] += p[:,13:14] * swing
        change[:,knee] += p[:,14:15] * swing
        change[:,31+ankle] += (p[:,15]*speed*launch)[:,None] * loads
        return torch.where(active[:,None], change, 0.)

    @torch.no_grad()
    def fit(self, obs, commands):
        # The second-difference penalty interpolates sparsely sampled phases.
        phi, *_ = self.features(obs)
        width = phi.shape[1]
        pen = torch.eye(width, device=obs.device, dtype=torch.float64) * .015
        count = len(self.motion)
        eye = torch.eye(count, device=obs.device, dtype=pen.dtype)
        diff = eye[:-2] - 2*eye[1:-1] + eye[2:]
        pen[:count,:count] += .1 * diff.T @ diff
        x = phi.double()
        self.readout.copy_(torch.linalg.solve(x.T @ x + pen, x.T @ commands.double()).to(obs))
