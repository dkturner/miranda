"""Standing balance controller. All joint torque goes through the paired muscles."""
import math

import numpy as np
import torch

from .muscles import CURVES

DYNAMICS = "impedance-v1"
SHOULDERS = tuple(f"{hinge}.{side}" for side in ("L", "R") for hinge in ("shoulder01", "upperarm01"))
BLOCKS = ("equilibrium", "recruitment", "coactivation", "shoulder")
SIZES = (10, 12, 10, len(SHOULDERS))
RANGES = (.020, .040, .15, .8)
TIME_CONSTANTS = (.120, .040, .100, .120)
RATES = (.20, 1., .75, 2.)
JOINTS = ("spine05", "spine_roll", *(f"{name}.{side}" for side in ("L", "R")
          for name in ("hip_abduction", "upperleg01", "lowerleg01", "ankle_roll")))
DRIVE_JOINTS = (*JOINTS, "foot.L", "foot.R")
ACTION_NAMES = [f"{block}.{joint}" for block, joints in zip(BLOCKS, (JOINTS, DRIVE_JOINTS, JOINTS, SHOULDERS), strict=True) for joint in joints]
# Append new observations after the original policy inputs so old weights keep their meaning.
LEGACY_ACTION_COUNT = len(ACTION_NAMES) - len(SHOULDERS)
FEATURE_NAMES = ([f"filtered.{name}" for name in ACTION_NAMES[:LEGACY_ACTION_COUNT]]
                 + ["reflex.vx", "reflex.vy", "reflex.x", "reflex.y"]
                 + [f"filtered.{name}" for name in ACTION_NAMES[LEGACY_ACTION_COUNT:]])
SPEED = {"foot": .12, "ankle_roll": .12, "toe1-1": .12, "hip_rotation": .35,
         "shoulder01": .25, "upperarm01": .25, "lowerarm01": .25}
STRETCH = {"spine_twist": .4, "hip_rotation": .25, "foot": 0., "ankle_roll": .10,
           "toe1-1": .15, "shoulder01": .5, "upperarm01": .5, "lowerarm01": .5}
GAINS = {"foot": (7., 2.5, .45), "ankle_roll": (6., 3.5, .32), "hip_abduction": (3., 1.5, .32)}


def static_bias(body):
    pos = body.centers + body.rest_rotation.apply(body.com_offsets)
    com = pos.T @ body.mass_fractions
    force = -9.81 * body.masses
    moment = pos * force[:, None]
    for midfoot, _, _ in body.sole_parts:
        load = 9.81 * body.masses.sum() / 2
        force[midfoot] += load
        moment[midfoot] += np.array([pos[midfoot, 0], com[1], 0.]) * load
    torque = np.zeros(len(body.joints))
    for j in reversed(range(len(torque))):
        _, parent, child = body.joints[j]
        lever = moment[child] - force[child] * body.anchors[j]
        torque[j] = -np.dot(np.cross(lever, [0, 0, 1]), body.axes[j])
        force[parent] += force[child]
        moment[parent] += moment[child]
    return torque, com


class Impedance:
    def __init__(self, env):
        from .disturbance import PushSchedule
        names = [h.name for h in env.body.hinges]
        families = [n.split(".")[0] for n in names]
        def vector(values):
            return env.constant(values)
        def indices(joints):
            return torch.tensor([names.index(j) for j in joints], device=env.place)
        def block_vector(values):
            return vector([v for v, count in zip(values, SIZES) for _ in range(count)])
        self.I, self.D = indices(JOINTS), indices(DRIVE_JOINTS)
        self.shoulders = indices(SHOULDERS)
        self.range = block_vector(RANGES)
        self.alpha = block_vector([-math.expm1(-1/60/t) for t in TIME_CONSTANTS])
        self.limit = block_vector([r/60 for r in RATES])
        self.speed = vector([SPEED.get(n, 1.) for n in families]).repeat_interleave(2)
        self.gain = .55 * vector([STRETCH.get(n, 1.) for n in families]).repeat_interleave(2)
        self.lo, self.hi = vector([h.limits for h in env.body.hinges]).T
        self.reserve = vector([GAINS[n][2] if n in GAINS else 0. for n in families])
        torque, com = static_bias(env.body)
        self.station = vector([0., com[1]])
        # Median over seconds 6–8 of the four quiet reference starts on the RTX 4090.
        self.height_target = 1.190202
        self.torso_axis = torch.nn.functional.normalize(vector([-.006273,-.039144,.999200]),dim=0)
        self.lookup = {n: [2*names.index(f"{n}.{s}") for s in ("L","R")] for n in GAINS}
        self.x_nom = env.neutral @ env.geometry.S
        length = torch.exp(-(self.x_nom[::2]/CURVES.length_width).square())
        self.d0 = vector(torque) / env.max_torque / length
        if (self.lo+.02 > 0).any() or (self.hi-.02 < 0).any() or (self.d0.abs()+self.reserve > 1).any():
            raise ValueError("Bind pose or preload exceeds the impedance controller's stop/reflex margin")
        self.preload = .5 + .5 * torch.stack((self.d0,-self.d0),-1).flatten()
        self.filtered = self.preload.new_zeros(env.batch,len(ACTION_NAMES))
        self.velocity = self.preload.new_zeros(env.batch,2)
        self.q_ref = self.preload.new_zeros(env.batch,len(names))
        self.d = torch.empty_like(self.q_ref)
        self.c = torch.empty_like(self.q_ref)
        self.hold = self.x_nom.expand(env.batch,-1).clone()
        self.projections = self.preload.new_zeros(env.batch)
        self.noise_clipping = self.projections.clone()
        self.pushes = PushSchedule(env.batch)
        self.pushes.enabled = False   # Evaluation and collection opt into challenges explicitly.
        self.layout = dict(action_blocks=BLOCKS, joint_I=JOINTS, joint_D=DRIVE_JOINTS, shoulder_joints=SHOULDERS, ranges=RANGES,
            time_constants_s=TIME_CONSTANTS, max_rates=RATES, stop_margin_rad=.02,
            speed_scale=self.speed.tolist(), stretch_gain=self.gain.tolist(), width=.02, feedback=GAINS,
            coordinate_system="fixed-station-double-support", velocity_lerp=.18, nominal_angles=[0.]*len(names),
            static_bias="equal vertical load on midfeet at bind COM y", bias_torque_Nm=torque.tolist(),
            filter_hz=60, common_drive=.5, push_protocol="pelvis-planar-impulse-v1",
            pelvis_height_m=self.height_target, torso_axis=(-.006273,-.039144,.999200),
            score="external-station-height-tilt-slip-v1", reward_scales=(.18,.06,.08,.25,.08),
            reward_weights=(.25,.20,.20,.15,.10,.10), recovery=(.05,.10,.12,.5))

    def reset(self, lanes):
        self.filtered[lanes] = 0.
        self.velocity[lanes] = 0.
        self.q_ref[lanes] = 0.
        self.d[lanes] = self.d0
        self.c[lanes] = .5
        self.hold[lanes] = self.x_nom
        self.projections[lanes] = self.noise_clipping[lanes] = 0.

    def features(self, env):
        filtered = self.filtered / self.range
        return (filtered[:, :LEGACY_ACTION_COUNT], self.velocity, env.previous_com[:,:2]-self.station,
                filtered[:, LEGACY_ACTION_COUNT:])

    def tick(self, env, target):
        self.filtered.add_(((target-self.filtered)*self.alpha).clamp(-self.limit,self.limit))
        dq, dd, dc, shoulders = self.filtered.split(SIZES,dim=1)
        self.q_ref[:,self.I] = dq
        self.q_ref[:,self.shoulders] = shoulders
        self.d[:,self.D] = self.d0[self.D] + dd
        self.c[:,self.I] = .5 + dc
        lower = .5 * (self.d.clamp(-1+self.reserve,1-self.reserve).abs()+self.reserve)
        hits = ((self.q_ref < self.lo+.02) | (self.q_ref > self.hi-.02) |
                (self.d.abs() > 1-self.reserve) | (self.c < lower) | (self.c > 1-lower))
        self.projections = hits.float().mean(1)
        self.q_ref.clamp_(self.lo+.02,self.hi-.02)
        self.d.clamp_(-1+self.reserve,1-self.reserve)
        self.c.clamp_(lower,1-lower)
        self.hold = -(self.q_ref-env.neutral) @ env.geometry.S
        return torch.stack((self.c+.5*self.d,self.c-.5*self.d),dim=-1).flatten(1)

    def measures(self, env):
        from .body import rotate
        axis = rotate(env.poses[:,env.body.torso,3:],env.z_axis)
        tilt = (axis*self.torso_axis).sum(1).clamp(-1.,1.).acos()
        loads = env.support_load.sum(2)
        supported = loads.sum(1) > 0
        speed = env.foot_velocity[:,:,:2].norm(dim=2)
        slip = (loads*speed).sum(1)/loads.sum(1).clamp_min(1e-6)
        q = env.joint[:,self.D,0]
        near = ((q <= self.lo[self.D]+.02) | (q >= self.hi[self.D]-.02)).float().mean(1)
        return dict(tilt=tilt, height_error=env.poses[:,0,2]-self.height_target,
                    error=(env.previous_com[:,:2]-self.station).norm(dim=1), speed=env.com_velocity.norm(dim=1),
                    supported=supported, slip=slip, near_stop=near)

    def feedback(self, env, voluntary):
        self.velocity.lerp_(env.com_velocity,.18)
        x,y = (env.previous_com[:,:2]-self.station).split(1,dim=1)
        vx,vy = self.velocity.split(1,dim=1)
        out = voluntary.clone()
        for family,(kp,kd,bound) in GAINS.items():
            pitch = family == "foot"
            value = (kp*(y if pitch else x) + kd*(vy if pitch else vx)).clamp(-bound,bound)
            left,right = self.lookup[family]
            delta = -.5*value if pitch else .5*value
            out[:,left:left+1] += delta
            out[:,left+1:left+2] -= delta
            other = delta if pitch else -delta
            out[:,right:right+1] += other
            out[:,right+1:right+2] -= other
        return out.clamp(0,1)


def decision_target(env, raw):
    controller = getattr(env, "stance", None)
    return raw.sigmoid() if controller is None else raw.tanh()*controller.range


def voluntary_command(env, target):
    controller = getattr(env, "stance", None)
    return target if controller is None else controller.tick(env,target)


def step_controlled(env, target, noise_percent, generator, **noise_options):
    """Advance the 60 Hz decoder once, draw one 46-muscle noise vector, then integrate."""
    from .body import perturb_excitation
    voluntary = voluntary_command(env, target)
    excitation = perturb_excitation(voluntary, noise_percent, generator,
                                    controller=getattr(env, "stance", None), **noise_options)
    return env.step(excitation)


class Recovery:
    """First continuous half-second back inside the station, speed and tilt tolerances."""
    def __init__(self, env, impulse_ticks):
        self.at = torch.as_tensor(impulse_ticks,device=env.place)
        self.streak = torch.zeros_like(self.at)
        self.elapsed = torch.full_like(self.at,-1)

    def advance(self,tick,alive,measures):
        stable = ((tick >= self.at) & alive & (measures["error"] < .05) &
                  (measures["speed"] < .10) & (measures["tilt"] < .12))
        self.streak = torch.where(stable,self.streak+1,0)
        self.elapsed = torch.where((self.streak>=30)&(self.elapsed<0),tick+1-self.at,self.elapsed)


def improves_recovery(candidate, incumbent):
    a,b = candidate["recovery"], incumbent["recovery"]
    if a["quiet_survivors"] < b["quiet_survivors"] or a["quiet_seconds"]+1e-6 < b["quiet_seconds"]:
        return False
    if a["push_survivors"] < b["push_survivors"]:
        return False
    return ((a["recovered"],-a["median_s"]) > (b["recovered"],-b["median_s"]))
