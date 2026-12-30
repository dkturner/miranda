"""A six-step walk for recurrent imitation. X is left, -Y is forward, Z is up."""
import numpy as np
import torch

from .gait import _leg
from .muscle import DT
from .rig import FLOOR
from .walking_support import link_dynamics, link_frames

STEP_TICKS = 36
SWING_TICKS = 23
FIRST_LIFT = 22
STEP_LENGTH = .14
HALF_WIDTH = .09


def _smooth(x):
    x = np.clip(x, 0., 1.)
    return x**3 * (10 + x * (-15 + 6*x))


def _footsteps():
    """Each step changes support while both feet are planted, then swings one foot."""
    t = np.arange(241)
    left = np.full(len(t), .5)
    travel = np.zeros((2, len(t)))
    lift = np.zeros_like(travel)
    transfer = STEP_TICKS - SWING_TICKS
    for step in range(6):
        side = 1 - step % 2
        start = FIRST_LIFT + step * STEP_TICKS
        phase = np.clip((t - start) / SWING_TICKS, 0., 1.)
        # Half a stride to leave the initial stance and to bring the feet level at the end.
        travel[side] += STEP_LENGTH * (1 if step in (0, 5) else 2) * _smooth(phase)
        lift[side] += .034 * np.sin(np.pi * phase)**3
        left += (.5 if step == 0 else (-1)**step) * _smooth((t - start + transfer) / transfer)
    left += .5 * _smooth((t - start - SWING_TICKS) / transfer)
    # Press down on the right to start the pelvis moving over the left foot.
    left -= .43 * np.sin(np.pi * np.clip((t + 4) / FIRST_LIFT, 0., 1.))**2
    weight = np.array([left, 1. - left])
    # The heel rolls with the shin. Its outside edge and the forefoot form
    # the support triangle. Aim inside it, slightly ahead of the ankle.
    pressure = np.column_stack(((2*left - 1) * (HALF_WIDTH + .022),
                                -(weight * travel).sum(0) - .056))
    return travel, lift, pressure


def yaw_momentum(rig, angles, root):
    """Angular momentum around the vertical through the moving whole-body COM."""
    origin, rotation = link_frames(rig, angles, root)
    mass = np.asarray(rig.masses[:rig.human])
    com = origin + (rotation @ np.asarray(rig.com[:rig.human])[..., None])[..., 0]
    centre = mass @ com / mass.sum()
    dv = np.gradient(com, DT, axis=0) - np.gradient(centre, DT, axis=0)[:, None]
    orbital = np.cross(com - centre[:, None], dv) * mass[:, None]
    # Convert world angular velocity to the principal axes of each link.
    inverse = rotation.swapaxes(-1, -2)
    omega = np.gradient(rotation, DT, axis=0) @ inverse
    w = omega[:, :, [2, 0, 1], [1, 2, 0]]
    inertia = np.asarray(rig.inertias[:rig.human])
    spin = (rotation @ (inertia[..., None] * (inverse @ w[..., None])))[..., 0]
    return (orbital + spin)[:, :, 2].sum(1)


def _counter_swing(rig, q, root):
    """Fit opposite shoulder swings to cancel yaw momentum and its rate of change."""
    arms = [rig.index("upperarm01" + side) for side in (".L", ".R")]
    h = yaw_momentum(rig, q, root)
    n = len(q)
    jac = np.zeros((n, n))
    # Central differences couple only adjacent frames. Three evaluations
    # suffice to differentiate every frame's contribution independently.
    for offset in range(3):
        trial = q.copy()
        trial[offset::3, arms] += [1.e-4, -1.e-4]
        diff = (yaw_momentum(rig, trial, root) - h) / 1.e-4
        for i in range(offset, n, 3):
            rows = slice(max(i - 1, 0), i + 2)
            jac[rows, i] = diff[rows]
    # Keep the launch at rest and penalize both large offsets and sharp reversals.
    eye = np.eye(n)
    a = np.vstack((jac, 2*np.diff(jac, axis=0), .35*eye, 22*np.diff(eye, 2, axis=0)))
    b = np.r_[-h, -2*np.diff(h), np.zeros(2*n - 2)]
    delta = np.linalg.lstsq(a[:, 2:], b, rcond=None)[0]
    q[2:, arms] += delta[:, None] * [1., -1.]


def teacher_pose(rig):
    """Solve planted-foot IK, then rebalance after adding the arm counter-swing."""
    travel, lift, pressure = _footsteps()
    n = len(pressure)
    root = np.zeros((n, 3))
    root[:, 1] = -travel.mean(0)
    root[:, 2] = -.019  # Leave flexion available at both knees.
    q = np.zeros((n, len(rig.joints)))
    q[:, rig.index("spine05")] = .03
    sides = ((1, ".L"), (-1, ".R"))
    for sign, suffix in sides:
        q[:, rig.index("shoulder01" + suffix)] = .48
        q[:, rig.index("upperarm01" + suffix)] = .12 + sign*.13*(travel[0] - travel[1])/STEP_LENGTH
        q[:, rig.index("lowerarm01" + suffix)] = -.03

    mass = np.asarray(rig.masses[:rig.human])
    second = np.diff(np.eye(n), 2, axis=0) / DT**2
    for counter in (False, True):
        if counter:
            _counter_swing(rig, q, root)
        for iteration in range(10):
            for j, (sign, suffix) in enumerate(sides):
                ankle = rig.anchors[rig.index("foot" + suffix)]
                inward = abs(ankle[0]) - HALF_WIDTH + sign*root[:, 0]
                _leg(rig, q, suffix, sign, travel[j] + root[:, 1], inward, lift[j] - root[:, 2], 0.)
            _, _, com, force, moment, _ = link_dynamics(rig, q, root)
            load = force.sum(1)
            torque = moment.sum(1) - np.cross([0., 0., FLOOR], load)
            cop = np.column_stack((-torque[:, 1], torque[:, 0])) / load[:, 2:]
            error = pressure - cop
            if iteration == 9:
                if np.abs(error[1:-1]).max() > .001 or (load[:, 2] <= 0.).any():
                    raise ValueError("Unable to balance the IK walk over its supporting feet")
                break
            # Invert the linearized pressure response to pelvis motion, with
            # zero initial and terminal velocity. Repose both legs each pass.
            band = np.eye(n)
            band[1:-1] -= second * ((com[:, :, 2] @ mass) / load[:, 2])[1:-1, None]
            band[0, 1] = band[-1, -2] = -1.
            error[0] = root[1, :2] - root[0, :2]
            error[-1] = root[-2, :2] - root[-1, :2]
            root[:, :2] += .9 * np.linalg.solve(band, error)
    return q, root


class BalanceTeacher:
    """Correct inverse-dynamics excitation using the pose before a control tick."""

    def __init__(self, rig, motion, pairs, command, force):
        tensor = command.new_tensor
        self.goal, drive = command.split((pairs.width, 2*pairs.width), dim=1)
        self.drive = drive[:, ::2] - drive[:, 1::2]
        self.position = tensor(motion.positions[:-1, 0])
        self.velocity = tensor(motion.vel[:-1, 0])
        self.feet = tensor(motion.positions[:-1, rig.soles].mean(2))
        self.angle = tensor(motion.angles[:-1])
        self.speed = tensor(motion.rates[:-1])
        # Normal load at the previous IK tick, relative to approximately
        # one body weight. Impact loads can briefly exceed one.
        self.support = force[:, rig.soles, 2].sum(2) / 650.
        self.support[0] = .5
        self.side = tensor([1., -1.])
        self.lo, self.hi = pairs.lo, pairs.hi

        def both(name):
            return [rig.index(name + side) for side in (".L", ".R")]

        self.hip = both("upperleg01")
        self.abduct = both("hip_abduction")
        self.twist = both("hip_rotation")
        self.knee = both("lowerleg01")
        self.pitch = both("foot")
        self.roll = both("ankle_roll")
        # Lighter segments require less stiffness and much less rate feedback.
        response = {"spine_twist": .5, "hip_rotation": .45, "foot": .45, "ankle_roll": .45,
                    "shoulder01": .5, "upperarm01": .65, "lowerarm01": .4, "neck01": .35,
                    "head": .2, "toe1-1": .13, "finger1-1": .1, "finger3-1": .1, "wrist": .15}
        stiffness = {"toe1-1": .45, "shoulder01": .6, "upperarm01": .6, "lowerarm01": .6,
                     "neck01": .55, "head": .55, "wrist": .45, "finger1-1": 0.729, "finger3-1": 0.729}
        names = [name.split(".")[0] for name, _, _ in rig.joints]
        self.response = tensor([response.get(name, 1.) for name in names])
        self.stiffness = tensor([stiffness.get(name, 1.) for name in names])
        self.margin = torch.full_like(self.lo, .06)
        self.margin[rig.index("spine_roll")] = 0.071
        # Gains calibrated together in free AVBD replays of this rig.
        # Each group is expressed in normalized muscle drive.
        self.tracking = tensor([.492, .076, .093]).unbind()
        self.stance = tensor([3.443, 4.623, -4.89, -.026, 1.45, -3.134, .237]).unbind()
        self.swing = tensor([8.719, .962, 1.446, .878, .891, .98]).unbind()
        self.recruitment = tensor([.914, 1.601]).unbind()
        self.stiffness[rig.index("spine_roll")] = 1.002
        self.shoulder = both("shoulder01")
        self.lumbar = rig.index("spine_roll")
        # Brace against the reaction as the other leg finishes its swing.
        # Start on the first full stride, after the short launch step.
        phase = np.arange(len(command)) - FIRST_LIFT - 5
        u = np.clip((phase % STEP_TICKS - 13)/13, 0., 1.)
        self.brace = tensor(0.137 * np.sin(np.pi*u)**2 * (-1.)**(phase//STEP_TICKS) * (phase >= STEP_TICKS))

    def command(self, tick, angle, speed, position, velocity, rotation, spin, feet):
        """Produce bounded commands. Only muscles can move the simulated body."""
        tone, kp, kd = self.tracking
        lateral_brake, forward_brake, tilt, twist, brake, push, plantar = self.stance
        reach, flex, placement, lateral_lead, forward_lead, reaction = self.swing
        scale, abduction = self.recruitment
        stance = self.support[tick]
        side = self.side
        correction = self.response * (kp*(self.angle[tick] - angle)
                                      + kd*(self.speed[tick] - speed).clamp(-6., 6.))
        # Extrapolate pelvis drift over part of the stance. Use loaded ankles
        # to brake it and loaded hips to keep the trunk over the support leg.
        delta = position[:, :2] - self.position[tick, :2] + .30*(velocity[:, :2] - self.velocity[tick, :2])
        x, y = delta.split(1, dim=1)
        orientation = torch.where(rotation[:, 3:] < 0., -rotation[:, :3], rotation[:, :3])
        pitch, roll, yaw = (2*orientation + .1*spin).split(1, dim=1)
        correction[:, self.pitch] -= stance * (forward_brake*y).clamp(-.55, .55)
        correction[:, self.roll] += side * stance * (lateral_brake*x).clamp(-.5, .5)
        correction[:, self.abduct] += side * stance * tilt * roll
        correction[:, self.hip] -= stance * tilt * pitch
        correction[:, self.abduct] += side * stance * push * x
        correction[:, self.hip] += stance * brake * y
        correction[:, self.twist] += side * stance * twist * yaw

        # Anticipate the muscle delay. Steer the swing foot to its next
        # placement while countering the reaction with the opposite hip.
        last = len(self.goal) - 1
        target = self.feet[(tick + 4).clamp_max(last)]
        lateral = target[:, :, 0] - feet[:, :, 0] + lateral_lead*x
        correction[:, self.abduct] += side*(1.-stance)*(placement*lateral).clamp(-.5, .5)
        forward = (target[:, :, 1] - feet[:, :, 1] + forward_lead*y).clamp(-.25, .25)
        steer = (1.-stance) * (reach*forward).clamp(-.7, .7)
        correction[:, self.hip] += steer - reaction*steer.flip(1)
        correction[:, self.knee] += .5*steer
        correction[:, self.pitch] -= .25*steer
        bend = self.angle[(tick + 3).clamp_max(last)][:, self.knee]
        lift = ((bend - .29)/.215).clamp(0., 1.) * flex
        correction[:, self.hip] -= lift*.48
        correction[:, self.knee] += lift
        correction[:, self.pitch] -= lift*.24

        drive = scale * self.drive[tick] + correction
        drive[:, self.abduct] += (abduction - scale) * self.drive[tick][:, self.abduct]
        drive[:, self.pitch] += plantar * stance
        # Brake before the hinge stops. Never clamp or overwrite a physical pose.
        predicted = angle + .025*speed.clamp(-4., 4.)
        drive += 3*((self.lo + self.margin - predicted).relu() - (predicted - self.hi + self.margin).relu())
        half = .5*drive.clamp(-1., 1.)
        common = (tone * self.stiffness).clamp(half.abs(), 1. - half.abs())
        pair = torch.stack((common + half, common - half), dim=-1)
        pair[:, self.lumbar, 0] += .5*self.brace[tick]
        pair[:, self.lumbar, 1] -= .5*self.brace[tick]
        # Hold the hands clear of the hips.
        pair[:, self.shoulder, 0] -= .5*0.011
        pair[:, self.shoulder, 1] += .5*0.011
        return torch.cat((self.goal[tick], pair.clamp(0., 1.).flatten(1)), dim=1)
