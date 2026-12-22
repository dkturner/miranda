"""Chair choreography in the supplied workstation's local coordinates (metres, Z up)."""
from bisect import bisect_right
from math import cos, radians, sin

import numpy as np
from scipy.spatial.transform import Rotation

# Time, pelvis X/Y, facing angle relative to the desk, vertical body offset.
# Approach the exposed end of the backrest, roll the chair out, step around the
# armrest, turn toward the display, then shift weight back onto the cushion.
MARKS = np.array([
    (0.00, .76, -.77, -42, .006),
    (0.75, .44, -.77, -95, -.025),
    (1.15, .40, -.79, -97, -.040),
    (1.95, .40, -1.15, -97, -.040),
    (2.30, .40, -1.13, -103, -.015),
    (2.85, .42, -.83, -142, .000),
    (3.40, .34, -.54, -175, .000),
    (4.00, .10, -.52, -185, .000),
    (4.60, -.10, -.53, -180, -.015),
    (5.55, -.10, -.85, -180, -.352),
    (5.92, -.10, -.85, -180, -.352),
])
DURATION = MARKS[-1, 0]
SCALE = .78


def smooth(x):
    x = np.clip(x, 0., 1.)
    return x*x*(3-2*x)


def ramp(t, a, b):
    return smooth((t-a)/(b-a))


def placement(x=0., y=0., z=0., yaw=0., scale=1.):
    a = radians(yaw)
    matrix = np.eye(4)
    matrix[:3, :3] = np.array(((cos(a), -sin(a), 0), (sin(a), cos(a), 0), (0, 0, 1))) * scale
    matrix[:3, 3] = x, y, z
    return matrix


DESK = placement(yaw=42)


def sample(t):
    i = min(max(bisect_right(MARKS[:, 0], t)-1, 0), len(MARKS)-2)
    a, b = MARKS[i:i+2]
    blend = ramp(t, a[0], b[0])
    x, y, angle, z = a[1:] + blend*(b[1:]-a[1:])
    body = placement(x, y, z, angle, SCALE)
    slide = .34 - .38*ramp(t, 1.15, 1.95)
    return body, slide


def unit(v):
    return v / np.linalg.norm(v)


def align(a, b):
    """Shortest rotation from a bone's bind direction to its desired direction."""
    a, b = unit(a), unit(b)
    axis = np.cross(a, b)
    q = np.r_[axis, 1+np.clip(a@b, -1., 1.)]
    if np.linalg.norm(q) < 1e-7:
        return Rotation.from_rotvec(np.pi*unit(np.cross(a, (1, 0, 0) if abs(a[0]) < .9 else (0, 1, 0))))
    return Rotation.from_quat(q)


class ChairMotion:
    def __init__(self, rigs):
        self.rigs = rigs
        self.time = 0.
        self.last_pose = None
        rig = rigs[0]
        names = rig.joint_names
        self.bind, self.basis, self.local = {}, {}, {}
        matrices = []
        for i, (name, parent, fixed) in enumerate(zip(names, rig.joint_parents, rig.joint_parent_transforms)):
            pose = rig.joint_pose(i)
            rotation = Rotation.from_quat(pose.rotation)
            joint = np.eye(4)
            joint[:3, :3] = rotation.as_matrix() @ np.diag(pose.scale)
            joint[:3, 3] = pose.translation
            world = np.asarray(fixed).T @ joint
            if parent >= 0:
                world = matrices[parent] @ world
            matrices.append(world)
            self.bind[name] = world[:3, 3]
            self.basis[name] = Rotation.from_matrix(world[:3, :3])
            self.local[name] = rotation

        # Plant alternating feet along the approach. Both stay planted as the hips lower.
        self.feet = {}
        for side, lateral in (('L', .14), ('R', -.14)):
            beats = [0, .75, 1.62, 2.30, 2.88, 3.47, 4.10, 4.60] if side == 'L' else [
                0, .42, 1.15, 1.98, 2.58, 3.18, 3.78, 4.46]
            steps = []
            for t in beats:
                matrix, _ = sample(t)
                point = matrix @ (lateral/SCALE, -.04, 0, 1)
                steps.append(point[:2])
            steps[-1] = np.array((-.1-lateral, -.42 if side == 'L' else -.47))
            self.feet[side] = (beats, np.array(steps))

    def ankle(self, t, side):
        times, steps = self.feet[side]
        i = min(bisect_right(times, t), len(times)-1)
        start, end = times[i-1:i+1]
        # The foot dwells through the first portion of each beat.
        f = ramp(t, start + .37*(end-start), end)
        xy = steps[i-1] + f*(steps[i]-steps[i-1])
        return np.r_[xy, .075 + .045*sin(np.pi*f)]

    def update(self, target, elapsed):
        direction = 1 if target == 'sit' else -1
        self.time = float(np.clip(self.time + direction*max(0., elapsed), 0., DURATION))
        body, slide = sample(self.time)
        if self.last_pose != self.time:
            self.pose(body, slide)
            self.last_pose = self.time
        return (DESK @ body).T.tolist(), (DESK @ placement(y=slide)).T.tolist()

    def pose(self, body, slide):
        t = self.time
        inverse = np.linalg.inv(body)
        grip = ramp(t, .3, 1.15)*(1-ramp(t, 1.95, 2.4))
        seated = ramp(t, 4.55, 5.55)
        lean = 12*grip + 18*seated + 9*sin(np.pi*seated)
        torso = Rotation.from_euler('x', lean, degrees=True)
        neutral = Rotation.identity()
        rotations = {}

        def set_bone(name, parent_delta, world_delta):
            basis = self.basis[name]
            rotations[name] = (self.local[name] * basis.inv() * parent_delta.inv() *
                               world_delta * basis).as_quat()

        def limb(upper, lower, tip, origin, target, pole, parent):
            # Two-link IK with a bend pole. The intermediate twist bones inherit
            # the rotations of their segments, preserving the mesh weights.
            first = self.bind[lower]-self.bind[upper]
            second = self.bind[tip]-self.bind[lower]
            a, b = np.linalg.norm(first), np.linalg.norm(second)
            axis = unit(target-origin)
            d = np.clip(np.linalg.norm(target-origin), abs(a-b)+1e-5, a+b-1e-5)
            forward = (a*a-b*b+d*d)/(2*d)
            bend = unit(pole-axis*(pole@axis))
            joint = axis*forward + bend*np.sqrt(max(0, a*a-forward*forward))
            upper_delta = align(first, joint)
            lower_delta = align(second, axis*d-joint)
            set_bone(upper, parent, upper_delta)
            set_bone(lower, upper_delta, lower_delta)
            if lower.startswith("lowerleg01."):
                cap = lower.replace("lowerleg01.", "kneecap.")
                half_bend = (upper_delta.inv() * lower_delta) ** .5
                set_bone(cap, upper_delta, upper_delta * half_bend)
            return lower_delta

        set_bone('spine05', neutral, torso)
        set_bone('head', torso, Rotation.from_euler('x', 15*grip+22*seated, degrees=True))
        for side, sign in (('L', 1), ('R', -1)):
            suffix = '.'+side
            thigh, shin, foot = (n+suffix for n in ('upperleg01', 'lowerleg01', 'foot'))
            ankle = (inverse @ np.r_[self.ankle(t, side), 1])[:3]
            lower = limb(thigh, shin, foot, self.bind[thigh], ankle, np.array((0., -1., 0.)), neutral)
            set_bone(foot, lower, neutral)

            arm, forearm, wrist = (n+suffix for n in ('upperarm01', 'lowerarm01', 'wrist'))
            spine = self.bind['spine05']
            shoulder = spine + torso.apply(self.bind[arm]-spine)
            hand = np.array((sign*.31, -.10, 1.18))
            if side == 'L':
                handle = (inverse @ (.06, -1.155+slide, 1.157, 1))[:3]
                hand += grip*(handle-hand)
            # Rest forearms forward while reading, just above the arm pads.
            working = (inverse @ (-.10-sign*.16, -.45, .76, 1))[:3]
            hand += seated*(working-hand)
            forearm_delta = limb(arm, forearm, wrist, shoulder, hand, np.array((sign*.65, .8, -.3)), torso)
            if side == 'L':
                # Lay the palm across the headrest and curl the fingers over its front edge.
                knuckle = self.bind['finger3-1.L'] - self.bind[wrist]
                across = inverse[:3, :3] @ np.array((-.03, .07, -.025))
                turn = align(forearm_delta.apply(knuckle), across)
                palm = Rotation.from_rotvec(grip*turn.as_rotvec()) * forearm_delta
                set_bone(wrist, forearm_delta, palm)
                for finger in range(2, 6):
                    proximal, middle = (f'finger{finger}-{joint}.L' for joint in (1, 2))
                    direction = palm.apply(self.bind[middle]-self.bind[proximal])
                    curl = align(direction, np.array((0., 0., -1.)))
                    set_bone(proximal, palm, Rotation.from_rotvec(.65*grip*curl.as_rotvec()) * palm)

        for rig in self.rigs:
            for name, rotation in rotations.items():
                pose = rig.joint_pose(name)
                pose.rotation = rotation
                rig.set_joint_pose(name, pose)
