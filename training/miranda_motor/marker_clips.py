"""Generate world-space training markers by FK of joint-limited synthetic IK clips."""
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from .gait import _leg, _smooth, gait_root, gait_targets
from .hands import GRIP_Z
from .muscle import DT
from .reach import grasp_targets
from .tasks import STAND, CROUCH, WALK, RUN, GRASP
from .transfer import REACH

STAIRS, LOOK = 6, 7
# Stair fronts are distances along Miranda's forward (-Y) axis, in metres.
TREADS = ((0.23, 0.40, 0.055), (0.63, 0.40, 0.11), (1.03, 0.80, 0.165))
STAIR_X = 4.0


MARKER_COUNT = 20
LOOKAHEAD_TICKS = (round(.100 / DT), round(.250 / DT))
LOOKAHEAD_NAMES = ("foot.L", "foot.R", "pelvis")
SETTLE_TICKS = round(.1 / DT)
STAND_LOWER_SECONDS = .8

# Mean angles (rad) after four seconds under gravity with the torso fixed
# and both arms fully released in Hotfish, clipped to the hinge limits.
RELAXED_ARM = {
    "shoulder01": .597, "upperarm01": .194, "lowerarm01": .150,
    "wrist": .067, "finger1-1": .340, "finger3-1": -.400,
}


def settled_ticks(targets):
    """One flag per transition with 100 ms of stationary targets from its start.

    Include the transition being scored. The remaining lookahead distinguishes
    a hold from a brief pause. Clip endpoints repeat their last target.
    """
    delta = targets[:, 1:] - targets[:, :-1]
    # Allow a micrometre of rounding error in world-space positions.
    still = delta.square().sum(-1).amax(-1) <= 1.e-12
    return still.unfold(1, SETTLE_TICKS, 1).all(-1)


def target_motion(frames):
    """World-space displacements of requested sites from the next-tick target."""
    return (frames[:, 1:] - frames[:, :1]).flatten(1, 2)


def grip_apertures(xyz):
    """Separation of opposing inner finger-pad faces, left then right, in metres."""
    return torch.linalg.vector_norm(xyz[..., 16:18, :] - xyz[..., 18:20, :], dim=-1)


class Landmarks:
    def __init__(self, rig):
        sites = []
        for label, body, bone in (("foot", "foot", "foot"), ("knee", "lowerleg01", "lowerleg01"),
                                  ("hand", "wrist", None), ("elbow", "lowerarm01", "lowerarm01"),
                                  ("shoulder", "upperarm01", "upperarm01")):
            for side in (".L", ".R"):
                i = rig.names.index(body + side)
                sites.append((label + side, i, rig.bind[bone + side] if bone else rig.centers[i]))
        sites += [("pelvis", 0, rig.centers[0]),
                  ("nose", rig.names.index("head"), (rig.bind["levator06.L"] + rig.bind["levator06.R"]) / 2)]
        # Keep the twelve original sites first for checkpoint compatibility.
        # Select points on the actual collision boxes in their local frames.
        for label, body in (("heel", "ankle_frame"), ("forefoot", "toe1-1"),
                            ("thumb_tip", "finger1-1"), ("finger_tip", "finger3-1")):
            for side in (".L", ".R"):
                i = rig.names.index(body + side)
                half = .5 * np.asarray(rig.sizes[i])
                if label in ("heel", "forefoot"):
                    local = [0., half[1] if label == "heel" else -half[1], -half[2]]
                else:
                    inward = 1. if (label == "thumb_tip") == (side == ".L") else -1.
                    local = [inward * half[0], 0., half[2] - GRIP_Z]
                point = rig.centers[i] + Rotation.from_quat(rig.quats[i]).apply(local)
                sites.append((label + side, i, point))
        self.names, indices, points = zip(*sites)
        self.lookahead_sites = tuple(self.names.index(name) for name in LOOKAHEAD_NAMES)
        self.bodies = np.asarray(indices)
        self.bind = np.asarray(points)
        self.local = Rotation.from_quat(np.array(rig.quats)[self.bodies]).inv().apply(
            self.bind - np.array(rig.centers)[self.bodies])

    def forward(self, rig, q, root_delta):
        n = len(q)
        rot = np.tile(np.eye(3), (n, rig.human, 1, 1))
        shift = np.zeros((n, rig.human, 3))
        shift[:, 0] = root_delta
        for j, (_, p, c) in enumerate(rig.joints):
            a = rig.anchors[j]
            rot[:, c] = rot[:, p] @ Rotation.from_rotvec(q[:, j, None] * rig.axes[j]).as_matrix()
            shift[:, c] = shift[:, p] + (rot[:, p] - rot[:, c]) @ a
        return (rot[:, self.bodies] @ self.bind[..., None])[..., 0] + shift[:, self.bodies]


def stair_pose(rig, t, d, q):
    # Alternate planted feet. Each landing is at the centre of a physical tread.
    targets = [front + 0.2 for front, _, _ in TREADS]
    landings = list(zip(targets, [v[2] for v in TREADS])) + [(targets[-1], TREADS[-1][2])]
    feet = np.zeros((len(t), 2, 2))  # forward displacement and height
    previous = np.zeros((2, 2))
    swing = np.zeros((len(t), 2))
    for i, (forward, height) in enumerate(landings):
        side = i % 2
        u = np.clip((t - 0.3 - i * (0.82 - 0.12*d)) / (0.82 - 0.12*d), 0, 1)
        ankle = rig.bind["foot" + (".L", ".R")[side]]
        goal = np.array([forward + ankle[1], height])
        feet[:, side] += _smooth(u)[:, None] * (goal - previous[side])
        swing[:, side] += 0.13 * np.sin(np.pi * u)**2
        previous[side] = goal
    mid = feet.mean(axis=1)
    root = np.column_stack((0*t, -mid[:, 0], mid[:, 1] - 0.13*_smooth(t/0.4)))
    for i, side in enumerate((".L", ".R")):
        _leg(rig, q, side, (1, -1)[i], feet[:, i, 0] + root[:, 1], 0.,
             feet[:, i, 1] + swing[:, i] - root[:, 2], 0.)
    return root


def animation_pose(rig, skill, level, *, balance=True):
    cached_walk = getattr(rig, "_balanced_walk_clips", {})
    if skill == WALK and balance and level in cached_walk:
        q, root = cached_walk[level]
        return q.copy(), root.copy()
    seconds = (1.5+4.5*level, 3+2*level, 4+3*level, 4+3*level, 3+3*level, 3., 5., 4.)[skill]
    t = np.arange(round(seconds/DT) + 1) * DT
    phase = t / seconds
    d = np.full_like(t, level)
    q = np.zeros((len(t), len(rig.joints)))
    root = np.zeros((len(t), 3))
    if skill in (WALK, RUN):
        from .walking_support import balance_walk, walking_clock

        clock = walking_clock(t, level) if skill == WALK else t
        q = gait_targets(rig, clock, d, skill == RUN)
        root = gait_root(clock, d, skill == RUN)
        if skill == WALK and balance:
            q, root = balance_walk(rig, q, root, clock, level)
    elif skill == STAIRS:
        root = stair_pose(rig, t, level, q)
    elif skill in (GRASP, REACH):
        q, _ = grasp_targets(rig, t, d, -(0.0535*level if skill == GRASP else 0.10 + 0.06*level))
    elif skill == CROUCH:
        drop = (0.08 + 0.28*d) * _smooth((phase-0.08)/0.28) * _smooth((0.88-phase)/0.24)
        root[:, 2] = -drop
        root[:, 1] = 0.28*drop
        for side, sign in ((".L", 1), (".R", -1)):
            _leg(rig, q, side, sign, root[:, 1], 0., drop, 0.)
        q[:, rig.index("spine05")] = drop * 0.65
    elif skill == LOOK:
        # Aim from the head pivot at a moving point in front of the body.
        sweep = np.sin(2*np.pi*phase) * _smooth(t/0.35)
        x = (0.45 + 0.72*level)*sweep
        z = (0.14 + 0.28*level)*np.sin(4*np.pi*phase)
        q[:, rig.index("head")] = np.arctan2(x, 1.0)
        q[:, rig.index("neck01")] = -np.arctan2(z, np.hypot(1.0, x))
    if skill == STAND:
        blend = _smooth(t / STAND_LOWER_SECONDS)
        for side in (".L", ".R"):
            for joint, angle in RELAXED_ARM.items():
                q[:, rig.index(joint + side)] = angle * blend
    elif skill in (CROUCH, STAIRS, LOOK):
        for side in (".L", ".R"):
            q[:, rig.index("shoulder01" + side)] = 0.49*_smooth(t/0.8)
    lo, hi = np.asarray(rig.limits).T
    q = np.clip(q, lo, hi)
    if skill == WALK and balance:
        cached_walk[level] = (q.copy(), root.copy())
        rig._balanced_walk_clips = cached_walk
    return q, root


def animation(rig, sites, skill, level):
    return sites.forward(rig, *animation_pose(rig, skill, level)).astype(np.float32)
