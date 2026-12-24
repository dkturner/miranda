"""Build the articulated Hotfish world from measured Miranda landmarks and inertia."""

import json
from pathlib import Path

import numpy as np
from hotfish import physics as ph
from scipy.spatial.transform import Rotation

HOME = Path(__file__).resolve().parent
FLOOR = -0.008931


class Rig:
    def __init__(self, with_hands=True):
        spec = json.loads((HOME / "miranda.json").read_text())
        self.bind = {
            k: np.array(v) for k, v in json.loads((HOME / "landmarks.json").read_text()).items()
        }
        g = spec["rig_geometry"]
        self.names = list(g["parts"])
        self.centers = list(np.array(g["centers"]))
        self.quats = list(np.array(g["orientations"]))
        self.sizes = list(2 * np.array(g["half_sizes"]))
        self.masses = list(g["mass_kg"])
        self.friction = [0.9] * len(self.names)
        self.com = list(np.array(g["local_com"]))
        self.inertias = list(np.array(g["inertia"]))
        self.joints = [tuple(j) for j in g["joints"]]
        self.axes = list(np.array(spec["axes"]))
        self.anchors = list(np.array(spec["anchors"]))
        self.limits = [tuple(h["limits"]) for h in spec["hinges"]]
        self.caps = [h["cap"] for h in spec["hinges"]]
        self.neutral = [h["neutral"] for h in spec["hinges"]]
        self.soles = np.asarray(g["soles"], dtype=int)
        self.support = None
        self.object_id = None
        # Keep only the anatomical neighbours filtered. Slabs of a single
        # anatomical segment share inertia and must not collide with one another.
        groups = [[0], [1, 2, 3]]
        edges = [(0, 1)]
        for suffix in [".L", ".R"]:
            ix = lambda n: self.names.index(n + suffix)
            start = len(groups)
            groups.extend(
                [
                    [ix(x) for x in ("upperleg01", "hip_abduction", "hip_rotation")],
                    [ix("lowerleg01")],
                    [ix(x) for x in ("foot", "ankle_frame", "toe1-1")],
                    [ix("shoulder01")],
                    [ix("upperarm01")],
                    [ix("lowerarm01")],
                ]
            )
            edges.extend(
                [
                    (0, start),
                    (start, start + 1),
                    (start + 1, start + 2),
                    (1, start + 3),
                    (start + 3, start + 4),
                    (start + 4, start + 5),
                ]
            )
            # Two upper arm rotations about a common socket. The former medial
            # pivot rotated the entire humerus collider into the ribs.
            j = self.index("shoulder01" + suffix)
            self.anchors[j] = self.bind["upperarm01" + suffix].copy()
            np.testing.assert_allclose(
                self.anchors[self.index("lowerarm01" + suffix)],
                self.bind["lowerarm01" + suffix],
                atol=1e-5,
            )
        self.exclude = {
            tuple(sorted((a, b))) for group in groups for a in group for b in group if a != b
        }
        for p, c in edges:
            self.exclude.update((a, b) for a in groups[p] for b in groups[c])
        if with_hands:
            from . import hands

            hands.extend(self)
        self.human = self.object_id if self.object_id is not None else len(self.names)
        assert len(set(self.names)) == len(self.names)
        assert self.human == len(self.joints) + 1
        self.height = float(self.centers[0][2] - FLOOR)
        self.pivot = 0.5 * (self.bind["foot.L"] + self.bind["foot.R"])

    def index(self, name):
        return [j[0] for j in self.joints].index(name)

    def box(self, name, center, size, mass, quat=(0, 0, 0, 1), friction=0.9):
        self.names.append(name)
        self.centers.append(np.asarray(center, dtype=float))
        self.sizes.append(np.asarray(size, dtype=float))
        self.quats.append(np.asarray(quat, dtype=float))
        self.masses.append(float(mass))
        self.friction.append(float(friction))
        self.com.append(np.zeros(3))
        sq = np.square(size)
        self.inertias.append(mass * (sq.sum() - sq) / 12)
        return len(self.names) - 1

    def hinge(self, name, parent, child, anchor, axis, limits, cap, neutral=0.0):
        self.joints.append((name, parent, child))
        self.anchors.append(np.asarray(anchor))
        self.axes.append(np.asarray(axis))
        self.limits.append(tuple(limits))
        self.caps.append(cap)
        self.neutral.append(neutral)
        return len(self.joints) - 1

    def table(self, center, size):
        self.support = (np.array(center), np.array(size))

    def build(self):
        m = ph.Model()
        self.handles = []
        for i, size in enumerate(self.sizes):
            props = ph.MassProperties(self.masses[i], self.inertias[i], center=self.com[i])
            self.handles.append(
                m.add_rigid(
                    ph.Box(size),
                    mass_properties=props,
                    pose=ph.Pose(self.centers[i], self.quats[i]),
                    contact=ph.ContactMaterial(friction=self.friction[i]),
                )
            )
        self.table_id = None
        if self.support:
            center, size = self.support
            self.table_id = m.add_kinematic(
                ph.Box(size), position=center, contact=ph.ContactMaterial(friction=0.9)
            )
        m.add_static(
            ph.Plane(), position=(0.0, 0.0, FLOOR), contact=ph.ContactMaterial(friction=0.96)
        )
        seen = set()
        for j, (name, p, c) in enumerate(self.joints):
            hinge = m.add_joint(
                ph.JointType.HINGE,
                self.handles[p],
                self.handles[c],
                self.anchors[j],
                self.axes[j],
                self.limits[j],
                settings=settings(name),
            )
            if m.add_motor(hinge, float(self.caps[j])) != j:
                raise RuntimeError("Motor order differs from hinge schema")
            seen.add(tuple(sorted((p, c))))
        # Three serial lumbar rotations share one pivot. This constraint closes
        # translation at that point while exerting no angular moment.
        m.add_joint(
            ph.JointType.FIXED,
            self.handles[0],
            self.handles[1],
            self.anchors[0],
            settings=ph.JointSettings(
                stiffness=1.8e6, damping=850, angular_stiffness=0, angular_damping=0
            ),
        )
        seen.add((0, 1))
        # Coincident-axis hinge chains describe ball/universal joints. Enforce
        # their common centre across the endpoints, preserving free rotation.
        for side in (".L", ".R"):
            for first, last in (
                ("hip_abduction", "upperleg01"),
                ("foot", "ankle_roll"),
                ("shoulder01", "upperarm01"),
            ):
                i, j = self.index(first + side), self.index(last + side)
                a, b = self.joints[i][1], self.joints[j][2]
                np.testing.assert_allclose(self.anchors[i], self.anchors[j], atol=1e-5)
                m.add_joint(
                    ph.JointType.FIXED,
                    self.handles[a],
                    self.handles[b],
                    self.anchors[i],
                    settings=ph.JointSettings(
                        stiffness=1.8e6, damping=700.0, angular_stiffness=0.0, angular_damping=0.0
                    ),
                )
                seen.add(tuple(sorted((a, b))))
        ignore = ph.JointSettings(stiffness=0, damping=0, angular_stiffness=0, angular_damping=0)
        for a, b in sorted({tuple(sorted(pr)) for pr in self.exclude} - seen):
            m.add_joint(
                ph.JointType.FIXED,
                self.handles[a],
                self.handles[b],
                self.centers[a],
                settings=ignore,
            )
        self.model = m
        return m

    def start(self, pitch, lateral):
        # Tilt about ankles with planted soles. Lateral challenge is an initial
        # velocity, never a stabilising force. Coordinates are X left, -Y forward.
        turn = Rotation.from_rotvec([float(pitch), 0.0, 0.0])
        pos = np.array(self.centers)
        quat = np.array(self.quats)
        omega = np.array([0.0, lateral, 0.0])
        mov = np.ones(len(pos), dtype=bool)
        mov[self.soles.flatten()] = False
        mov[self.human :] = False
        pos[mov] = turn.apply(pos[mov] - self.pivot) + self.pivot
        quat[mov] = (turn * Rotation.from_quat(quat[mov])).as_quat()
        vel = np.zeros_like(pos)
        spin = np.zeros_like(pos)
        coms = pos + Rotation.from_quat(quat).apply(self.com)
        vel[mov] = np.cross(omega, coms[mov] - self.pivot)
        spin[mov] = omega
        return pos, quat, vel, spin


def settings(name):
    if name.startswith("spine"):
        param = 1.8e6, 850.0, 65000.0, 225.0
    elif name.startswith("lowerleg"):
        param = 1.8e6, 600.0, 48000.0, 75.0
    elif name.startswith("finger"):
        param = 40000.0, 30.0, 35.0, 0.09
    elif name.startswith("wrist"):
        param = 90000.0, 70.0, 250.0, 1.0
    else:
        param = 180000.0, 260.0, 2400.0, 14.0
    return ph.JointSettings(
        stiffness=param[0], damping=param[1], angular_stiffness=param[2], angular_damping=param[3]
    )
