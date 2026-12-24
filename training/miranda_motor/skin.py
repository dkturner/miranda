"""Adapt the supplied Miranda skin to named Hotfish rigid-body poses.

All input poses are world-space xyz + xyzw. Matrices passed back to Hotfish are
column-major. No animation commands or kinematics feed the simulator.
"""

import json
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def _bind_data(skeleton):
    """Compute the Blender bind transforms from the original joint pose and parent frame."""
    matrices = []
    for i, (name, parent, fixed) in enumerate(
        zip(
            skeleton.joint_names,
            skeleton.joint_parents,
            skeleton.joint_parent_transforms,
            strict=True,
        )
    ):
        pose = skeleton.joint_pose(i)
        local = Rotation.from_quat(pose.rotation)
        transform = np.eye(4)
        transform[:3, :3] = local.as_matrix() @ np.diag(pose.scale)
        transform[:3, 3] = pose.translation
        world = np.asarray(fixed).T @ transform
        if parent >= 0:
            world = matrices[parent] @ world
        matrices.append(world)
        yield name, world, local, np.asarray(pose.translation), transform


def landmarks(skeleton):
    """Return a JSON-serialisable map of all bind-space bone origins, in metres."""
    return {name: world[:3, 3].tolist() for name, world, *_ in _bind_data(skeleton)}


@contextmanager
def headless_skeleton(asset):
    """Load bind transforms without a window or a draw submission."""
    from hotfish import direct, pyscene

    if not Path(asset).is_file():
        raise FileNotFoundError(asset)
    device = direct.Device(graphics=True)
    try:
        scene = pyscene.Scene()
        avatar = scene.load_blender(Path(asset))
        render_pass = device.add_render_pass(device.allocate_image(32, 32))
        graph, _ = scene.create_drawables(device, [avatar], render_pass)
        if graph.rig_count(0) == 0:
            raise ValueError(f"No skinned avatar in {asset}")
        yield device, graph.rig(0, 0)
    finally:
        device.wait_idle()


def extract(asset):
    """Read bone positions from the Blender file without opening a window."""
    with headless_skeleton(asset) as (_, skeleton):
        return landmarks(skeleton)


class Skin:
    def __init__(self, rig, skeletons):
        if not skeletons:
            raise ValueError("Expected a skinned Miranda avatar")
        self.skeletons = skeletons
        self.bones = {}
        self.bind = {}
        for name, matrix, local, translation, transform in _bind_data(skeletons[0]):
            self.bind[name] = matrix[:3, 3]
            basis = Rotation.from_matrix(matrix[:3, :3])
            inv_parent = transform[:3, :3] @ np.linalg.inv(matrix[:3, :3])
            self.bones[name] = local * basis.inv(), basis, translation, inv_parent

        self.centers = np.asarray(rig.centers)
        self.inv_rest = Rotation.from_quat(rig.quats).inv()
        self.links = []
        index = {name: i for i, name in enumerate(rig.names)}
        self.pelvis = index["pelvis"]
        chest = index["torso"]
        self.links.append(("spine05", self.pelvis, chest))
        self.links.append(("neck01", chest, index["neck01"]))
        self.links.append(("head", index["neck01"], index["head"]))
        # Drive the end of each group of serial axes. Shoulder elevation and
        # flexion rotate the humerus about its socket, leaving the clavicle at rest.
        for side in (".L", ".R"):
            for root, bones in (
                (self.pelvis, ("upperleg01", "lowerleg01", "foot", "toe1-1")),
                (chest, ("upperarm01", "lowerarm01", "wrist")),
            ):
                parent = root
                for base in bones:
                    bone = base + side
                    if bone in index:
                        child = index[bone]
                        self.links.append((bone, parent, child))
                        parent = child
            for finger in ("finger1-1", "finger3-1"):
                bone = finger + side
                if bone in index:
                    self.links.append((bone, index["wrist" + side], index[bone]))
        missing = [bone for bone, _, _ in self.links if bone not in self.bones]
        if missing:
            raise ValueError(f"Missing Blender bones {missing}")
        recorded = json.loads(Path(__file__).with_name("landmarks.json").read_text())
        for name, _, _ in self.links:
            if name in recorded and np.linalg.norm(self.bind[name] - recorded[name]) > 0.003:
                raise ValueError(f"{name} differs from the packaged rig by more than 3 mm")

    def _set(self, name, delta, offset):
        left, right, translation, inv_parent = self.bones[name]
        rotation = (left * delta * right).as_quat()
        shift = translation + inv_parent @ offset
        for skeleton in self.skeletons:
            pose = skeleton.joint_pose(name)
            pose.rotation, pose.translation = rotation, shift
            skeleton.set_joint_pose(name, pose)

    def _spine(self, bend, shift):
        pivot = self.bind["spine05"]
        prev_point = prev_anchor = pivot
        prev = Rotation.identity()
        for name, fraction in (("spine05", 0.4), ("spine04", 0.75), ("spine03", 1.0)):
            anchor = self.bind[name]
            part = bend**fraction
            point = pivot + shift + part.apply(anchor - pivot)
            expected = prev_point + prev.apply(anchor - prev_anchor)
            self._set(name, prev.inv() * part, prev.inv().apply(point - expected))
            prev_point, prev_anchor, prev = point, anchor, part

    def drive(self, poses):
        """Skin all layers and return the render-space floating pelvis matrix."""
        bodies = poses[: len(self.centers)]
        rot = Rotation.from_quat(bodies[:, 3:7]) * self.inv_rest
        for bone, parent, child in self.links:
            relative = rot[parent].inv() * rot[child]
            anchor = self.bind[bone]
            expected = bodies[parent, :3] + rot[parent].apply(anchor - self.centers[parent])
            actual = bodies[child, :3] + rot[child].apply(anchor - self.centers[child])
            offset = rot[parent].inv().apply(actual - expected)
            if bone == "spine05":
                self._spine(relative, offset)
                continue
            self._set(bone, relative, offset)
            if bone.startswith("lowerleg01."):
                self._set("kneecap." + bone[-1], relative**0.5, offset)
            if bone.startswith("finger3-1."):
                # The four fingers share one physical pad. Rotate the other three
                # about their own roots rather than moving all knuckles together.
                for i in (2, 4, 5):
                    self._set(f"finger{i}-1.{bone[-1]}", relative, np.zeros(3))
        root = self.pelvis
        world = np.eye(4)
        world[:3, :3] = rot[root].as_matrix()
        world[:3, 3] = bodies[root, :3] - rot[root].apply(self.centers[root])
        return world.T.tolist()
