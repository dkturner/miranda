"""Bind-space landmarks and skinning for Miranda's articulated physics proxy."""
from pathlib import Path

import numpy as np
from hotfish import pyscene
from scipy.spatial.transform import Rotation

ASSET = Path(__file__).resolve().parents[1] / "app/assets/miranda.blend"


class Skeleton:
    def __init__(self, rig):
        self.bind = {}
        self.basis = {}
        self.local = {}
        self.translation = {}
        self.to_parent_frame = {}
        matrices = []
        for i, (name, parent, fixed) in enumerate(zip(rig.joint_names, rig.joint_parents,
                                                      rig.joint_parent_transforms)):
            pose = rig.joint_pose(i)
            local = Rotation.from_quat(pose.rotation)
            joint = np.eye(4)
            joint[:3, :3] = local.as_matrix() @ np.diag(pose.scale)
            joint[:3, 3] = pose.translation
            world = np.asarray(fixed).T @ joint
            if parent >= 0:
                world = matrices[parent] @ world
            matrices.append(world)
            self.bind[name] = world[:3, 3].copy()
            self.basis[name] = Rotation.from_matrix(world[:3, :3])
            self.local[name] = local
            self.translation[name] = np.asarray(pose.translation)
            self.to_parent_frame[name] = joint[:3,:3] @ np.linalg.inv(world[:3,:3])

    def _pose_bone(self, rigs, bone, relative, offset):
        basis = self.basis[bone]
        rotation = (self.local[bone] * basis.inv() * relative * basis).as_quat()
        translation = self.translation[bone] + self.to_parent_frame[bone] @ offset
        for rig in rigs:
            pose = rig.joint_pose(bone)
            pose.rotation = rotation
            pose.translation = translation
            rig.set_joint_pose(bone, pose)

    def _pose_spine(self, rigs, bend, offset):
        # Express the three skin pivots in the pelvis frame. The upper lumbar
        # pivot reaches the rigid chest transform, so head and shoulders still
        # follow the solver. Each bone receives only its share of the total bend.
        waist = self.bind["spine05"]
        previous_anchor = previous_position = waist
        previous_rotation = Rotation.identity()
        for bone, fraction in (("spine05", .4), ("spine04", .75), ("spine03", 1.)):
            anchor = self.bind[bone]
            rotation = bend ** fraction if fraction < 1. else bend
            position = waist + offset + rotation.apply(anchor-waist)
            predicted = previous_position + previous_rotation.apply(anchor-previous_anchor)
            self._pose_bone(rigs, bone, previous_rotation.inv()*rotation,
                            previous_rotation.inv().apply(position-predicted))
            previous_anchor, previous_position, previous_rotation = anchor, position, rotation

    def drive(self, body, poses, rigs):
        # The root drawable carries the floating pelvis. Intermediate twist bones
        # retain their bind pose and inherit the nearest driven bone's rotation.
        deltas = Rotation.from_quat(poses[:, 3:]) * body.rest_rotation.inv()
        # Endpoint rotations compose all serial axes sharing a skin bone.
        for bone, parent, child in body.skin_joints:
            relative = deltas[parent].inv() * deltas[child]
            # Compliant joints shorten under load. Place each skin joint at the
            # simulated child anchor so the soles stay with their contact bodies.
            anchor = self.bind[bone]
            predicted = poses[parent,:3] + deltas[parent].apply(anchor-body.centers[parent])
            actual = poses[child,:3] + deltas[child].apply(anchor-body.centers[child])
            offset = deltas[parent].inv().apply(actual-predicted)
            if bone == "spine05" and body.spine_settings:
                self._pose_spine(rigs, relative, offset)
                continue
            self._pose_bone(rigs, bone, relative, offset)
            if bone.startswith("lowerleg01."):
                # The patella shares the shin pivot and follows half its bend and displacement.
                cap = bone.replace("lowerleg01.", "kneecap.")
                self._pose_bone(rigs, cap, relative ** .5, .5 * offset)
        matrix = np.eye(4)
        matrix[:3, :3] = deltas[0].as_matrix()
        matrix[:3, 3] = poses[0, :3] - matrix[:3, :3] @ body.centers[0]
        return matrix.T.tolist()


def load_landmarks(device):
    scene = pyscene.Scene()
    avatar = scene.load_blender(ASSET)
    target = device.allocate_image(32, 32)
    render_pass = device.add_render_pass(target)
    graph, _ = scene.create_drawables(device, [avatar], render_pass)
    return Skeleton(graph.rig(0, 0)).bind
