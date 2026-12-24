"""A local joint-coordinate map and its virtual-work transpose."""

import numpy as np
import torch
from scipy.spatial.transform import Rotation


class Retarget:
    def __init__(self, kin, source, rig):
        names = kin.independent_names
        self.matrix = torch.zeros(len(names), len(rig.joints))
        self.bind = kin.qpos0[kin.independent_cols].clone()
        self.base = torch.tensor(source.qpos0[3:7].copy(), dtype=torch.float32)
        self.height = float(source.qpos0[2])
        self.scale = self.height / rig.height

        def link(src, dst, sign, rest=0.0):
            i = names.index(src)
            self.matrix[i, rig.index(dst)] = sign
            self.bind[i] = rest

        # Miranda faces -Y with +X to her left. The source faces +X with +Y left.
        link("flex_extension", "spine05", -1)
        link("lat_bending", "spine_roll", -1)
        link("axial_rotation", "spine_twist", 1)
        for side in ("l", "r"):
            suffix = "." + side.upper()
            def segment(a, b):
                return rig.bind[b + suffix] - rig.bind[a + suffix]
            thigh = segment("upperleg01", "lowerleg01")
            shin = segment("lowerleg01", "foot")
            upper = segment("upperarm01", "lowerarm01")
            fore = segment("lowerarm01", "wrist")
            hip = np.arctan2(-thigh[1], -thigh[2])
            knee = hip + np.arctan2(shin[1], -shin[2])
            elbow = np.arccos(np.clip(upper @ fore / np.linalg.norm(upper) / np.linalg.norm(fore), -1, 1))
            for src, dst, sign, rest in (
                ("hip_flexion", "upperleg01", -1, hip),
                ("hip_adduction", "hip_abduction", -1, -np.arctan2(abs(thigh[0]), -thigh[2])),
                ("hip_rotation", "hip_rotation", -1, 0),
                ("knee_angle", "lowerleg01", 1, knee),
                ("ankle_angle", "foot", -1, knee - hip),
                ("subtalar_angle", "ankle_roll", 1, 0),
                ("mtp_angle", "toe1-1", 1, 0),
                ("elbow_flex", "lowerarm01", -1, elbow),
                ("deviation", "wrist", -1, 0),
            ):
                link(src + "_" + side, dst + suffix, sign, rest)

            # The source shoulder uses plane of elevation, elevation and axial
            # rotation. Linearise its coupled humerus rotation at Miranda's A-pose.
            ix = [names.index(n + "_" + side) for n in ("elv_angle", "shoulder_elv", "shoulder_rot")]
            self.bind[ix[1]] = float(np.arctan2(abs(upper[0]), -upper[2]))
            poses = self.bind.repeat(4, 1)
            poses[1:, ix] += 0.001 * torch.eye(3)
            fk = kin.forward(torch.zeros(4, 3), self.base.expand(4, -1), kin.expand(poses))
            body = kin.body_index(["humerus_" + side]).item()
            frames = Rotation.from_matrix(fk["xmat"][:, body].numpy())
            jac = (frames[1:] * frames[0].inv()).as_rotvec().T / 0.001
            dst = [rig.index(n + suffix) for n in ("shoulder01", "upperarm01")]
            axes = self.vector(torch.tensor(np.array(rig.axes)[dst])).numpy().T
            self.matrix[np.ix_(ix, dst)] = torch.from_numpy(np.linalg.lstsq(jac, axes, rcond=0.03)[0]).float()

    @staticmethod
    def vector(v):
        return torch.stack((-v[..., 1], v[..., 0], v[..., 2]), dim=-1)

    def angles(self, joints):
        return self.bind + joints @ self.matrix.T
