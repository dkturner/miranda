"""Physical training starts sampled from the balanced walking animation."""
import numpy as np
from scipy.spatial.transform import Rotation

from .marker_clips import animation_pose
from .muscle import DT
from .tasks import WALK
from .walking_support import link_frames


class StrideStarts:
    def __init__(self, rig, *, pose=None):
        self.angles, root = animation_pose(rig, WALK, 0.) if pose is None else pose
        self.rates = np.gradient(self.angles, DT, axis=0)
        self.positions, rotations = link_frames(rig, self.angles, root)
        n, bodies = rotations.shape[:2]
        self.quats = Rotation.from_matrix(rotations.reshape(-1, 3, 3)).as_quat().reshape(n, bodies, 4)
        centers = self.positions + (rotations @ np.asarray(rig.com[:bodies])[..., None])[..., 0]
        self.vel = np.gradient(centers, DT, axis=0)
        # Hotfish accepts world COM velocity and world angular velocity.
        change = rotations[2:] @ rotations[:-2].swapaxes(-1, -2)
        omega = Rotation.from_matrix(change.reshape(-1, 3, 3)).as_rotvec().reshape(n-2, bodies, 3)/(2*DT)
        self.spin = np.pad(omega, ((1, 1), (0, 0), (0, 0)), mode="edge")

    def states(self, frames):
        return tuple(field[frames] for field in (self.positions, self.quats, self.vel, self.spin))
