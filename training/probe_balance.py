"""Stage 2 physical exit fixtures. Run with python -m training.probe_balance."""
import json

import numpy as np
import torch
from hotfish import direct, physics
from scipy.spatial.transform import Rotation

from .body import Body, Standing
from .learn import training_device
from .rig import load_landmarks


@torch.no_grad()
def placement(device, bind, place):
    body = Body(bind, ground_height=-1.)
    # An external support holds the pelvis while both legs hang free of the floor.
    body.model.add_joint(physics.JointType.FIXED, None, body.handles[0], body.centers[0],
                         settings=physics.JointSettings(stiffness=1800000, damping=600,
                                                        angular_stiffness=48000, angular_damping=75))
    axes = [h.name for h in body.hinges]
    measured = [name for name in axes if name.startswith(("hip_", "ankle_roll", "toe1-1", "spine_"))]
    env = Standing(device, body, len(measured)+1, place, reflexes=False)
    excitation = torch.full_like(env.activation, .25)
    for lane, name in enumerate(measured, 1):
        j = axes.index(name)
        excitation[lane, 2*j:2*j+2] = env.constant([1., 0.])
    initial = env.poses[:, 0, :3].clone()
    for _ in range(12):
        env.step(excitation)
    feet = (env.previous_feet[..., :2] - env.poses[:, :1, :2]) @ env.heading
    displacement = (feet - feet[:1])[:, :, 0]
    return dict(mass_kg=float(body.masses.sum()), axes=len(axes), duration_seconds=.2,
                pelvis_travel_m=(env.poses[:, 0, :3]-initial).norm(dim=1).max().item(),
                maximum_foot_load_N=env.contacts.max().item(),
                foot_x_change_m={name: displacement[i].tolist() for i, name in enumerate(measured, 1)
                                 if name.startswith("hip_abduction")},
                motion_rad={name: (env.joint[i, axes.index(name), 0]-env.joint[0, axes.index(name), 0]).item()
                            for i, name in enumerate(measured, 1)})


@torch.no_grad()
def contact_trials(device, bind, place):
    body = Body(bind)
    env = Standing(device, body, 4, place)
    parts = body.ground_parts
    extents = np.asarray(body.half_sizes)[parts]
    # Left support, right support, flight, and both soles level.
    for lane, (degrees, lift) in enumerate(((15., 0.), (-15., 0.), (0., .6), (0., 0.))):
        rotation = Rotation.from_euler("y", degrees, degrees=True)
        rotations = rotation * body.rest_rotation
        points = rotation.apply(body.centers)
        local_up = rotations[parts].inv().apply([0., 0., 1.])
        bottom = (points[parts, 2] - (abs(local_up)*extents).sum(-1)).min()
        points[:, 2] += lift-bottom
        for handle, pos, quat in zip(body.handles, points, rotations.as_quat()):
            env.world.set_rigid_state(handle, physics.Pose(pos, quat), instance=lane)
    env.previous_com = None
    env.read()
    u = torch.full_like(env.activation, .25)
    snapshots = []
    increments = []
    for _ in range(6):
        env.step(u)
        snapshots.append(env.support_load.clone())
        delta = env.feedback_excitation(u)-u
        change = delta[:, 2*env.ankle_joints]
        opposing = delta[:, 2*env.ankle_joints+1]
        increments.append((change-opposing).abs().amax(-1))
    loads = torch.stack(snapshots)
    both = torch.stack((loads[..., :2].sum(-1), loads[..., 2]), -1).amax(0)
    return dict(peak_patch_loads_N=both.tolist(), peak_ankle_feedback=torch.stack(increments).amax(0).tolist(),
                contact_seconds=env.contact_seconds.tolist(), contact_tensor_shape=list(env.snapshot(env.world.contact_force_tensor).shape))


if __name__ == "__main__":
    device = direct.Device(graphics=True)
    place = training_device(device, "auto")
    bind = load_landmarks(device)
    print(json.dumps(dict(adapter=device.adapter.name, placement=placement(device, bind, place),
                          contacts=contact_trials(device, bind, place)), indent=2))
