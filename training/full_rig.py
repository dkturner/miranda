"""Reconstruct the spatial body from the layout-8 checkpoint or the original Blender asset."""

from dataclasses import asdict

import numpy as np
from hotfish import direct
from scipy.spatial.transform import Rotation
from training.body import DT, Body
from training.muscles import CURVES, FEEDBACK_HZ


def recover_bind(geometry):
    """Invert Body.segment and partition for this rig. Validate against the save below."""
    parts = geometry["parts"]
    rotation = Rotation.from_quat(geometry["orientations"])
    com = np.array(geometry["centers"]) + rotation.apply(geometry["local_com"])
    direction = rotation.apply([0.0, 0.0, 1.0])

    def ends(name, fraction=1.0):
        i = parts.index(name)
        half = direction[i] * geometry["half_sizes"][i][2] / (0.92 * fraction)
        return com[i] - half, com[i] + half

    spine, top = ends("torso", 0.68)
    bind = {"spine05": spine, "head": top - [0.0, 0.0, 0.15]}
    for suffix in (".L", ".R"):
        thigh, shin, foot, toe, shoulder, arm, forearm, wrist, finger = (
            name + suffix
            for name in (
                "upperleg01",
                "lowerleg01",
                "foot",
                "toe1-1",
                "shoulder01",
                "upperarm01",
                "lowerarm01",
                "wrist",
                "finger3-1",
            )
        )
        bind[thigh], bind[shin] = ends(thigh, 0.68)
        _, bind[foot] = ends(shin)
        bind[toe] = 2 * (com[parts.index(foot)] - [0.0, 0.025, 0.0]) - bind[foot]
        bind[arm], bind[forearm] = ends(arm)
        bind[shoulder] = 2 * com[parts.index(shoulder)] - bind[arm]
        _, bind[finger] = ends(forearm)
        # Used only for the policy's hand observations. No wrist hinge in this rig.
        bind[wrist] = 0.25 * bind[forearm] + 0.75 * bind[finger]
    return bind


def make_rig(layout, braced, asset=False, *, device=None, landmarks=None):
    geom = layout["rig_geometry"]
    if device is None:
        device = direct.Device(graphics=asset)
    if asset:
        from training.rig import load_landmarks

        bind = landmarks if landmarks is not None else load_landmarks(device)
    else:
        bind = recover_bind(geom)
    body = Body(bind, braced=braced)
    if [h.name for h in body.hinges] != list(layout["joints"]) or list(body.names) != list(
        geom["parts"]
    ):
        raise ValueError("Incompatible rig joint or body order")
    for actual, key in [
        (body.centers, "centers"),
        (body.half_sizes, "half_sizes"),
        (body.masses, "mass_kg"),
        (body.com_offsets, "local_com"),
    ]:
        np.testing.assert_allclose(actual, geom[key], atol=2e-6)
    if (
        layout["curves"] != asdict(CURVES)
        or layout["feedback_hz"] != FEEDBACK_HZ
        or layout["physics_substeps"] != body.substeps
        or abs(layout["tick_seconds"] - DT) > 1.0e-8
    ):
        raise ValueError("Muscle curves or timing differ from the checkpoint")
    for h, saved in zip(body.hinges, layout["hinges"], strict=True):
        np.testing.assert_allclose(
            [*h.limits, h.cap, h.neutral, h.strain_per_rad],
            [*saved["limits"], saved["cap"], saved["neutral"], saved["strain_per_rad"]],
            atol=2.0e-6,
        )
    np.testing.assert_allclose(body.axes, layout["axes"], atol=2e-6)
    if "anchors" in layout:
        np.testing.assert_allclose(body.anchors, layout["anchors"], atol=2e-6)
    return device, body
