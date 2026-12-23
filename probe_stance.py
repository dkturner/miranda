"""Miranda standing experiment for the balance-v2 / layout 6 trainer.

Place beside training/ and run from the project root. Nothing is written.

    python probe_stance.py --mode champion
    python probe_stance.py --mode quiet-feet
    python probe_stance.py --mode brace --seconds 6 --noise 1

Uses the selection starts from cohort.pt. Use --extra 16 for additional random
starts or --asset for the exact wrist observations from app/assets/miranda.blend.
The brace is a hand-set, stationary, double-support controller for the reset
heading. It changes the muscle law and reflexes. It does not load a trained
policy into that controller, pin bodies, apply external forces, or move the floor.
"""
import argparse
from copy import copy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from hotfish import direct
from scipy.spatial.transform import Rotation

from training.body import Body, DT, Standing, perturb_excitation
from training.muscles import CURVES
from training.ppo import Policy


def recover_bind(geometry):
    """Invert Body.segment and partition for this rig. Validate against the save below."""
    parts = geometry["parts"]
    rotation = Rotation.from_quat(geometry["orientations"])
    com = np.array(geometry["centers"]) + rotation.apply(geometry["local_com"])
    direction = rotation.apply([0., 0., 1.])

    def ends(name, fraction=1.):
        i = parts.index(name)
        half = direction[i] * geometry["half_sizes"][i][2] / (.92 * fraction)
        return com[i] - half, com[i] + half

    spine, top = ends("torso", .68)
    bind = {"spine05": spine, "head": top - [0., 0., .15]}
    for suffix in (".L", ".R"):
        thigh, shin, foot, toe, shoulder, arm, forearm, wrist, finger = (
            name + suffix for name in ("upperleg01", "lowerleg01", "foot", "toe1-1",
                                       "shoulder01", "upperarm01", "lowerarm01", "wrist", "finger3-1"))
        bind[thigh], bind[shin] = ends(thigh, .68)
        _, bind[foot] = ends(shin)
        bind[toe] = 2 * (com[parts.index(foot)] - [0., .025, 0.]) - bind[foot]
        bind[arm], bind[forearm] = ends(arm)
        bind[shoulder] = 2 * com[parts.index(shoulder)] - bind[arm]
        _, bind[finger] = ends(forearm)
        # Used only for the policy's hand observations. No wrist hinge in this rig.
        bind[wrist] = .25 * bind[forearm] + .75 * bind[finger]
    return bind


def check_layout(saved, current):
    for key in ("version", "rig", "joints", "actions", "observations", "dynamics",
                "curves", "tick_seconds", "feedback_hz", "physics_substeps", "support",
                "knee_joint_settings", "shared_spine_pivot"):
        if current[key] != saved[key]:
            raise ValueError(f"Different trainer or rig at {key}")
    for key, actual in current["rig_geometry"].items():
        expected = saved["rig_geometry"][key]
        if key in ("parts", "joints", "soles"):
            if actual != expected:
                raise ValueError(f"Different rig at {key}")
        else:
            np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6, err_msg=key)
    np.testing.assert_allclose(current["axes"], saved["axes"], atol=1e-6)
    for a, b in zip(current["hinges"], saved["hinges"], strict=True):
        for key in ("limits", "cap", "strain_per_rad", "neutral"):
            np.testing.assert_allclose(a[key], b[key], atol=1e-6)


def static_bias(body):
    """Estimated joint moments at q=0. Equal vertical loads through the two feet.

    Accumulate vertical forces and first moments from children to parents.
    The assumed support forces are used only to select muscle excitations.
    """
    pos = body.centers + body.rest_rotation.apply(body.com_offsets)
    com = pos.T @ body.mass_fractions
    force = -9.81 * body.masses
    moment = pos * force[:, None]
    for midfoot, _, _ in body.sole_parts:
        load = 9.81 * body.masses.sum() / 2
        force[midfoot] += load
        moment[midfoot] += np.array([pos[midfoot, 0], com[1], 0.]) * load

    torque = np.zeros(len(body.joints))
    for i in reversed(range(len(body.joints))):
        _, parent, child = body.joints[i]
        lever = moment[child] - force[child] * body.anchors[i]
        torque[i] = -np.dot(np.cross(lever, [0, 0, 1]), body.axes[i])
        force[parent] += force[child]
        moment[parent] += moment[child]
    return torque, com


class StanceTest(Standing):
    """Unmodified Standing in constant/champion modes. Other modes are experiments."""

    def __init__(self, device, body, batch, mode):
        self.mode = mode
        self.braced = mode in ("brace", "no-lateral", "no-stiffness")
        super().__init__(device, body, batch)
        names = [h.name for h in body.hinges]
        families = [name.split(".")[0] for name in names]
        self.lookup = {key: [2 * names.index(f"{key}.{s}") for s in ("L", "R")]
                       for key in ("foot", "ankle_roll", "hip_abduction")}
        if not self.braced and mode != "quiet-feet":
            return

        def per_muscle(values, default):
            return self.constant([values.get(k, default) for k in families]).repeat_interleave(2)

        foot_speed = .12 if self.braced else .10
        vf = dict.fromkeys(("foot", "ankle_roll", "toe1-1"), foot_speed)
        if self.braced:
            vf.update(hip_rotation=.35, shoulder01=.25, upperarm01=.25, lowerarm01=.25)
        self.speed_scale = per_muscle(vf, 1.)
        self.hold_strain = self.neutral @ self.geometry.S  # q_hold = 0 in this fixture
        stiffness = {"spine_twist": .4, "hip_rotation": .25, "foot": 0.,
                     "ankle_roll": .10, "toe1-1": .15, "shoulder01": .5,
                     "upperarm01": .5, "lowerarm01": .5}
        self.stretch_gain = .55 * per_muscle(stiffness, 1.)
        if mode not in ("brace", "no-lateral"):
            self.stretch_gain.zero_()
        if self.braced:
            torque, com = static_bias(body)
            self.ref_y = float(com[1])
            length = torch.exp(-(self.hold_strain[::2] / CURVES.length_width).square())
            delta = self.constant(torque) / self.max_torque / length
            self.base = (.5 + .5 * torch.stack((delta, -delta), dim=-1).flatten()).clamp(0, 1)
            self.filtered = self.constant(np.zeros((batch, 2)))
            self.reset()

    def reset(self, tilt=(0., 0.), *, instances=None):
        if instances is not None:
            instances = list(instances)
        super().reset(tilt, instances=instances)
        if hasattr(self, "base"):
            lanes = slice(None) if instances is None else instances
            self.filtered[lanes] = 0.
            self.activation[lanes] = self.base
            _, _, _, active, passive, _ = self.forces(self.activation, 0.)
            self.tension[lanes] = (active + passive)[lanes]

    def forces(self, excitation, dt):
        result = super().forces(excitation, dt)
        if not hasattr(self, "speed_scale"):
            return result
        a, x, v, _, passive, _ = result
        length = torch.exp(-(x / CURVES.length_width).square())
        speed = 1 + CURVES.velocity_gain * self.speed_scale * torch.tanh(v / CURVES.velocity_scale)
        stretch = 1 + self.stretch_gain * torch.tanh((x - self.hold_strain) / .02)
        active = a * length * speed * stretch
        return a, x, v, active, passive, (active + passive) @ self.geometry.C.T

    def feedback_excitation(self, voluntary):
        if not self.braced:
            return super().feedback_excitation(voluntary)
        # Body provides heading-frame COM velocity. This fixture stays near the
        # reset heading. A walking controller needs a moving, foot-relative target.
        self.filtered.lerp_(self.com_velocity, .18)
        x = self.previous_com[:, 0:1]
        y = self.previous_com[:, 1:2] - self.ref_y
        vx, vy = self.filtered.split(1, dim=1)
        u = voluntary.clone()

        def drive(key, difference, lateral=False):
            left, right = self.lookup[key]
            u[:, left:left+1] += .5 * difference
            u[:, left+1:left+2] -= .5 * difference
            other = -difference if lateral else difference
            u[:, right:right+1] += .5 * other
            u[:, right+1:right+2] -= .5 * other

        drive("foot", -(7. * y + 2.5 * vy).clamp(-.45, .45))
        if self.mode != "no-lateral":
            drive("ankle_roll", (6. * x + 3.5 * vx).clamp(-.32, .32), True)
            drive("hip_abduction", (3. * x + 1.5 * vx).clamp(-.32, .32), True)
        return u.clamp(0, 1)


def knee_probe(env):
    """Sample the actual force path on independent tensors without stepping the world."""
    test = copy(env)
    j = next(i for i, h in enumerate(env.body.hinges) if h.name == "lowerleg01.L")
    test.joint = env.joint.new_zeros(4, len(env.body.joints), 2)
    test.joint[:, j, 0] = test.constant([-.001, .001, -.05, .05])
    for tone in (0., .25, .50, .75):
        test.activation = env.activation.new_full((4, env.body.actions), tone)
        torque = test.forces(test.activation, 0.)[-1][:, j]
        stiffness = (torque[0] - torque[1]) / .002
        print(f"  Equal knee activation {tone:.2f}    K {stiffness:.1f} Nm/rad    "
              f"torque at +0.05 rad {torque[3]:.2f} Nm")


@torch.no_grad()
def run(args):
    state = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    layout = state["layout"]
    if layout.get("version") != 6 or layout.get("rig") != "balance-v2":
        raise ValueError("Expected a balance-v2 layout 6 checkpoint")
    tilts = list(state["selection_leans"])
    saved_count = len(tilts)
    tilts.extend(np.random.default_rng(args.seed).uniform(-.035, .035, (args.extra, 2)).tolist())
    count = len(tilts)
    if args.paired:
        tilts *= 2
    if args.asset:
        from training.rig import load_landmarks
        device = direct.Device(graphics=True)
        bind = load_landmarks(device)
    else:
        device = direct.Device()
        bind = recover_bind(layout["rig_geometry"])
        print("Using saved geometry with wrist landmarks estimated for policy observations.")
    print(f"{args.mode} on {device.adapter.name}, seed {args.seed}, {saved_count} saved starts "
          f"and {args.extra} extra starts per condition", flush=True)
    env = StanceTest(device, Body(bind), len(tilts), args.mode)
    cfg = SimpleNamespace(**state["ppo_settings"], interval=layout["policy_interval"])
    policy = Policy(env, cfg)
    check_layout(layout, policy.layout)
    knee_probe(env)
    learned = args.mode in ("champion", "quiet-feet")
    if learned:
        policy.actor.load_state_dict(state["best"])
        policy.eval()
    env.reset(tilts)
    rng = torch.Generator().manual_seed(args.seed)
    alive = torch.ones(env.batch, dtype=torch.bool)
    credited = torch.zeros_like(alive, dtype=torch.int64)
    work, hold_j, rates_sq, rate_n = (torch.zeros(env.batch) for _ in range(4))
    knees = [i for i, h in enumerate(env.body.hinges) if h.name.startswith("lowerleg01.")]
    extension = env.constant([env.body.hinges[i].limits[0] for i in knees])
    knee_at_stop = torch.zeros_like(work)
    peak_xy = torch.zeros_like(work)
    goal_delta = []
    if env.braced:
        target = env.base.expand_as(env.activation)
    else:
        target = torch.full_like(env.activation, .25)
    ref = env.constant(static_bias(env.body)[1][:2])
    limit = round(args.seconds / DT)
    for tick in range(limit):
        if learned and tick % cfg.interval == 0:
            obs = env.observe()
            target = policy.actor(obs).sigmoid()
            alt = obs.clone()
            alt[:, layout["observations"].index("stand")] = 0.
            alt[:, layout["observations"].index("crouch")] = 1.
            goal_delta.append((target - policy.actor(alt).sigmoid())[alive].abs())
        if args.paired:
            u = torch.cat([target[:count], perturb_excitation(target[count:], args.noise, rng)])
        else:
            u = perturb_excitation(target, args.noise, rng)
        _, fall = env.step(u)
        if tick < round(1 / DT):
            use = alive & env.valid
            work[use] += env.work_j[use]
            avg_sq = env.joint[:, env.ankle_joints.flatten(), 1].square().mean(1)
            rates_sq[use] += avg_sq[use]
            near_stop = env.joint[:, knees, 0] <= extension + .02
            knee_at_stop[use] += near_stop[use].float().mean(1)
            rate_n += use
        hold_j[alive & env.valid] += env.hold_j[alive & env.valid]
        alive &= env.valid & ~fall
        credited += alive
        offset = (env.previous_com[:, :2] - ref).norm(dim=1)
        peak_xy[alive] = torch.maximum(peak_xy[alive], offset[alive])
        if (tick + 1) % round(1 / DT) == 0:
            print(f"t={(tick+1)*DT:.0f} s    still up {int(alive.sum())}/{env.batch}", flush=True)
        if not alive.any():
            break
    for group, noise in enumerate(([0., args.noise] if args.paired else [args.noise])):
        for label, start, end in (("saved", 0, saved_count), ("extra", saved_count, count)):
            if end == start:
                continue
            sl = slice(group * count + start, group * count + end)
            seconds = credited[sl].double() * DT
            rms = (rates_sq[sl].sum() / rate_n[sl].sum().clamp_min(1)).sqrt()
            stop_fraction = knee_at_stop[sl].sum() / rate_n[sl].sum().clamp_min(1)
            print(f"{label} starts, {noise:g}% noise. Survivors {int(alive[sl].sum())}/{end-start}. "
                  f"Mean credited {seconds.mean():.4f} s, capped at {limit*DT:g} s.")
            print("  Credited seconds by lane", np.round(seconds.numpy(), 4))
            print(f"  First second or until fall, ankle RMS {rms:.3f} rad/s, "
                  f"mean absolute joint work {work[sl].mean():.1f} J, "
                  f"knee samples within 0.02 rad of extension stop or past it {stop_fraction:.1%}.")
            print(f"  Max horizontal COM deviation while up {peak_xy[sl].max():.3f} m. "
                  f"Mean holding energy to fall or cap {hold_j[sl].mean():.1f} J.")
    if goal_delta:
        changes = torch.cat(goal_delta)
        print(f"Switching stand to crouch at {len(changes)} identical live states changed "
              f"mean absolute excitation by {changes.mean():.6f}.")
    device.wait_idle()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint", type=Path, nargs="?", default=Path("training/runs/ppo-v3/cohort.pt"))
    p.add_argument("--mode", choices=("constant", "champion", "quiet-feet", "brace",
                                     "no-lateral", "no-stiffness"), default="brace")
    p.add_argument("--asset", action="store_true", help="Read the Blender asset instead of recovering geometry")
    p.add_argument("--seconds", type=float, default=6.)
    p.add_argument("--noise", type=float, default=0., help="Muscle noise in percentage points, e.g. 1")
    p.add_argument("--paired", action="store_true", help="Also test the starts without noise")
    p.add_argument("--seed", type=int, default=713)
    p.add_argument("--extra", type=int, default=0, help="Number of additional starts sampled from training range")
    a = p.parse_args()
    if not np.isfinite(a.seconds) or a.seconds < DT or a.extra < 0 or not 0 <= a.noise <= 100 or a.seed < 0:
        p.error("Invalid test length, extra count, noise, or seed")
    run(a)
