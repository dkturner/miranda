"""Layout 8 only. This module is absent from the free-policy execution path."""

import numpy as np
import torch
from torch.nn import functional as F
from training.body import Standing, perturb_excitation
from training.control import ACTION_NAMES, decision_target, voluntary_command


class Demonstrator(Standing):
    def __init__(self, device, body, batch, state, place):
        layout = state["layout"]
        if (
            layout["version"] != 8
            or layout["dynamics"] != "impedance-v1"
            or layout["inputs"] != 284
            or layout["hidden"] != [24]
            or layout["policy_interval"] != 4
            or layout["feedback_hz"] != 180
            or list(layout["actions"]) != list(ACTION_NAMES)
        ):
            raise ValueError("Expected the supplied 284→24→36 layout 8 checkpoint")
        # No compilation here. Capture every feedback call in order.
        super().__init__(device, body, batch, place=place, compile_control=False)
        for key in ("bias_torque_Nm", "stretch_gain", "speed_scale", "ranges", "common_drive"):
            np.testing.assert_allclose(
                self.stance.layout[key], layout["impedance"][key], atol=1.0e-6
            )
        self.weights = {k: v.to(self.place) for k, v in state["best"].items()}
        self.active_ref = torch.tensor(
            [i for i, x in enumerate(layout["impedance"]["stretch_gain"][::2]) if x != 0],
            device=self.place,
        )
        assert len(self.active_ref) == 21

    def reset(self, tilt=(0.0, 0.0), *, instances=None, cold=False):
        super().reset(tilt, instances=instances)
        lanes = slice(None) if instances is None else list(instances)
        if instances is None:
            self.target = self.activation.new_zeros(self.batch, len(ACTION_NAMES))
        self.target[lanes] = 0.0
        if cold:
            self.activation[lanes] = 0.0
            _, _, _, active, passive, _ = self.forces(self.activation, 0.0)
            self.tension[lanes] = (active + passive)[lanes]

    def frozen_actor(self, x):
        w = self.weights
        z = (x - w["0.mean"]) * w["0.variance"].clamp_min(0.01).rsqrt()
        x = torch.where(w["0.continuous"], z.clamp(-10, 10), x)
        hidden = F.linear(x, w["1.weight"], w["1.bias"]).tanh()
        return F.linear(hidden, w["3.weight"], w["3.bias"])

    def student_obs(self, x):
        c = self.stance
        # Only proprioception, COM sensors and previous physical references.
        q = c.q_ref.index_select(1, self.active_ref)
        q = torch.where(
            (self.lane_ticks == 0)[:, None], self.joint[:, :, 0].index_select(1, self.active_ref), q
        )
        return torch.cat(
            (x[:, :244], c.velocity, self.previous_com[:, :2] - c.station, q), dim=-1
        ).clamp(-5.0, 5.0)

    def feedback_excitation(self, voluntary):
        actual = super().feedback_excitation(voluntary)
        self.applied.append(actual)
        return actual

    @torch.no_grad()
    def teacher_act(self, noise_percent, generator):
        x = self.observe()
        self.features_before = self.student_obs(x)
        decision = decision_target(self, self.frozen_actor(x))
        self.target = torch.where((self.lane_ticks % 4 == 0)[:, None], decision, self.target)
        u = voluntary_command(self, self.target)
        self.applied = []
        result = self.step(perturb_excitation(u, noise_percent, generator, controller=self.stance))
        if len(self.applied) != 3:
            raise ValueError("Expected three 180 Hz feedback samples per tick")
        pair = torch.stack(self.applied).mean(0).view(self.batch, -1, 2)
        self.label = torch.cat(
            (
                self.stance.q_ref.index_select(1, self.active_ref),
                pair[:, :, 0] - pair[:, :, 1],
                pair.mean(2),
            ),
            dim=-1,
        )
        return result

    def student_layout(self, source):
        l = source["layout"]
        # Strip the teacher, static preload, feedback gains and control offsets.
        out = {
            k: l[k]
            for k in (
                "joints",
                "hinges",
                "axes",
                "rig_geometry",
                "curves",
                "tick_seconds",
                "feedback_hz",
                "physics_substeps",
                "muscles",
            )
        }
        out["anchors"] = np.array(self.body.anchors).tolist()
        out["impedance"] = {
            k: l["impedance"][k]
            for k in ("speed_scale", "stretch_gain", "torso_axis", "pelvis_height_m", "joint_D")
        }
        out["impedance"]["station"] = self.stance.station.tolist()
        refs = [l["joints"][i] for i in self.active_ref.tolist()]
        out["observations"] = (
            list(l["observations"][:244])
            + ["filtered_com.vx", "filtered_com.vy", "station.dx", "station.dy"]
            + ["previous_ref." + j for j in refs]
        )
        out["actions"] = ["reference." + j for j in refs] + [
            a + "." + j for a in ("drive", "common") for j in l["joints"]
        ]
        out.update(version=1, dynamics="miranda-full-v1", policy_interval=1)
        return out


@torch.no_grad()
def collect(env, ticks, seed, cold=False, pushes=False, progress=None):
    rng = np.random.default_rng(seed)
    generator = torch.Generator(device=env.place).manual_seed(seed)
    env.stance.pushes.enabled = pushes
    env.reset(rng.uniform(-0.035, 0.035, (env.batch, 2)), cold=cold)
    records = []
    falls = 0
    for t in range(ticks):
        _, fall = env.teacher_act(0.0, generator)
        records.append(
            torch.cat((env.features_before, env.label, env.valid.float()[:, None]), dim=-1)
        )
        dead = torch.where(fall | ~env.valid)[0].tolist()
        if dead:
            falls += len(dead)
            env.reset(rng.uniform(-0.035, 0.035, (len(dead), 2)), instances=dead, cold=cold)
        if progress and ((t + 1) % 60 == 0 or t + 1 == ticks):
            progress(t + 1, falls)
    data = torch.stack(records)
    data = data[(data[:, :, -1] > 0) & torch.isfinite(data).all(-1)]
    if not len(data):
        raise ValueError("No valid teacher transitions")
    return data[:, :269].contiguous(), data[:, 269:-1].contiguous(), falls
