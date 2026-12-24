"""Standing with direct, absolute policy commands on all 23 antagonistic pairs."""

import torch
from training.body import DT, Standing, perturb_excitation, rotate
from training.disturbance import PushSchedule


# Miranda faces towards her toes along world -Y in the Blender bind pose.
WALK_SPEED = 1.2  # metres per simulated second


class MuscleTask:
    """Muscle state, independent observations and scoring for the standing task.

    Standing uses its 'stance' slot for these services as well as for the original
    balance controller. Here it contains no policy, balance gains or static bias.
    """

    preload = 0.0  # Standing.reset writes this scalar to the reset lanes only.

    def __init__(self, env, layout):
        spec = layout["impedance"]
        names = [h.name for h in env.body.hinges]
        if len(names) != 23 or list(layout["joints"]) != names:
            raise ValueError("Controller and physical joint schemas differ")
        self.speed = env.constant(spec["speed_scale"])
        self.gain = env.constant(spec["stretch_gain"])
        if self.speed.shape != (46,) or self.gain.shape != (46,):
            raise ValueError("Expected one speed and stretch coefficient per muscle")

        kept = [i for i, name in enumerate(names) if name not in ("foot.L", "foot.R")]
        self.ref_indices = torch.tensor(kept, device=env.place)
        self.arm_joints = torch.tensor(
            [name.startswith(("shoulder01.", "upperarm01.", "lowerarm01.")) for name in names],
            device=env.place,
        )
        self.arm_refs = self.arm_joints[self.ref_indices]
        self.arm_muscles = self.arm_joints.repeat_interleave(2)
        self.effective = (self.gain.reshape(23, 2) != 0).any(1)
        if len(kept) != 21 or self.effective.nonzero().flatten().tolist() != kept:
            raise ValueError("Expected stretch feedback on all hinges except foot pitch")
        self.action_spec = tuple(
            [f"reference.{names[i]}" for i in kept]
            + [f"drive.{name}" for name in names]
            + [f"common.{name}" for name in names]
        )
        if "actions" in layout and tuple(layout["actions"]) != self.action_spec:
            raise ValueError("Expected 21 references, 23 differential and 23 common drives")
        self.lo, self.hi = env.constant([h.limits for h in env.body.hinges]).T
        self.q_min, self.q_max = self.lo[self.ref_indices] + 0.02, self.hi[self.ref_indices] - 0.02

        # Preserve the original scoring mask independently of the action layout.
        self.scored = torch.tensor([names.index(j) for j in spec["joint_D"]], device=env.place)
        self.station = env.constant(spec["station"] if "station" in spec else layout["station"])
        self.height_target = float(spec["pelvis_height_m"])
        self.torso_axis = torch.nn.functional.normalize(env.constant(spec["torso_axis"]), dim=0)
        self.pushes = PushSchedule(env.batch)
        self.pushes.enabled = False

        self.q_ref = self.lo.new_zeros(env.batch, 23)
        self.d = torch.zeros_like(self.q_ref)
        self.c = torch.zeros_like(self.q_ref)
        self.hold = self.lo.new_zeros(env.batch, 46)
        self.velocity = self.lo.new_zeros(env.batch, 2)
        self.noise_clipping = self.lo.new_zeros(env.batch)
        self.projections = self.lo.new_zeros(env.batch)

    def reset(self, lanes):
        for state in (
            self.velocity,
            self.q_ref,
            self.d,
            self.c,
            self.hold,
            self.noise_clipping,
            self.projections,
        ):
            state[lanes] = 0.0

    def initialise_references(self, env, lanes):
        q = env.joint[lanes, :, 0]
        self.q_ref[lanes] = torch.where(self.effective, q, 0.0)
        self.hold[lanes] = -(self.q_ref[lanes] - env.neutral) @ env.geometry.S

    def position_error(self, env):
        standing = env.previous_com[:, :2] - self.station
        if "walking" not in env.actions:
            return standing
        return torch.where(env.walking[:, None], env.poses[:, 0, :2] - env.walk_target(), standing)

    def features(self, env):
        return (
            self.velocity,
            self.position_error(env),
            self.q_ref.index_select(1, self.ref_indices),
        )

    def tick(self, env, raw, *, relax_arms=False):
        """Project to valid pairs. There is no reserved capacity for a helper."""
        q, d, c = raw.split((21, 23, 23), dim=1)
        bounded_q = q.clamp(self.q_min, self.q_max)
        if relax_arms:
            measured = env.joint[:, :, 0].index_select(1, self.ref_indices)
            bounded_q = torch.where(self.arm_refs, measured, bounded_q)
            d = d.masked_fill(self.arm_joints, 0.)
            c = c.masked_fill(self.arm_joints, 0.)
        self.q_ref[:, self.ref_indices] = bounded_q
        self.c = c.clamp(0.0, 1.0)
        bound = 2.0 * torch.minimum(self.c, 1.0 - self.c)
        self.d = d.clamp(-bound, bound)
        self.hold = -(self.q_ref - env.neutral) @ env.geometry.S
        self.projections = (
            (q != bounded_q).sum(1) + (d != self.d).sum(1) + (c != self.c).sum(1)
        ) / 67.0
        return torch.stack((self.c + 0.5 * self.d, self.c - 0.5 * self.d), dim=2).flatten(1)

    def measures(self, env):
        # These mirror the layout-8 task measurements. None feeds actuator commands.
        axis = rotate(env.poses[:, env.body.torso, 3:], env.z_axis)
        tilt = (axis * self.torso_axis).sum(1).clamp(-1.0, 1.0).acos()
        loads = env.support_load.sum(2)
        speed = env.foot_velocity[:, :, :2].norm(dim=2)
        slip = (loads * speed).sum(1) / loads.sum(1).clamp_min(1e-6)
        q = env.joint[:, self.scored, 0]
        near = (q <= self.lo[self.scored] + 0.02) | (q >= self.hi[self.scored] - 0.02)
        speed_error = env.com_velocity.norm(dim=1)
        if "walking" in env.actions:
            pelvis_speed_error = (env.velocity[:, :2] - env.walk_velocity).norm(dim=1)
            speed_error = torch.where(env.walking, pelvis_speed_error, speed_error)
        return {
            "tilt": tilt,
            "height_error": env.poses[:, 0, 2] - self.height_target,
            "error": self.position_error(env).norm(dim=1),
            "speed": speed_error,
            "supported": loads.sum(1) > 0,
            "slip": slip,
            "near_stop": near.float().mean(1),
        }


class FreeStanding(Standing):
    """One 67-dimensional student decision per 60 Hz environment step."""

    def __init__(self, device, body, batch, layout, place="cpu", compile_control=True):
        if body.braced or not body.spatial:
            raise ValueError("Use a spatial Body with braced=False for the autonomous policy")
        self._muscle_layout = layout
        super().__init__(
            device, body, batch, place, reflexes=False, compile_control=compile_control
        )

    def set_actions(self, actions, offset=0):
        from .full_controls import full_actions
        self.actions = full_actions(actions)
        self.walking = torch.tensor(
            [self.actions[(i + offset) % len(self.actions)] == "walking" for i in range(self.batch)],
            device=self.place,
        )
        self.task_commands = self.constant(self.goal_command).repeat(self.batch, 1)
        self.task_commands[:, 0] = ~self.walking
        self.task_commands[:, 1] = self.walking
        self.task_commands[:, 5] = -WALK_SPEED * self.walking
        self.goal = self.task_commands

    def walk_target(self):
        return self.walk_origin + self.lane_ticks[:, None] * DT * self.walk_velocity

    def task_reward(self, root):
        reward, fall = super().task_reward(root)
        if "walking" in self.actions:
            m = self.stance.last_measures
            # Keep a forward-speed incentive even after the target is far ahead.
            pace = (1. - m["speed"] / WALK_SPEED).clamp(0., 1.)
            tracking = 1. / (1. + (m["error"] / .6).square())
            walk = .20 * reward + DT * (.45 * pace + .35 * tracking)
            reward = torch.where(self.walking & ~fall, walk, reward)
        return reward, fall

    def reset(self, tilt=(0.0, 0.0), *, instances=None):
        # The base constructor invokes reset itself, before compiling any graphs.
        if self.stance is None:
            self.set_actions(["standing"])
            self.walk_velocity = self.constant([0., -WALK_SPEED])
            self.walk_origin = torch.zeros(self.batch, 2, device=self.place)
            self.stance = MuscleTask(self, self._muscle_layout)
            self.action_spec = self.stance.action_spec
            del self._muscle_layout
        super().reset(tilt, instances=instances)
        self.goal = self.task_commands
        lanes = slice(None) if instances is None else instances
        self.walk_origin[lanes] = self.poses[lanes, 0, :2]
        self.stance.last_measures = self.stance.measures(self)

    def read(self, *, contacts=True, reset_lanes=None, resetting=False):
        super().read(contacts=contacts, reset_lanes=reset_lanes, resetting=resetting)
        if resetting:
            # Standing.reset will next calculate tension from this exact world state.
            lanes = slice(None) if reset_lanes is None else reset_lanes
            self.stance.initialise_references(self, lanes)

    def feedback_excitation(self, voluntary):
        # Sample the same velocity sensor at 180 Hz, without modifying excitation.
        self.stance.velocity.lerp_(self.com_velocity, 0.18)
        return voluntary

    @torch.no_grad()
    def act(self, raw, noise_percent, generator, *, relax_arms=False):
        if raw.shape != (self.batch, 67):
            raise ValueError(f"Expected [{self.batch}, 67] student actions, got {tuple(raw.shape)}")
        u = self.stance.tick(self, raw, relax_arms=relax_arms)
        u = perturb_excitation(u, noise_percent, generator, controller=self.stance)
        if relax_arms:
            # Silence both antagonists after noise, preserving natural activation decay.
            u = u.masked_fill(self.stance.arm_muscles, 0.)
        return self.step(u)
