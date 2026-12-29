"""Feed-forward muscle control from live body state and Cartesian tracking errors."""
import torch
from torch import nn
from torch.nn import functional as F
from torch.distributions import Independent, Normal
from .marker_clips import MARKER_COUNT, LOOKAHEAD_NAMES, LOOKAHEAD_TICKS
from .policy import N_ACTIONS, network
from .rig import Rig

SCHEMA_V1 = "miranda-markers-1"
SCHEMA_V2 = "miranda-markers-2"
SCHEMA = "miranda-markers-3"
LEGACY_MARKER_WIDTHS = {SCHEMA_V1: 358, SCHEMA_V2: 384}
# Floating pelvis (gravity, linear and angular velocity), 31 hinges, opposing
# muscle pairs, 32 body contact force vectors, XYZ landmark errors and two aperture errors.
CONTACT_OFFSET = 9 + 7*31
MARKER_OFFSET = CONTACT_OFFSET + 3*32
N_OBS = MARKER_OFFSET + 3*MARKER_COUNT + 2 + 3*len(LOOKAHEAD_NAMES)*len(LOOKAHEAD_TICKS)


class BalanceFeedback(nn.Module):
    """Calibrated ankle response plus an optional learned bilateral reflex."""
    def __init__(self, floor=-.4, position=5., damping=1., lean=.5):
        super().__init__()
        from .walk_rehearsal import leg_joints
        from .marker_clips import Landmarks

        rig = Rig()
        sites = Landmarks(rig).names
        self.feet = [sites.index(name) for name in ("foot.L", "foot.R")]
        self.pelvis, self.nose = sites.index("pelvis"), sites.index("nose")
        self.ankles = [rig.index(name) for name in ("foot.L", "foot.R")]
        self.roll = [rig.index(name) for name in ("ankle_roll.L", "ankle_roll.R")]
        self.soles = rig.soles.flatten().tolist()
        self.legs = leg_joints(rig)
        self.side = [int(rig.joints[i][0].endswith(".R")) for i in self.legs]
        self.register_buffer("gains", torch.tensor([floor, position, damping, lean], dtype=torch.float32))
        self.register_parameter("reflex", None)

    def enable_learning(self):
        # Zero residuals reproduce the physically screened controller exactly.
        if self.reflex is None:
            self.reflex = nn.Parameter(self.gains.new_zeros(6, 17))

    def _response(self, obs, errors):
        # The policy already observes local forces in units of 400 N.
        forces = obs[..., CONTACT_OFFSET:MARKER_OFFSET].unflatten(-1, (-1, 3))
        load = forces[..., self.soles, 2].unflatten(-1, (2, -1)).sum(-1)
        pelvis = errors[..., self.pelvis, :]
        offset = pelvis - errors[..., self.feet, :].mean(-2)
        tilt = errors[..., self.nose, :] - pelvis
        # Two gravity components, linear and angular velocities, relative
        # marker errors, two sole loads and a tonic (constant) input.
        features = torch.cat((obs[..., :2], obs[..., 3:9], 5 * offset, 5 * tilt,
                              load, torch.ones_like(obs[..., :1])), dim=-1)
        return F.linear(features.clamp(-3., 3.), self.reflex).tanh().chunk(3, dim=-1)

    def forward(self, obs, action):
        floor, position, damping, lean = self.gains.unbind()
        errors = obs[..., MARKER_OFFSET:MARKER_OFFSET + 3*MARKER_COUNT].unflatten(-1, (MARKER_COUNT, 3))
        # Forward is local -Y. Subtraction cancels common target translation.
        y = errors[..., 1]
        offset = y[..., self.pelvis] - y[..., self.feet].mean(-1)
        tilt = y[..., self.nose] - y[..., self.pelvis]
        correction = position * offset - damping * obs[..., 4] + lean * tilt
        reference, drive, tension = action.chunk(3, dim=-1)
        adjusted, supported = drive.clone(), tension.clone()
        correction = correction.unsqueeze(-1)
        if self.reflex is not None:
            pitch, roll, support = self._response(obs, errors)
            correction = correction + .25 * pitch
            adjusted[..., self.roll] += .25 * roll
            floor = floor + .30 * support[..., self.side]
        adjusted[..., self.ankles] += correction.clamp(-.5, .5)
        supported[..., self.legs] = torch.maximum(tension[..., self.legs], floor)
        return torch.cat((reference, adjusted, supported), -1)


class SwiGLU(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.project = nn.Linear(width, 2*width)

    def forward(self, x):
        gate, value = self.project(x).chunk(2, dim=-1)
        return F.silu(gate) * value


class MarkerMotor(nn.Module):
    def __init__(self):
        super().__init__()
        self.prior = None
        self.balance = None
        self.register_buffer("swing_keys", None)
        self.register_parameter("swing_offsets", None)
        self.feedback = nn.Sequential(
            nn.Linear(N_OBS, 2048), nn.SiLU(), SwiGLU(2048),
            nn.Linear(2048, 2048), nn.SiLU(), nn.Linear(2048, 1024), nn.SiLU(),
            nn.Linear(1024, N_ACTIONS))
        nn.init.normal_(self.feedback[-1].weight, std=0.001)
        nn.init.zeros_(self.feedback[-1].bias)
        # Near-release lets the arms hang. Keep enough co-contraction
        # elsewhere to support the body during initial standing rollouts.
        with torch.no_grad():
            tension = self.feedback[-1].bias.chunk(3)[2]
            tension.fill_(-.4)
            tension[Rig().arm_joints] = -.95
        self.logstd = nn.Parameter(torch.tensor([0.08, 0.10, 0.12]).log().repeat_interleave(31))
        # Sampling only. Existing checkpoints store the learned, unscaled log std.
        self.register_buffer("exploration_scale", torch.ones_like(self.logstd), persistent=False)

    def use_shared_exploration(self):
        # Quarter the reference and drive noise, and halve tension noise again.
        # Apply the scale once to both rollout and likelihood distributions.
        self.exploration_scale.view(3, -1).copy_(self.logstd.new_tensor([[.25], [.25], [.125]]))

    def enable_balance(self):
        if self.balance is None:
            self.balance = BalanceFeedback().to(self.logstd)
        self.balance.enable_learning()

    def enable_swing(self, motion):
        from .walk_prior import signatures

        if self.swing_offsets is None:
            self.swing_keys = signatures(motion).detach()
            self.swing_offsets = nn.Parameter(motion.new_zeros(len(motion), N_ACTIONS))

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        keys = state_dict.get(prefix + "swing_keys")
        if keys is None:
            self.swing_keys = self.swing_offsets = None
        elif self.swing_keys is None or self.swing_keys.shape != keys.shape:
            self.swing_keys = torch.empty_like(keys, device=self.logstd.device)
            self.swing_offsets = nn.Parameter(self.logstd.new_empty(len(keys), N_ACTIONS))
        gains = state_dict.get(prefix + "balance.gains")
        if gains is None:
            self.balance = None
        else:
            # Preserve parameter identity on reload when Adam is already bound.
            if self.balance is None:
                self.balance = BalanceFeedback().to(self.logstd)
            if prefix + "balance.reflex" in state_dict:
                self.balance.enable_learning()
            else:
                self.balance.reflex = None
        # Old checkpoints only carry the neural feedback layers. A specialist
        # can also carry a fitted walking prior with no new optimizer slots.
        key = prefix + "prior."
        if key + "motion" in state_dict:
            from .walk_prior import WalkPrior
            self.prior = WalkPrior.from_state(state_dict, key).to(self.logstd.device)
        else:
            self.prior = None
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def features(self, obs):
        hidden = obs
        for i in range(len(self.feedback)-1):
            hidden = self.feedback[i](hidden)
        return hidden

    def forward(self, obs):
        if self.prior is None:
            action = self.feedback(obs)
        else:
            hidden = self.features(obs)
            action = self.feedback[-1](hidden) + self.prior.correction(obs, hidden)
        if self.swing_offsets is not None:
            from .walk_prior import signatures

            # Identify the requested swing from foot and pelvis lookahead.
            # Unrelated clips get plain feedback. No simulator clock is needed.
            travel = obs[..., -18:].reshape(-1, 6, 3)
            distances = torch.cdist(signatures(travel), self.swing_keys,
                                    compute_mode="donot_use_mm_for_euclid_dist")
            distance, index = distances.min(1)
            offset = self.swing_offsets[index] * (distance < 2.e-6)[:, None]
            action = action + offset.reshape_as(action)
        return self.balance(obs, action) if self.balance is not None else action

    def distribution(self, obs):
        std = self.logstd.clamp(-5.5, -1.3).exp() * self.exploration_scale
        return Independent(Normal(self(obs), std, validate_args=False), 1)


class MarkerAgent(nn.Module):
    def __init__(self):
        super().__init__()
        self.actor = MarkerMotor()
        self.critic = network(N_OBS, 1, 256)

    def value(self, obs):
        return self.critic(obs).squeeze(-1)
