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
N_OBS = 9 + 7*31 + 3*32 + 3*MARKER_COUNT + 2 + 3*len(LOOKAHEAD_NAMES)*len(LOOKAHEAD_TICKS)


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

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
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
            return self.feedback(obs)
        hidden = self.features(obs)
        return self.feedback[-1](hidden) + self.prior.correction(obs, hidden)

    def distribution(self, obs):
        return Independent(Normal(self(obs), self.logstd.clamp(-5.5, -1.3).exp(), validate_args=False), 1)


class MarkerAgent(nn.Module):
    def __init__(self):
        super().__init__()
        self.actor = MarkerMotor()
        self.critic = network(N_OBS, 1, 256)

    def value(self, obs):
        return self.critic(obs).squeeze(-1)
