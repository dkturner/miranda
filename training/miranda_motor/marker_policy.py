"""Feed-forward muscle control from live body state and Cartesian tracking errors."""
import torch
from torch import nn
from torch.nn import functional as F
from torch.distributions import Independent, Normal
from .policy import N_ACTIONS, network

SCHEMA = "miranda-markers-1"
# Floating pelvis (gravity, linear and angular velocity), 31 hinges, opposing
# muscle pairs, 32 body contact force vectors and 12 XYZ landmark errors.
N_OBS = 9 + 7*31 + 3*32 + 3*12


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
        self.feedback = nn.Sequential(
            nn.Linear(N_OBS, 2048), nn.SiLU(), SwiGLU(2048),
            nn.Linear(2048, 2048), nn.SiLU(), nn.Linear(2048, 1024), nn.SiLU(),
            nn.Linear(1024, N_ACTIONS))
        nn.init.normal_(self.feedback[-1].weight, std=0.001)
        nn.init.zeros_(self.feedback[-1].bias)
        self.logstd = nn.Parameter(torch.tensor([0.08, 0.10, 0.12]).log().repeat_interleave(31))

    def forward(self, obs):
        return self.feedback(obs)

    def distribution(self, obs):
        return Independent(Normal(self(obs), self.logstd.clamp(-5.5, -1.3).exp(), validate_args=False), 1)


class MarkerAgent(nn.Module):
    def __init__(self):
        super().__init__()
        self.actor = MarkerMotor()
        self.critic = network(N_OBS, 1, 256)

    def value(self, obs):
        return self.critic(obs).squeeze(-1)
