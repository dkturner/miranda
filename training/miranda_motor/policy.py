"""The portable motor policy. All three command groups are learned in raw space."""

import torch
from torch import nn
from torch.distributions import Independent, Normal

SCHEMA = "miranda-motor-2"
N_OBS = 330
N_ACTIONS = 93
FREQ = 96


def basis(t):
    return torch.cos(torch.pi * t[:, None] * torch.arange(FREQ, device=t.device, dtype=t.dtype))


def network(n, out, hidden=192):
    net = nn.Sequential(
        nn.Linear(n, hidden),
        nn.Tanh(),
        nn.Linear(hidden, hidden),
        nn.Tanh(),
        nn.Linear(hidden, out),
    )
    nn.init.zeros_(net[-1].weight)
    nn.init.zeros_(net[-1].bias)
    return net


class Motor(nn.Module):
    """Shared state feedback and a differentiable command encoder, plus a gated extension."""

    def __init__(self, inputs=N_OBS, outputs=N_ACTIONS):
        super().__init__()
        self.inputs = inputs
        self.outputs = outputs
        self.feedback = network(inputs - 8, outputs)
        self.drive = nn.Linear(15 * FREQ, outputs, bias=False)
        nn.init.zeros_(self.drive.weight)
        # A linear skip on station and velocity features makes reactive
        # corrections directly trainable, even with a small initial PPO step.
        self.quick = nn.Linear(4, outputs, bias=False)
        nn.init.zeros_(self.quick.weight)
        self.adapter = network(192 + inputs, outputs, 128)
        self.logstd = nn.Parameter(
            torch.tensor([0.024, 0.045, 0.065]).log().repeat_interleave(outputs // 3)
        )
        self.adapt_std = nn.Parameter(self.logstd.detach().clone())

    def forward(self, obs):
        state = obs[:, :-8]
        goals = obs[:, -8:]
        # Five task codes, three difficulty knots, cosine features of elapsed time.
        d = obs[:, 5:6] * 2
        interp = torch.cat((1 - d, (1 - (d - 1).abs()), d - 1), 1).clamp_min(0.0)
        w = (obs[:, :5, None] * interp[:, None]).flatten(1)
        enc = (w[:, :, None] * basis(obs[:, 6])[:, None, :]).flatten(1)
        # Lateral and forward station error, lateral and forward speed.
        fast = torch.stack((state[:, 28] / 3, state[:, 29] / 3, state[:, 21], -state[:, 22]), 1)
        h = self.feedback[:-1](state)
        raw = (
            self.feedback[-1](h)
            + self.drive(enc)
            + self.quick(fast) * (1 - state[:, 2:4].sum(1, keepdim=True))
        )
        return raw + goals[:, :1] * self.adapter(torch.cat((h, obs), 1))

    def distribution(self, obs):
        std = torch.where(obs[:, -8:-7] > 0, self.adapt_std, self.logstd).clamp(-5.5, -1.3).exp()
        return Independent(Normal(self(obs), std, validate_args=False), 1)

    def transfer(self):
        # Preserve the output on all base commands by construction.
        self.requires_grad_(False)
        self.adapter.requires_grad_(True)
        self.adapt_std.requires_grad_(True)
        with torch.no_grad():
            self.adapt_std.copy_(self.logstd)


class Agent(nn.Module):
    def __init__(self):
        super().__init__()
        self.actor = Motor()
        self.critic = network(N_OBS, 1)

    def value(self, obs):
        return self.critic(obs).squeeze(-1)
