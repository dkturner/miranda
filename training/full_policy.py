"""Trainable policy over absolute, physical muscle commands, with a separate critic."""

import math

import torch
from torch import nn

N_OBS, N_ACT = 269, 67


class FullPolicy(nn.Module):
    """Fit the linear path by regression first, then fine-tune the whole actor.

    Its output biases are trained parameters. No fixed actions, teacher
    predictions, controller gains or disturbance labels enter this model.
    """

    def __init__(self):
        super().__init__()
        self.register_buffer("center", torch.zeros(N_OBS))
        self.register_buffer("spread", torch.ones(N_OBS))
        self.register_buffer("scale", torch.tensor([0.025] * 21 + [0.07] * 23 + [0.08] * 23))
        self.linear = nn.Linear(N_OBS, N_ACT)
        # A bounded linear hidden path captures saturation in demonstrations.
        # The separate MLP can move any output beyond the demonstrated range.
        self.radius = nn.Parameter(torch.ones(N_ACT))
        self.nonlinear = nn.Sequential(nn.Linear(N_OBS, 128), nn.Tanh(), nn.Linear(128, N_ACT))
        nn.init.zeros_(self.nonlinear[-1].weight)
        nn.init.zeros_(self.nonlinear[-1].bias)
        self.critic = nn.Sequential(
            nn.Linear(N_OBS, 128), nn.Tanh(), nn.Linear(128, 64), nn.Tanh(), nn.Linear(64, 1)
        )
        self.log_std = nn.Parameter(
            torch.tensor([math.log(0.002)] * 21 + [math.log(0.008)] * 23 + [math.log(0.012)] * 23)
        )

    def normalize(self, x):
        return ((x - self.center) / self.spread).clamp(-8.0, 8.0)

    def forward(self, x):
        z = self.normalize(x)
        r = self.radius.abs()
        hidden = nn.functional.linear(z, self.linear.weight).clamp(-r, r)
        mean = (hidden + self.linear.bias + self.nonlinear(z)) * self.scale
        return mean, self.critic(z).squeeze(-1)

    def actor_params(self):
        return [self.radius] + list(self.linear.parameters()) + list(self.nonlinear.parameters())

    def optimizer(self, actor_lr=1.0e-5, critic_lr=3.0e-4):
        return torch.optim.Adam(
            [
                {"params": self.actor_params(), "lr": actor_lr},
                {"params": [self.log_std], "lr": 1.0e-4},
                {"params": self.critic.parameters(), "lr": critic_lr},
            ],
            eps=1.0e-6,
        )

    @torch.no_grad()
    def initialise(self, x, y):
        # Shrink poorly observed directions. A scalar variance floor would
        # suppress the millimetre-scale station and reference changes.
        # Start the linear fit close to equilibrium. Recovery and near-fall
        # examples still train the entire network during supervised epochs.
        targets = y
        local = (x[:, 244:246].abs().amax(1) < 0.075) & (x[:, 246:248].abs().amax(1) < 0.035)
        if int(local.sum()) >= 128:
            x, y = x[local], y[local]
        self.center.copy_(x.mean(0))
        floor = torch.full_like(self.center, 0.10)
        floor[136:138] = 0.03
        floor[244:246] = 0.015
        floor[246:248] = 0.004
        floor[248:] = 0.02
        self.spread.copy_(x.std(0, unbiased=False).maximum(floor))
        z = self.normalize(x)
        # Prefer low-dimensional sensor evidence when many posture features
        # are correlated. Both paths remain fully trainable after cloning.
        reg = torch.full_like(self.center, 0.05)
        reg[136:138] = 0.002
        reg[244:248] = 0.00002
        reg[248:] = 0.001
        design = torch.cat((z, torch.ones_like(z[:, :1])), 1).double()
        shrink = torch.cat((reg, reg.new_zeros(1))).double()
        lhs = design.T @ design / len(z) + torch.diag(shrink)
        rhs = design.T @ (y / self.scale).double() / len(z)
        fit = torch.linalg.solve(lhs, rhs).float()
        self.linear.weight.copy_(fit[:-1].T)
        self.linear.bias.copy_(fit[-1])
        extent = (targets / self.scale - self.linear.bias).abs()
        self.radius.copy_(extent.amax(0).clamp_min(0.05))


@torch.no_grad()
def imitation_metrics(model, x, y):
    pred, _ = model(x)
    q, d, c = (pred - y).split((21, 23, 23), -1)
    exc = torch.cat((c + 0.5 * d, c - 0.5 * d), -1)
    return {
        "q_rmse_rad": float(q.square().mean().sqrt()),
        "d_rmse": float(d.square().mean().sqrt()),
        "c_rmse": float(c.square().mean().sqrt()),
        "excitation_rmse": float(exc.square().mean().sqrt()),
        "scaled_mse": float(((pred - y) / model.scale).square().mean()),
    }


def imitate(model, training, validation, epochs, minibatch, seed):
    x, y = training
    if min(len(x), len(validation[0])) < 2:
        raise ValueError("Need separate, nonempty training and held-out demonstrations")
    model.initialise(x, y)
    optimizer = torch.optim.Adam(model.actor_params(), lr=0.0003)
    rng = torch.Generator(device=x.device).manual_seed(seed)
    best = imitation_metrics(model, *validation)
    best_epoch = 0
    saved = {k: v.detach().clone() for k, v in model.state_dict().items()}
    for i in range(epochs):
        for idx in torch.randperm(len(x), device=x.device, generator=rng).split(minibatch):
            pred, _ = model(x[idx])
            loss = ((pred - y[idx]) / model.scale).square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.actor_params(), 1.0, error_if_nonfinite=True)
            optimizer.step()
        check = imitation_metrics(model, *validation)
        if check["scaled_mse"] < best["scaled_mse"]:
            best, best_epoch = check, i + 1
            saved = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(saved)
    if not all(math.isfinite(m) for m in best.values()):
        raise FloatingPointError("Nonfinite imitation results")
    return {
        "train_samples": len(x),
        "validation_samples": len(validation[0]),
        "selected_epoch": best_epoch,
        "held_out": best,
    }
