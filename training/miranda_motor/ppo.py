"""Finite-duration, on-policy PPO with independent episode boundaries."""

import numpy as np
import torch
from torch.distributions import Independent, Normal, kl_divergence

from .muscle import DT


def charged_energy(env, *, walk_objective=False):
    # The separate walking specialist retains its continuous effort price.
    joules = env.last_energy if walk_objective else getattr(env, "last_settled_energy", env.last_energy)
    return joules.clamp(0, 5000).masked_fill(env.bad, 0.)


def reward(env, rate, failed, ok, energy, *, walk_objective=False):
    # Integrate the rate once. Energy is already integrated by the muscle loop.
    utility = torch.where(failed, -torch.ones_like(rate), DT * rate + 0.5 * ok.float())
    # Valid fall ticks consumed muscle energy too. An invalid solver step has
    # no usable work measurement and already receives the terminal penalty.
    joules = charged_energy(env, walk_objective=walk_objective)
    return utility - energy * joules / 1000


def advantages(rewards, values, done, tail, gamma=0.997, lam=0.975):
    # Each task has an observable deadline and a terminal verdict. Bootstrap
    # only at a rollout cut through a live episode. Never cross a lane reset.
    advantage = torch.zeros_like(rewards)
    gae = torch.zeros_like(tail)
    for t in reversed(range(len(rewards))):
        live = (~done[t]).float()
        delta = rewards[t] + gamma * live * tail - values[t]
        gae = delta + (gamma * lam) * live * gae
        advantage[t] = gae
        tail = values[t]
    return advantage


@torch.no_grad()
def collect(agent, env, course, rng, steps, energy):
    buf = []
    current = []
    ids = np.arange(env.n)
    for _ in range(steps):
        skill, difficulty = course.current
        commands = (env.command_skill if hasattr(env, "command_skill") else
                    torch.where(env.extension.active, 5, env.task.skill))
        current.append((commands == skill) & (env.task.difficulty == difficulty))
        obs = env.observe()
        dist = agent.actor.distribution(obs)
        raw = dist.sample()
        val = agent.value(obs)
        rate, fail, deadline, ok = env.step(raw)
        done = fail | deadline
        rew = reward(env, rate, fail, ok, energy)
        buf.append(
            (
                obs,
                raw,
                dist.log_prob(raw),
                val,
                rew,
                done,
                fail,
                ok,
                env.last_energy,
                env.last_arm,
                env.bad,
                dist.mean,
                dist.stddev,
                charged_energy(env),
            )
        )
        reset = ids[done.cpu().numpy()]
        if len(reset):
            env.reset(reset, *course.sample(env.n, rng, reset))
    obs, raw, old, val, rew, done, fail, ok, joule, arms, bad, mean, std, charged = [
        torch.stack(x) for x in zip(*buf)
    ]
    adv = advantages(rew, val, done, agent.value(env.observe()))
    returns = val + adv
    adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-6)
    stats = dict(
        current_fraction=float(torch.stack(current).float().mean()),
        reward_per_s=float(rew.mean() / DT),
        episodes=int(done.sum()),
        falls=int(fail.sum()),
        successes=int(ok.sum()),
        invalid=int(bad.sum()),
        power_proxy=float(joule.mean() / DT),
        penalized_power_w=float(charged.mean() / DT),
        arm_hold_proxy=float(arms.mean() / DT),
    )
    return tuple(x.flatten(0, 1) for x in (obs, raw, old, adv, returns, mean, std)), stats


def optimizer(agent, lr):
    return torch.optim.Adam(
        [
            dict(params=[p for p in agent.actor.parameters() if p.requires_grad], lr=lr),
            dict(params=agent.critic.parameters(), lr=6e-4),
        ],
        eps=1e-5,
    )


def update(agent, opt, batch, epochs=4, mini=1024, kl_target=0.025, *, supervised_loss=None):
    obs, raw, old, adv, ret, mu, sigma = batch
    active = True
    actor_losses = []
    supervised = []
    value_losses = []
    for _ in range(epochs):
        for idx in torch.randperm(len(obs), device=obs.device).split(mini):
            loss_v = (agent.value(obs[idx]) - ret[idx]).square().mean()
            loss = 0.5 * loss_v
            if active:
                dist = agent.actor.distribution(obs[idx])
                log = dist.log_prob(raw[idx]) - old[idx]
                ratio = log.clamp(-16.0, 16.0).exp()
                with torch.no_grad():
                    kl = kl_divergence(
                        Independent(Normal(mu[idx], sigma[idx], validate_args=False), 1), dist
                    ).mean()
                    active = float(kl) < 1.5 * kl_target
                if active:
                    gain = torch.minimum(adv[idx] * ratio, adv[idx] * ratio.clamp(0.8, 1.2))
                    actor_loss = -gain.mean() - 0.0001 * dist.entropy().mean()
                    if supervised_loss is not None:
                        auxiliary = supervised_loss(agent.actor)
                        actor_loss = actor_loss + auxiliary
                        supervised.append(auxiliary.detach())
                    actor_losses.append(actor_loss.detach())
                    loss = loss + actor_loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            for group in opt.param_groups:
                torch.nn.utils.clip_grad_norm_(group["params"], 1.0, error_if_nonfinite=True)
            opt.step()
            value_losses.append(loss_v.detach())
    with torch.no_grad():
        prior = Independent(Normal(mu, sigma, validate_args=False), 1)
        kl = float(kl_divergence(prior, agent.actor.distribution(obs)).mean())
        lr = opt.param_groups[0]["lr"]
        opt.param_groups[0]["lr"] = min(
            1.0e-4,
            max(
                2.0e-7,
                lr * (0.67 if kl > kl_target * 1.5 else 1.16 if kl < kl_target * 0.5 else 1.0),
            ),
        )
    # The KL cutoff leaves the critic running. Skipped actor minibatches
    # have no policy or supervision measurement and must not count as zeros.
    mse = float(torch.stack(value_losses).mean())
    stats = dict(kl=kl, actor_steps=len(actor_losses), critic_steps=len(value_losses), value_mse=mse, lr=lr)
    if actor_losses:
        stats["actor_loss"] = float(torch.stack(actor_losses).mean())
        stats["loss"] = stats["actor_loss"] + 0.5 * mse
    if supervised_loss is not None:
        stats["supervised_updates"] = len(supervised)
        if supervised:
            stats["supervised_loss"] = float(torch.stack(supervised).mean())
    return stats
