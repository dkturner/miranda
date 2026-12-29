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
def collect(agent, env, course, rng, steps, energy, *, trajectory=None):
    buf = []
    current = []
    ids = np.arange(env.n)
    for tick in range(steps):
        if trajectory is not None and tick % 16 == 0:
            trajectory.capture(env)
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
    # Keep the original actor/critic parameter order and Adam IDs. The small
    # direct feedback layer needs a separate rate from the deep network.
    actor, reflex = [], []
    for name, p in agent.actor.named_parameters():
        if p.requires_grad:
            (reflex if name.startswith("balance.") else actor).append(p)
    groups = [dict(params=actor, lr=lr), dict(params=agent.critic.parameters(), lr=6e-4)]
    if reflex:
        groups.append(dict(params=reflex, lr=1.e-4, name="balance"))
    return torch.optim.Adam(groups, eps=1e-5)


def restore_optimizer(opt, saved):
    groups = saved["param_groups"]
    if len(groups) == 2 and len(opt.param_groups) == 3:
        # A pre-reflex checkpoint has no moments for the new group.
        saved = dict(saved, param_groups=[*groups, opt.state_dict()["param_groups"][2]])
    opt.load_state_dict(saved)


def actor_parameters(opt):
    return [p for i, group in enumerate(opt.param_groups) if i != 1 for p in group["params"]]


def _policy_terms(actor, batch, idx):
    obs, raw, old, adv, _, mu, sigma = batch
    dist = actor.distribution(obs[idx])
    log = dist.log_prob(raw[idx]) - old[idx]
    ratio = log.clamp(-16.0, 16.0).exp()
    with torch.no_grad():
        prior = Independent(Normal(mu[idx], sigma[idx], validate_args=False), 1)
        kl = kl_divergence(prior, dist).mean()
    gain = torch.minimum(adv[idx] * ratio, adv[idx] * ratio.clamp(0.8, 1.2))
    return -gain.mean() - 0.0001 * dist.entropy().mean(), kl


def _joint_actor_step(agent, opt, batch, chunks, kl_target, trajectory, replay):
    """One actor step over the whole rollout with a primary marker gradient."""
    params = actor_parameters(opt)
    opt.zero_grad(set_to_none=True)
    policy = divergence = 0.
    for idx in chunks:
        # Weight by samples so a short last minibatch has the right influence.
        weight = len(idx) / len(batch[0])
        loss, kl = _policy_terms(agent.actor, batch, idx)
        (loss * weight).backward()
        policy = policy + weight * loss.detach()
        divergence = divergence + weight * kl
    if float(divergence) >= 1.5 * kl_target:
        opt.zero_grad(set_to_none=True)
        return None
    policy_grad = [p.grad for p in params]
    opt.zero_grad(set_to_none=True)
    marker = trajectory.loss(agent.actor)
    marker.backward()

    def total_norm(grads):
        return torch.stack([g.norm() for g in grads if g is not None]).norm()

    primary_norm = total_norm([p.grad for p in params])

    # Loss magnitudes say little about gradient size. Cap the two secondary
    # gradients relative to the physical trajectory gradient before Adam.
    def add(grads, fraction):
        norm = total_norm(grads)
        scale = (fraction * primary_norm / norm.clamp_min(1.e-12)).clamp_max(1.)
        for p, g in zip(params, grads, strict=True):
            if g is not None:
                if p.grad is None:
                    p.grad = g * scale
                else:
                    p.grad.add_(g * scale)
        return scale

    policy_scale = add(policy_grad, .20)
    supervised = marker.detach()
    if replay is not None:
        targets = replay(agent.actor)
        grads = torch.autograd.grad(targets, params, allow_unused=True)
        supervised = supervised + add(grads, .40) * targets.detach()
    torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
    opt.step()
    return supervised, policy_scale * policy, policy_scale, primary_norm


@torch.no_grad()
def _measure_change(actor, batch, mini):
    obs, _, _, _, _, mu, sigma = batch
    total = 0.
    for x, mean, std in zip(obs.split(mini), mu.split(mini), sigma.split(mini), strict=True):
        prior = Independent(Normal(mean, std, validate_args=False), 1)
        total = total + kl_divergence(prior, actor.distribution(x)).sum()
    return float(total / len(obs))


@torch.no_grad()
def _limit_change(agent, batch, mini, before, target, kl):
    # A pre-step cutoff alone cannot catch an oversized first Adam step.
    # Shorten the parameter move while retaining the measured Adam moments.
    fraction = 1.
    for _ in range(8):
        if kl <= 1.5 * target:
            return kl, fraction
        scale = (target / kl) ** .5 if np.isfinite(kl) else 0.
        fraction *= scale
        for p, start in zip(agent.actor.parameters(), before, strict=True):
            if scale:
                p.lerp_(start, 1. - scale)
            else:
                p.copy_(start)
        kl = _measure_change(agent.actor, batch, mini)
    for p, start in zip(agent.actor.parameters(), before, strict=True):
        p.copy_(start)
    return _measure_change(agent.actor, batch, mini), 0.


def update(agent, opt, batch, epochs=4, mini=1024, kl_target=0.025, *, supervised_loss=None,
           trajectory=None):
    obs, _, _, _, ret, _, _ = batch
    if trajectory is not None:
        before = [p.detach().clone() for p in agent.actor.parameters()]
    active = True
    actor_losses = []
    supervised = []
    value_losses = []
    joint_metrics = []
    for _ in range(epochs):
        chunks = torch.randperm(len(obs), device=obs.device).split(mini)
        for idx in chunks:
            loss_v = (agent.value(obs[idx]) - ret[idx]).square().mean()
            loss = 0.5 * loss_v
            if active and trajectory is None:
                actor_loss, kl = _policy_terms(agent.actor, batch, idx)
                active = float(kl) < 1.5 * kl_target
                if active:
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
        if active and trajectory is not None:
            result = _joint_actor_step(agent, opt, batch, chunks, kl_target, trajectory, supervised_loss)
            active = result is not None
            if active:
                targets, refinement, scale, norm = result
                actor_losses.append(targets + refinement)
                supervised.append(targets)
                joint_metrics.append(torch.stack((scale, norm)))
    kl = _measure_change(agent.actor, batch, mini)
    fraction = 1.
    if trajectory is not None:
        kl, fraction = _limit_change(agent, batch, mini, before, kl_target, kl)
    lr = opt.param_groups[0]["lr"]
    factor = 0.67 if kl > kl_target * 1.5 or fraction < 1. else 1.16 if kl < kl_target * .5 else 1.
    floor = 1.e-9 if trajectory is not None else 2.e-7
    opt.param_groups[0]["lr"] = min(1.e-4, max(floor, lr * factor))
    # The KL cutoff leaves the critic running. Skipped actor minibatches
    # have no policy or supervision measurement and must not count as zeros.
    mse = float(torch.stack(value_losses).mean())
    stats = dict(kl=kl, actor_steps=len(actor_losses), critic_steps=len(value_losses), value_mse=mse, lr=lr)
    if len(opt.param_groups) == 3:
        group = opt.param_groups[2]
        stats["balance_lr"] = group["lr"]
        group["lr"] = min(3.e-4, max(1.e-7, group["lr"] * factor))
        stats["balance_weight_norm"] = float(agent.actor.balance.reflex.detach().norm())
    if actor_losses:
        stats["actor_loss"] = float(torch.stack(actor_losses).mean())
        stats["loss"] = stats["actor_loss"] + 0.5 * mse
    if joint_metrics:
        stats["ppo_scale"], stats["trajectory_grad_norm"] = torch.stack(joint_metrics).mean(0).tolist()
        stats["actor_batch_size"] = len(obs)
        stats["actor_step_fraction"] = fraction
        stats.update(trajectory.metrics(agent.actor))
    if supervised_loss is not None or trajectory is not None:
        stats["supervised_updates"] = len(supervised)
        if supervised:
            stats["supervised_loss"] = float(torch.stack(supervised).mean())
    return stats
