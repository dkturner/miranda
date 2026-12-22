"""On-policy collection and clipped PPO updates for the standing controller."""
from dataclasses import dataclass
from math import log, pi

import torch
from torch import nn

from .body import DT, DEFAULT_DURATION_SECONDS, GOAL_FIELDS, perturb_excitation


POLICY_INTERVAL = 4  # 15 decisions per simulated second.


def network(inputs, outputs):
    return nn.Sequential(nn.Linear(inputs, 24), nn.Tanh(), nn.Linear(24, outputs))


class Policy(nn.Module):
    def __init__(self, env):
        super().__init__()
        inputs, outputs = env.observe().shape[1], env.body.actions
        self.layout = {"version": 3, "inputs": inputs, "hidden": 24, "joints": [
            name for name, _, _ in env.body.joints], "goals": list(getattr(env, "goal_fields", GOAL_FIELDS))}
        self.layout["muscle_feedback"] = ["strain", "tension"]
        self.actor = network(inputs, outputs)
        self.critic = network(inputs, 1)
        self.log_std = nn.Parameter(torch.full((outputs,), -.9))
        nn.init.orthogonal_(self.actor[-1].weight, gain=.03)
        nn.init.constant_(self.actor[-1].bias, -1.)
        initial = getattr(env, "initial_excitation", None)
        if initial is not None:
            with torch.no_grad():
                self.actor[-1].bias.copy_(torch.logit(initial))

    def log_probability(self, mean, action):
        # Store the Gaussian logits before the sigmoid. The change-of-variables
        # term is identical for both policies and cancels in their PPO ratio.
        log_std = self.log_std.clamp(-4, 1)
        error = (action-mean) * torch.exp(-log_std)
        return (-.5*error.square() - log_std - .5*log(2*pi)).sum(-1)

    def value(self, obs):
        return self.critic(obs).squeeze(-1)


@dataclass
class EpisodeResult:
    reward: torch.Tensor
    duration: torch.Tensor
    work_j: torch.Tensor
    hold_j: torch.Tensor

    def fitness(self, weight):
        return self.reward - weight*(self.work_j + self.hold_j)/1000


def gae(rewards, values, continuing, gamma=.99, lam=.95):
    # Episodes end on a fall or at the configured episode horizon.
    advantages = torch.empty_like(rewards)
    carry = next_value = torch.zeros_like(values[0])
    for t in reversed(range(len(rewards))):
        discount = gamma * continuing[t]
        delta = rewards[t] + discount*next_value - values[t]
        carry = delta + discount*lam*carry
        advantages[t] = carry
        next_value = values[t]
    return advantages


@torch.no_grad()
def rollout(env, policy, tilts, weight, ready, *, generator=None, champion=None, noise_percent=0.,
            duration_seconds=DEFAULT_DURATION_SECONDS, noise_groups=1):
    """Collect training episodes, paired trials, or standalone champion trials (policy=None)."""
    paired = champion is not None and policy is not None
    env.reset(tilts)
    alive = torch.ones(env.batch, dtype=torch.bool, device=env.place)
    totals = torch.zeros((4, env.batch), device=env.place)
    steps = []
    limit = round(duration_seconds / DT)
    for t in range(0, limit, POLICY_INTERVAL):
        obs = env.observe()
        if champion is None:
            mean = policy.actor(obs)
            noise = torch.randn(mean.shape, generator=generator, device=env.place)
            action = mean + noise*policy.log_std.clamp(-4, 1).exp()
            logp, value = policy.log_probability(mean, action), policy.value(obs)
        elif paired:
            old, new = obs.chunk(2)
            action = torch.cat((champion(old), policy.actor(new)))
        else:
            action = champion(obs)
        target = action.sigmoid()
        decision_alive = alive
        decision_reward = torch.zeros_like(totals[0])
        for _ in range(min(POLICY_INTERVAL, limit-t)):
            if not ready():
                return None
            excitation = perturb_excitation(target, noise_percent, generator, paired=paired, groups=noise_groups)
            reward, fall = env.step(excitation)
            continuing = alive & ~fall
            work = torch.where(alive & env.valid, env.work_j, 0.)
            hold = torch.where(alive & env.valid, env.hold_j, 0.)
            reward = torch.where(continuing, reward, 0.)
            totals[0] += reward
            totals[1] += continuing
            totals[2] += work
            totals[3] += hold
            # Preserve the full energy estimate in the score. For learning, bound the
            # effort cost so an early fall cannot save more than staying upright earns.
            decision_reward += reward - (weight*(work+hold)/1000).clamp_max(.5*DT) - 2.*(alive & fall)
            alive = continuing
        if champion is None:
            steps.append((obs, action, logp, value, decision_reward, decision_alive, alive))
        if not alive.any().item():
            break
    result = EpisodeResult(totals[0], totals[1]*DT, totals[2], totals[3])
    if champion is not None:
        return result, None
    obs, actions, logp, values, rewards, mask, continuing = map(torch.stack, zip(*steps))
    adv = gae(rewards, values, continuing)
    returns = (adv + values)[mask]
    adv = adv[mask]
    adv = (adv - adv.mean()) / adv.std(unbiased=False).clamp_min(1e-6)
    return result, (obs[mask], actions[mask], logp[mask], returns, adv)


def update(policy, optimizer, batch, generator, ready):
    obs, actions, old_logp, returns, advantages = batch
    losses = []
    for _ in range(4):
        order = torch.randperm(len(obs), generator=generator, device=obs.device)
        for idx in order.split(256):
            if not ready():
                return None
            logp = policy.log_probability(policy.actor(obs[idx]), actions[idx])
            ratio = (logp - old_logp[idx]).exp()
            adv = advantages[idx]
            surrogate = torch.minimum(ratio*adv, ratio.clamp(.8, 1.2)*adv)
            value_error = (policy.value(obs[idx])-returns[idx]).square().mean()
            entropy = (policy.log_std.clamp(-4, 1) + .5*(1+log(2*pi))).sum()
            loss = -surrogate.mean() + .5*value_error - .001*entropy
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), .5, error_if_nonfinite=True)
            optimizer.step()
            losses.append(loss.detach())
    return torch.stack(losses).mean().item()
