"""On-policy, student-only 60 Hz PPO. No controller, demonstrations or BC loss."""

from math import isfinite, log, pi, sqrt

import numpy as np
import torch

DT = 1.0 / 60
# Preserve the original 15 Hz discount and GAE time constants.
GAMMA, LAMBDA = 0.99**0.25, 0.95**0.25
KL_LIMIT = 0.025
CLIP = 0.2


def log_prob(raw, mean, log_std):
    """Density of the sampled commands before any actuator bounds or noise."""
    z = (raw - mean) * torch.exp(-log_std)
    return (-0.5 * z.square() - log_std - 0.5 * log(2 * pi)).sum(-1)


def kl_divergence(old_mean, old_log_std, mean, log_std):
    """Mean KL(old || new) across states, summed over the independent actions."""
    delta = old_log_std - log_std
    z = (old_mean - mean) * torch.exp(-log_std)
    return (0.5 * torch.expm1(2 * delta) - delta + 0.5 * z.square()).sum(-1).mean()


def gae(rewards, values, done, bootstrap):
    """Inputs [ticks, lanes]. Bootstrap only from a continuing lane."""
    result = torch.empty_like(rewards)
    tail = torch.zeros_like(bootstrap)
    next_value = bootstrap
    for i in reversed(range(len(rewards))):
        future = torch.where(done[i], 0.0, next_value + LAMBDA * tail)
        tail = rewards[i] + GAMMA * future - values[i]
        result[i] = tail
        next_value = values[i]
    return result


@torch.no_grad()
def _limit_step(model, obs, old_mean, old_log_std, before):
    """Reduce a large Adam step on the same minibatch, preserving its moments.

    A small raw Gaussian std on 67 channels can otherwise undo imitation in
    one update. The bound is local to these states. Report the full-block KL too.
    """
    scale = 1.0
    for _ in range(8):
        mean, _ = model(obs)
        kl = float(kl_divergence(old_mean, old_log_std, mean, model.log_std.clamp(-8.0, -1.0)))
        if not isfinite(kl):
            raise FloatingPointError("Nonfinite PPO KL after Adam step")
        if kl <= KL_LIMIT:
            return scale
        fraction = min(0.5, sqrt(0.5 * KL_LIMIT / kl))
        for p, prev in before:
            p.lerp_(prev, 1.0 - fraction)
        scale *= fraction
    for p, prev in before:
        p.copy_(prev)
    return 0.0


class Rollout:
    """Keep live lanes across updates. Restore RNGs on a fresh-episode resume."""

    def __init__(self, env, seed, noise, energy_weight, pushes=False):
        if not 0 <= noise <= 100 or not isfinite(energy_weight) or energy_weight < 0:
            raise ValueError("Invalid noise percentage or energy weight")
        self.env, self.noise, self.energy_weight = env, noise, energy_weight
        # Pushes are configured in the environment by the caller.
        self.pushes = bool(pushes)
        self.action_rng, self.noise_rng, self.batch_rng = (
            torch.Generator(device=env.place).manual_seed(seed + i) for i in range(3)
        )
        self.tilts = np.random.default_rng(seed + 3)

    def state_dict(self):
        return {
            "action": self.action_rng.get_state(),
            "noise": self.noise_rng.get_state(),
            "batch": self.batch_rng.get_state(),
            "tilts": self.tilts.bit_generator.state,
        }

    def load_state_dict(self, state):
        self.action_rng.set_state(state["action"].cpu())
        self.noise_rng.set_state(state["noise"].cpu())
        self.batch_rng.set_state(state["batch"].cpu())
        self.tilts.bit_generator.state = state["tilts"]

    @torch.no_grad()
    def _collect(self, model, steps):
        env = self.env
        log_std = model.log_std.clamp(-8.0, -1.0).detach().clone()
        std = log_std.exp()
        totals = torch.zeros(8, device=env.place)
        rows = []
        # Independent reset stream; the sequence does not depend on falls.
        tilts = self.tilts.uniform(-0.035, 0.035, size=(steps, env.batch, 2))
        for i in range(steps):
            obs = env.observe().clone()
            mean, value = model(obs)
            if mean.shape != (env.batch, 67) or value.shape != (env.batch,):
                raise ValueError("Expected 67 policy outputs and one scalar value per lane")
            eps = torch.randn(
                mean.shape, device=env.place, generator=self.action_rng, dtype=mean.dtype
            )
            raw = mean + std * eps
            lp = log_prob(raw, mean, log_std)
            score, fall = env.act(raw.clone(), self.noise, self.noise_rng)
            valid = (
                env.valid
                & torch.isfinite(score)
                & torch.isfinite(env.work_j)
                & torch.isfinite(env.hold_j)
            )
            done = fall | ~valid
            task = torch.where(done, 0.0, score)
            work = torch.where(valid, env.work_j, 0.0)
            hold = torch.where(valid, env.hold_j, 0.0)
            raw_cost = self.energy_weight * (work + hold) / 1000.0
            cost = raw_cost.clamp_max(0.5 * DT)
            reward = task - cost - 2.0 * done
            totals += torch.stack(
                (task, work, hold, raw_cost, cost, raw_cost > cost, valid & fall, ~valid)
            ).sum(dim=1)
            rows.append((obs, raw, mean, lp, value, reward, done))
            lanes = done.nonzero(as_tuple=True)[0].tolist()
            if lanes:
                env.reset(tilts[i, lanes], instances=lanes)

        _, final = model(env.observe())
        obs, raw, means, old_lp, values, rewards, done = map(torch.stack, zip(*rows))
        adv = gae(rewards, values, done, final)
        returns = (adv + values).flatten()
        adv = adv.flatten()
        if len(adv) > 1:
            adv = (adv - adv.mean()) / adv.std(unbiased=False).clamp_min(1e-6)
        total = env.batch * steps
        task, work, hold, uncapped, charged, capped, falls, invalid = totals.tolist()
        seconds = total * DT
        valid_seconds = max(total - invalid, 1) * DT
        metrics = {
            "samples": total,
            "falls": int(falls),
            "invalid": int(invalid),
            "reward_per_s": float(rewards.sum()) / seconds,
            "task_per_s": task / seconds,
            "work_W": work / valid_seconds,
            "hold_W": hold / valid_seconds,
            "raw_penalty_per_s": uncapped / seconds,
            "penalty_per_s": charged / seconds,
            "effort_clip_fraction": capped / max(total - invalid, 1),
        }
        return (
            obs.flatten(0, 1),
            raw.flatten(0, 1),
            means.flatten(0, 1),
            old_lp.flatten(),
            log_std,
            returns,
            adv,
        ), metrics

    def update(self, model, optimizer, steps=256, epochs=4, minibatch=1024):
        """Collect one fresh block, then train with fixed observation statistics."""
        if min(steps, epochs, minibatch) <= 0:
            raise ValueError("PPO block dimensions must be positive")
        # Disable any dropout and running-stat updates; gradients remain enabled.
        model.eval()
        batch, metrics = self._collect(model, steps)
        obs, raw, old_mean, old_lp, old_ls, returns, adv = batch
        losses = []
        min_scale = 1.0
        stopped = False
        for _ in range(epochs):
            order = torch.randperm(len(obs), generator=self.batch_rng, device=obs.device)
            for idx in order.split(minibatch):
                x, ref = obs[idx], old_mean[idx]
                mean, value = model(x)
                ls = model.log_std.clamp(-8.0, -1.0)
                change = log_prob(raw[idx], mean, ls) - old_lp[idx]
                if not losses:
                    error = float(change.detach().abs().max())
                    if not isfinite(error) or error > 0.01:
                        raise RuntimeError(f"PPO initial log ratio mismatch: {error:g}")
                    metrics["initial_log_ratio_error"] = error
                if float(kl_divergence(ref, old_ls, mean.detach(), ls.detach())) >= KL_LIMIT:
                    stopped = True
                    break
                ratio = change.exp()
                clipped = ratio.clamp(1 - CLIP, 1 + CLIP)
                policy_loss = -torch.minimum(ratio * adv[idx], clipped * adv[idx]).mean()
                value_loss = (value - returns[idx]).square().mean()
                # Small entropy bonus. Only the variable part is needed.
                loss = policy_loss + 0.5 * value_loss - 0.001 * ls.sum()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5, error_if_nonfinite=True)
                before = [(p, p.detach().clone()) for p in model.parameters() if p.grad is not None]
                optimizer.step()
                scale = _limit_step(model, x, ref, old_ls, before)
                min_scale = min(min_scale, scale)
                losses.append(torch.stack((loss, policy_loss, value_loss)).detach())
                if scale < 1.0:
                    stopped = True
                    break
            if stopped:
                break

        with torch.no_grad():
            mean, value = model(obs)
            ls = model.log_std.clamp(-8.0, -1.0)
            kl = kl_divergence(old_mean, old_ls, mean, ls)
            log_ratio = log_prob(raw, mean, ls) - old_lp
            clipped = ((log_ratio < log(1 - CLIP)) | (log_ratio > log(1 + CLIP))).float()
            loss, policy_loss, value_loss = torch.stack(losses).mean(0).tolist()
            metrics.update(
                loss=loss,
                policy_loss=policy_loss,
                value_loss=value_loss,
                optimizer_steps=len(losses),
                early_stop=int(stopped),
                min_step_scale=min_scale,
                kl=float(kl),
                clip_fraction=float(clipped.mean()),
                action_std=float(ls.exp().mean()),
                value_mean=float(value.mean()),
            )
        if not all(isfinite(v) for v in metrics.values()):
            raise FloatingPointError("Nonfinite PPO update metrics")
        return metrics
