"""On-policy collection and clipped PPO updates for the standing controller."""
from dataclasses import asdict, dataclass
from math import log, pi

import torch
from torch import nn

from . import balance
from .muscles import CURVES, FEEDBACK_HZ, INITIAL_ACTIVATION, MAX_REFLEX, SPINE_GAIN, SUBSTEPS
from .body import DT, DEFAULT_DURATION_SECONDS, GOAL_FIELDS, perturb_excitation


POLICY_INTERVAL = 4  # 15 decisions per simulated second.


def network(inputs, outputs):
    return nn.Sequential(nn.Linear(inputs, 24), nn.Tanh(), nn.Linear(24, outputs))


class Policy(nn.Module):
    def __init__(self, env):
        super().__init__()
        inputs, outputs = env.observe().shape[1], env.body.actions
        body = env.body
        joints = [name for name, _, _ in body.joints]
        muscles = [f"{j}:{sign}" for j in joints for sign in ("positive", "negative")]
        goals = list(getattr(env, "goal_fields", GOAL_FIELDS))
        axes = "xyz"
        channels = ([f"{name}.{axis}" for name in ("up", "root_velocity", "root_spin_x0.2") for axis in axes]
                    + ["pelvis_height", "torso_up"] + [f"angle.{j}" for j in joints]
                    + [f"rate_x0.1.{j}" for j in joints] + ["left_load_div350", "right_load_div350"]
                    + [f"{end}.{axis}" for end in ("left_foot", "right_foot", "left_hand", "right_hand") for axis in axes]
                    + [f"activation.{m}" for m in muscles] + goals
                    + (list(balance.SENSOR_NAMES) if getattr(body, "spatial", False) else [])
                    + [f"strain.{m}" for m in muscles] + [f"total_pull.{m}" for m in muscles])
        self.layout = dict(version=4, hidden=24, inputs=inputs, joints=joints, goals=goals,
                           observations=channels, actions=muscles, dynamics="rigid-tendon-v1",
                           curves=asdict(CURVES), hinges=[asdict(h) for h in getattr(body, "hinges", ())],
                           axes=[list(map(float, xyz)) for xyz in getattr(body, "axes", ())],
                           tick_seconds=DT, policy_interval=POLICY_INTERVAL, feedback_hz=FEEDBACK_HZ,
                           physics_substeps=getattr(body, "substeps", SUBSTEPS), initial_activation=INITIAL_ACTIVATION,
                           spinal_excitation_gain=SPINE_GAIN if getattr(env, "reflexes", False) else 0.,
                           spinal_excitation_limit=MAX_REFLEX, rewards={"standing": 1, "crouch": 1},
                           effort="absolute-work-plus-unsupported-holding-v1", observation_clip=5.)
        if getattr(body, "spatial", False):
            self.layout["rig_geometry"] = dict(parts=body.names, joints=body.joints, soles=body.sole_parts,
                                               centers=body.centers.tolist(), half_sizes=[a.tolist() for a in body.half_sizes],
                                               orientations=body.rest_rotation.as_quat().tolist(),
                                               mass_kg=body.masses.tolist(), inertia=body.inertias.tolist(),
                                               local_com=body.com_offsets.tolist())
            self.layout.update(version=5, rig="balance-v2", support=dict(
                threshold_N=balance.LOAD_THRESHOLD_N, clearance_m=balance.GROUND_CLEARANCE_M,
                filter_seconds=balance.LOAD_FILTER_SECONDS, position_gain=balance.POSITION_GAIN,
                velocity_gain=balance.VELOCITY_GAIN, max_excitation=balance.STANCE_LIMIT))
        if getattr(body, "knee_settings", None):
            self.layout["knee_joint_settings"] = dict(body.knee_settings)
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
    muscle_report: dict | None = None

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
    diagnostic_sum = peak_raw = None
    live_ticks = totals.new_zeros(())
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
            if champion is None and hasattr(env, "muscle_diagnostics"):
                valid = alive & env.valid
                metrics = torch.where(valid[:, None, None], env.muscle_diagnostics, 0.).sum(0)
                diagnostic_sum = metrics if diagnostic_sum is None else diagnostic_sum + metrics
                peak = torch.where(valid[:, None], env.peak_raw_nm, 0.).amax(0)
                peak_raw = peak if peak_raw is None else torch.maximum(peak_raw, peak)
                live_ticks += valid.sum()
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
    if diagnostic_sum is not None:
        averages = (diagnostic_sum/live_ticks.clamp_min(1)).T.tolist()
        names = ("active_pull", "passive_pull", "raw_Nm", "saturation_fraction", "reflex_delta", "active_W")
        result.muscle_report = dict(zip(names, averages))
        result.muscle_report["peak_abs_raw_Nm"] = peak_raw.tolist()
        result.muscle_report["mean_joint_work_J"] = result.work_j.mean().item()
        result.muscle_report["mean_holding_J"] = result.hold_j.mean().item()
        result.muscle_report["mean_active_effort_J"] = (diagnostic_sum[:, -1].sum()*DT/env.batch).item()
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
