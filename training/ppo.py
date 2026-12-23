"""On-policy collection and clipped PPO updates for the standing controller."""
from dataclasses import asdict, dataclass
from math import log, pi

import torch
from torch import nn

from . import balance
from .muscles import CURVES, FEEDBACK_HZ, INITIAL_ACTIVATION, MAX_REFLEX, SPINE_GAIN, SUBSTEPS
from .body import DT, DEFAULT_DURATION_SECONDS, GOAL_FIELDS, perturb_excitation


POLICY_INTERVAL = 4  # 15 decisions per simulated second.


class ObservationNorm(nn.Module):
    """Parallel running moments, updated only between PPO updates."""
    def __init__(self, inputs, mask):
        super().__init__()
        self.register_buffer("mean", torch.zeros(inputs))
        self.register_buffer("variance", torch.ones(inputs))
        self.register_buffer("count", torch.tensor(0., dtype=torch.float64))
        self.register_buffer("continuous", torch.tensor(mask, dtype=torch.bool))

    @torch.no_grad()
    def fit_block(self, obs):
        var, mean = torch.var_mean(obs, dim=0, unbiased=False)
        total = self.count + len(obs)
        fraction = (len(obs)/total).to(mean.dtype)
        delta = mean-self.mean
        self.variance.copy_(self.variance*(1-fraction) + var*fraction + delta.square()*fraction*(1-fraction))
        self.mean.add_(fraction*delta)
        self.count.copy_(total)

    def forward(self, x):
        scaled = ((x-self.mean)*self.variance.clamp_min(.01).rsqrt()).clamp(-10, 10)
        return torch.where(self.continuous, scaled, x)


def network(inputs, outputs, hidden, mask=None):
    layers = [] if mask is None else [ObservationNorm(inputs, mask)]
    for width in hidden:
        layers.extend((nn.Linear(inputs, width), nn.Tanh()))
        inputs = width
    return nn.Sequential(*layers, nn.Linear(inputs, outputs))


class Policy(nn.Module):
    def __init__(self, env, config=None):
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
                           spinal_excitation_limit=MAX_REFLEX, rewards=dict.fromkeys(("standing", "crouch"), getattr(env, "reward_version", 1)),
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
        if getattr(body, "spine_settings", None):
            self.layout["shared_spine_pivot"] = dict(body.spine_settings)
        self.config = config
        hidden = (256, 256, 128) if config and config.architecture == "wide" else (24,)
        mask = None
        if config:
            self.layout.update(version=6, hidden=list(hidden), policy_interval=config.interval,
                               normalization="running-continuous-v1")
            selectors = {"stand", "crouch", "walk", "sit", "grasp"}
            mask = [name not in selectors for name in channels] if len(channels) == inputs else [True]*inputs
        self.actor = network(inputs, outputs, hidden, mask)
        self.critic = network(inputs, 1, hidden, mask)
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


def gae(rewards, values, final_values, bootstrap, trace, gamma=.99, lam=.95):
    """The final observation for each decision precedes any lane reset."""
    delta = rewards + gamma*torch.where(bootstrap, final_values, 0.) - values
    advantages = torch.empty_like(values)
    carry = torch.zeros_like(values[0])
    for t in reversed(range(len(values))):
        carry = delta[t] + gamma*lam*torch.where(trace[t], carry, 0.)
        advantages[t] = carry
    return advantages


@torch.no_grad()
def rollout(env, policy, tilts, weight, ready, *, generator=None, champion, noise_percent=0.,
            duration_seconds=DEFAULT_DURATION_SECONDS, noise_groups=1, interval=POLICY_INTERVAL, extra_noise=None):
    """Evaluate matched champion and challenger episodes with frozen statistics."""
    env.reset(tilts)
    paired = policy is not None
    alive = torch.ones(env.batch, dtype=torch.bool, device=env.place)
    totals = torch.zeros((4, env.batch), device=env.place)
    limit = round(duration_seconds/DT)
    for t in range(0, limit, interval):
        obs = env.observe()
        if paired:
            old, new = obs.chunk(2)
            logits = torch.cat((champion(old), policy.actor(new)))
        else:
            logits = champion(obs)
        target = logits.sigmoid()
        for _ in range(min(interval, limit-t)):
            if not ready():
                return None
            excitation = perturb_excitation(target, noise_percent, generator, paired=paired, groups=noise_groups,
                                             extra_noise=extra_noise)
            reward, fall = env.step(excitation)
            valid = alive & env.valid
            alive = valid & ~fall
            totals[0] += torch.where(alive, reward, 0.)
            totals[1] += alive
            totals[2] += torch.where(valid, env.work_j, 0.)
            totals[3] += torch.where(valid, env.hold_j, 0.)
        if not alive.any().item():
            break
    return EpisodeResult(totals[0], totals[1]*DT, totals[2], totals[3]), None


def update(policy, optimizer, batch, generator, ready):
    obs, actions, old_logp, returns, advantages = batch
    losses = []
    for _ in range(4):
        order = torch.randperm(len(obs), generator=generator, device=obs.device)
        for idx in order.split(policy.config.minibatch if policy.config else 256):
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
    with torch.no_grad():
        change = policy.log_probability(policy.actor(obs), actions) - old_logp
        prediction = policy.value(obs)
        variance = returns.var(unbiased=False)
        policy.update_metrics = dict(approx_kl=((change.exp()-1)-change).mean().item(),
                                     clip_fraction=((change.exp()-1).abs() > .2).float().mean().item(),
                                     explained_variance=(1-(returns-prediction).var(unbiased=False)/variance).item()
                                     if variance.item() > 1e-12 else None,
                                     action_std=policy.log_std.clamp(-4, 1).exp().mean().item())
        if policy.config:
            policy.actor[0].fit_block(obs)
            policy.critic[0].load_state_dict(policy.actor[0].state_dict())
    return torch.stack(losses).mean().item()
