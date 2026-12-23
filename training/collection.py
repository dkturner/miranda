"""Continuing, fixed-quota on-policy blocks. Each lane contributes one sample per decision."""
import time

import torch

from .control import decision_target, step_controlled
from .body import DT
from .ppo import EpisodeResult, gae


class Collector:
    def __init__(self, env, tilts, horizon=None):
        self.env = env
        self.horizon = horizon  # Optional artificial horizon in decisions, independent of evaluation.
        if getattr(env, "stance", None) is not None:
            env.stance.pushes.enabled = True
        env.reset(tilts)
        self.age = torch.zeros(env.batch, dtype=torch.long, device=env.place)
        self.seconds = torch.zeros(env.batch, device=env.place)

    @torch.no_grad()
    def collect(self, policy, generator, rng, weight, noise, ready):
        env, config = self.env, policy.config
        totals = self.seconds.new_zeros(4, env.batch)
        observations, actions, logps, values, rewards, finals, bootstraps, traces = ([] for _ in range(8))
        bend_sum = self.seconds.new_zeros(())
        causes = {}
        clipping = self.seconds.new_zeros(2)
        near_bound = self.seconds.new_zeros(())
        resets = 0
        reset_seconds = 0.
        finished_time = self.seconds.new_zeros(())
        fall_count = invalid_count = clipped = valid_ticks = self.seconds.new_zeros(())
        diagnostic_sum = peak = None
        for decision in range(config.block_steps):
            obs = env.observe()
            mean = policy.actor(obs)
            action = mean + torch.randn(mean.shape, device=env.place, generator=generator)*policy.log_std.clamp(-4,1).exp()
            observations.append(obs)
            actions.append(action)
            logps.append(policy.log_probability(mean, action))
            values.append(policy.value(obs))
            if getattr(env, "stance", None) is not None:
                near_bound += (action.tanh().abs() >= .95).sum()
            target = decision_target(env, action)
            alive = torch.ones_like(self.age, dtype=torch.bool)
            reward = torch.zeros_like(self.seconds)
            for _ in range(config.interval):
                if not ready():
                    return None
                task_reward, fall = step_controlled(env, target, noise, generator)
                valid = alive & env.valid
                continuing = valid & ~fall
                terminal = alive & ~continuing
                remaining = terminal
                for cause, test in getattr(env, "failure_tests", {}).items():
                    hits = remaining & test
                    causes[cause] = causes.get(cause, 0) + hits.sum()
                    remaining = remaining & ~test
                if getattr(env,"stance",None) is not None:
                    clipping += torch.stack((env.stance.projections[valid].sum(),env.stance.noise_clipping[valid].sum()))
                work = torch.where(valid, env.work_j, 0.)
                hold = torch.where(valid, env.hold_j, 0.)
                earned = torch.where(continuing, task_reward, 0.)
                penalty = weight*(work+hold)/1000
                reward += earned - penalty.clamp_max(.5*DT) - 2*terminal
                totals += torch.stack((earned, continuing, work, hold))
                if hasattr(env, "waist_bend"):
                    bend_sum += torch.where(continuing, env.waist_bend, 0.).sum()
                self.seconds += continuing*DT
                clipped = clipped + (valid & (penalty > .5*DT)).sum()
                valid_ticks = valid_ticks + valid.sum()
                invalid_count = invalid_count + (alive & ~env.valid).sum()
                fall_count = fall_count + (valid & fall).sum()
                if hasattr(env, "muscle_diagnostics"):
                    metrics = torch.where(valid[:, None, None], env.muscle_diagnostics, 0.).sum(0)
                    diagnostic_sum = metrics if diagnostic_sum is None else diagnostic_sum + metrics
                    highest = torch.where(valid[:, None], env.peak_raw_nm, 0.).amax(0)
                    peak = highest if peak is None else torch.maximum(peak, highest)
                alive = continuing
            self.age += 1
            # Only live lanes have a bootstrap value. Gather before resetting.
            final = torch.zeros_like(reward)
            final[alive] = policy.value(env.observe()[alive])
            done = ~alive if self.horizon is None else ~alive | (self.age >= self.horizon)
            rewards.append(reward)
            finals.append(final)
            bootstraps.append(alive)
            traces.append(~done if decision+1 < config.block_steps else torch.zeros_like(alive))
            # Draw once for every lane, independently of which lanes terminated.
            tilts = rng.uniform(-.035, .035, (env.batch, 2))
            lanes = torch.where(done)[0].tolist()
            if lanes:
                finished_time += self.seconds[lanes].sum()
                self.seconds[lanes] = 0.
                self.age[lanes] = 0
                start = time.perf_counter()
                env.reset(tilts[lanes], instances=lanes)
                reset_seconds += time.perf_counter()-start
                resets += len(lanes)

        r, v, f, b, tr = map(torch.stack, (rewards, values, finals, bootstraps, traces))
        decay = config.interval/4
        adv = gae(r, v, f, b, tr, gamma=.99**decay, lam=.95**decay)
        returns = (adv+v).flatten()
        adv = adv.flatten()
        adv = (adv-adv.mean())/adv.std(unbiased=False).clamp_min(1e-6)
        batch = (*(torch.cat(items) for items in (observations, actions, logps)), returns, adv)
        result = EpisodeResult(totals[0], totals[1]*DT, totals[2], totals[3])
        report = dict(optimized_reward_sum=r.sum().item(), failure_causes={k:int(v.item()) for k,v in causes.items()},
                      samples=len(adv), resets=resets, reset_seconds=reset_seconds,
                      falls=int(fall_count.item()), invalid=int(invalid_count.item()),
                      completed_seconds=finished_time.item(), valid_ticks=int(valid_ticks.item()),
                      effort_clip_fraction=(clipped/valid_ticks.clamp_min(1)).item())
        if getattr(env, "stance", None) is not None:
            report["projection_fraction"], report["post_noise_clipping"] = (clipping/valid_ticks.clamp_min(1)).tolist()
            report["residual_bound_fraction"] = near_bound.item() / (len(adv)*actions[0].shape[-1])
        if hasattr(env, "waist_bend"):
            ticks = totals[1].sum().item()
            report["mean_waist_bend_deg"] = torch.rad2deg(bend_sum).item()/ticks if ticks else None
        if diagnostic_sum is not None:
            names = ("active_pull","passive_pull","raw_Nm","saturation_fraction","reflex_delta","active_W")
            report.update(zip(names, (diagnostic_sum/valid_ticks.clamp_min(1)).T.tolist()))
            report.update(peak_abs_raw_Nm=peak.tolist(), mean_joint_work_J=result.work_j.mean().item(),
                          mean_holding_J=result.hold_j.mean().item(),
                          mean_active_effort_J=(diagnostic_sum[:, -1].sum()*DT/env.batch).item())
        result.muscle_report = report
        return result, batch
