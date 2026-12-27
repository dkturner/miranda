"""On-policy practice taking over an actual walking launch in Hotfish."""
import numpy as np
import torch

from . import ppo
from .course import NAMES
from .walk_cycle import CyclicStepTeacher
from .walk_first_step import FirstStepTeacher
from .walk_metrics import EXCESS_MOTION_WEIGHT, contact_slip, effort_cost_rate, form_reward
from .tasks import WALK


def ready_to_take_over(target, count, air_time, swing_peak, loaded, last_side, dt):
    """Recognise a previously loaded, airborne foot before its next eligible strike."""
    swing = (loaded > 0) & (air_time >= 2 * dt) & (swing_peak >= .008)
    # A second step has to use the other foot.
    swing = swing & torch.stack((last_side != 1, last_side != -1), dim=1)
    return (target > 0) & (count == target - 1) & swing.any(1)


def fore_support_gap(poses, half_sizes, loads, com_y):
    """Forward COM distance beyond the foremost load-bearing sole, in metres."""
    x, y, z, w = poses[..., 3:].unbind(-1)
    world_y = torch.stack((2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w)), -1)
    front = -poses[..., 1] + (world_y.abs() * half_sizes).sum(-1)
    loaded = loads > 6.
    edge = front.masked_fill(~loaded, -torch.inf).flatten(1).amax(1)
    return torch.where(loaded.flatten(1).any(1), (-com_y - edge).clamp_min(0.), 0.)


def forward_capture_gap(poses, half, loads, previous_com, current_com, dt, height, requested):
    """Distance the lead sole must gain to catch excess forward momentum."""
    speed = (previous_com[:,1] - current_com[:,1]) / dt
    extra = (speed - requested).clamp_min(0.) * (height.clamp_min(.1) / 9.81).sqrt()
    return fore_support_gap(poses, half, loads, current_com[:,1] - extra)


def lateral_capture_gap(poses, half, loads, previous_com, current_com, dt, height):
    """Distance of the extrapolated COM outside the loaded sole span across the path."""
    x, y, z, w = poses[..., 3:].unbind(-1)
    axis = torch.stack((1 - 2*(y*y + z*z), 2*(x*y - w*z), 2*(x*z + w*y)), -1)
    radius = (axis.abs() * half).sum(-1)
    loaded = loads > 6.
    lower = (poses[...,0] - radius).masked_fill(~loaded, torch.inf).flatten(1).amin(1)
    upper = (poses[...,0] + radius).masked_fill(~loaded, -torch.inf).flatten(1).amax(1)
    speed = (current_com[:,0] - previous_com[:,0]) / dt
    capture = current_com[:,0] + speed*(height.clamp_min(.1)/9.81).sqrt()
    gap = torch.maximum(lower - capture, capture - upper).clamp_min(0.)
    return torch.where(loaded.flatten(1).any(1), gap, 0.)


class LandingLoads:
    """Detect one sustained load acceptance per qualified touchdown."""
    def __init__(self, env):
        self.side = torch.zeros_like(env.task.skill)
        self.age = torch.zeros_like(self.side)
        self.hold = torch.zeros_like(self.side)
        self.weight = 9.81 * env.mass.sum()
        self.max_ticks = round(.25 / env.dt)
        self.hold_ticks = max(1, round(.05 / env.dt))

    def reset(self, ids):
        self.side[ids] = 0
        self.age[ids] = 0
        self.hold[ids] = 0

    def update(self, start, last_side, load):
        self.side = torch.where(start, last_side.to(self.side.dtype), self.side)
        foot_load = torch.where(self.side == 1, load[:, 0], load[:, 1])
        supporting = (foot_load >= .25 * self.weight) & (foot_load >= .4 * load.sum(1))
        self.age = torch.where(start, 0, self.age) + 1
        self.hold = (torch.where(start, 0, self.hold) + 1) * supporting
        accepted = (self.side != 0) & (self.hold >= self.hold_ticks) & (self.age <= self.max_ticks)
        self.side.masked_fill_(accepted | (self.age >= self.max_ticks), 0)
        return accepted


def transfer_utility(speed, requested, overhang, accepted, steps):
    """Reward pace, catching the body and subsequent *qualified* foot placements."""
    pace_error = ((speed - requested).abs() / .45).clamp(max=4.)
    missed_support = ((overhang - .06).clamp_min(0.) / .20).clamp(max=3.)
    rate = .40 * (1. - pace_error) - .30 * missed_support
    # The ordinary task already rewards every strike. Give extra credit for
    # extending the launch, scaled down for a footfall in a forward tumble.
    caught = (.30 / (.30 + (speed - requested).abs())) * (.10 / (.10 + overhang))
    transfer = accepted * (.10 + .20 * (steps >= 3)) * caught
    return rate, transfer


def foot_placement(state, target_forward, next_travel, load, landing_side, strike):
    """Pay for the indicated swing, weight on its opposite foot, and a passing landing."""
    weight = load / load.sum(1, keepdim=True).clamp_min(1.)
    swing = (next_travel / .035).clamp(0., 1.)
    desired_lead = target_forward[:, 0] - target_forward[:, 1]
    actual_lead = state["foot_forward"][:, 0] - state["foot_forward"][:, 1]
    match = .085 / (.085 + (actual_lead-desired_lead).abs())
    stance = (swing * weight.flip(1)).sum(1).clamp_max(1.)
    posture = ((state["up"]-.65)/.30).clamp(0., 1.) / (1 + (state["yaw"]/.6).square())
    rate = .30 * stance * match * posture
    # This is additional credit for crossing in front of the stance foot.
    # A foot moving forward but landing behind its partner earns no bonus.
    passed = (landing_side * actual_lead / .10).clamp(0., 1.)
    return rate, .18 * strike * passed * match * posture


def practice_batch(rows, tail):
    obs, raw, old, val, rew, done, student, mu, sigma = map(torch.stack, zip(*rows))
    # After handover the actor retains control until a true episode end.
    # Every subsequent teacher prefix therefore lies behind a done boundary.
    adv = ppo.advantages(rew, val, done, tail)[student]
    ret = val[student] + adv
    adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-6)
    return obs[student], raw[student], old[student], adv, ret, mu[student], sigma[student]


class FallEffort:
    """Continue the learner's observed effort rate for the unplayed part of a failed walk."""
    def __init__(self, env):
        self.mean_rate = env.origin.new_zeros(env.n)
        self.samples = torch.zeros_like(env.task.age)

    def reset(self, ids):
        self.mean_rate[ids] = 0.
        self.samples[ids] = 0

    def update(self, rate, measured, fell, remaining_seconds):
        valid = measured & torch.isfinite(rate)
        self.samples += valid.long()
        delta = torch.where(valid, rate - self.mean_rate, 0.)
        self.mean_rate += delta / self.samples.clamp_min(1)
        return torch.where(fell, self.mean_rate * remaining_seconds.clamp_min(0.), 0.)


class WalkPractice:
    """Persistent rollout lanes for starts from rest, first/second swing and rehearsal."""
    def __init__(self, env, launch_actor, seed):
        self.env, self.launch_actor = env, launch_actor
        env.enable_walk_motion()
        self.ids = np.arange(env.n)
        self.fall_effort = FallEffort(env)
        self.landings = LandingLoads(env)
        self.first_step = FirstStepTeacher(env)
        self.cycle = CyclicStepTeacher(env)
        self.cycle_load = LandingLoads(env)
        self.right_tick = torch.full_like(env.task.skill, -1)
        self.cycle_goal = torch.full_like(env.task.skill, 2)
        self.cycle_count = torch.zeros_like(env.task.skill)
        self.cycle_last_tick = torch.full_like(env.task.skill, -1000)
        self.cycle_ready = torch.zeros_like(env.task.skill, dtype=torch.bool)
        self.goals = torch.zeros_like(env.task.skill)
        self.student = torch.zeros_like(self.goals, dtype=torch.bool)
        self.stride_start = torch.zeros_like(self.student)
        self.start_rng = np.random.default_rng(seed + 83)
        self.episodes = np.zeros(env.n, dtype=int)
        self.rehearsal = np.asarray([k for k in range(len(NAMES)) if k != WALK])
        env.seed(seed)
        self.reset(self.ids)

    def reset(self, ids):
        env = self.env
        # Small batches rotate lane roles to visit the same curriculum.
        slots = (ids if env.n >= 8 else ids + self.episodes[ids]) % 8
        roles = slots % 4
        alternate = (ids // 4 + self.episodes[ids]) % len(self.rehearsal)
        skills = np.where(roles == 3, self.rehearsal[alternate], WALK)
        # One in eight lanes learns to continue a clean mid-stride pose. The
        # remaining distance and phase come from the same authored four-second
        # clip. Neither this reset nor its prefix counts in from-rest scoring.
        stride = slots == 5
        env.reset(ids[~stride], skills[~stride], np.zeros((~stride).sum()))
        if stride.any():
            frames = self.start_rng.integers(round(.60 / env.dt), round(2.70 / env.dt), size=stride.sum())
            env.reset(ids[stride], skills[stride], np.zeros(stride.sum()), stride_frames=frames)
        self.stride_start[ids] = torch.as_tensor(stride, device=env.place)
        goal = torch.as_tensor(roles % 3, device=env.place)
        self.fall_effort.reset(ids)
        self.landings.reset(ids)
        self.cycle_load.reset(ids)
        self.right_tick[ids] = -1
        self.cycle_count[ids] = 0
        self.cycle_last_tick[ids] = -1000
        self.cycle_ready[ids] = False
        later = (ids//8 + self.episodes[ids]//2) % 3 == 2
        self.cycle_goal[ids] = 2 + torch.as_tensor(later, device=env.place).long()
        goal = torch.where(torch.as_tensor(slots == 6, device=env.place), 3, goal)
        # Alternate early and late handovers so the learner practices both
        # completing the second swing and balancing after a real second catch.
        cyclic = (slots == 2) & (self.episodes[ids] % 2 == 0)
        goal = torch.where(torch.as_tensor(cyclic, device=env.place), 4, goal)
        self.goals[ids] = goal
        self.student[ids] = (goal == 0) | self.stride_start[ids]
        self.episodes[ids] += 1

    @torch.no_grad()
    def collect(self, agent, steps, energy):
        if steps < 1:
            raise ValueError("Expected positive practice duration")
        env = self.env
        rows = []
        totals = torch.zeros(16, device=env.place)
        joules = env.origin.new_zeros(())
        motion = torch.zeros_like(joules)
        while len(rows) < steps or not totals[0].item():
            h = env.task._history
            take = ~self.student & ready_to_take_over(self.goals, env.task.step_count,
                       h["air_time"], h["swing_peak"], h["loaded"], h["last_support"], env.dt)
            scripted = self.goals == 3
            cyclic = self.goals == 4
            scripted_take = ~self.student & scripted & (self.right_tick >= 0) & (env.task.age >= self.first_step.ticks)
            cycle_take = ~self.student & cyclic & self.cycle_ready
            take = (take & ~(scripted | cyclic)) | scripted_take | cycle_take
            self.student |= take
            student = self.student.clone()
            walking = env.command_skill == WALK
            obs = env.observe()
            dist = agent.actor.distribution(obs)
            raw = dist.sample()
            chosen = raw.clone()
            prefix = ~student
            frozen = prefix & ~(scripted | cyclic)
            if frozen.any():
                chosen[frozen] = self.launch_actor(obs[frozen])
            guided = prefix & scripted
            if guided.any():
                ticks = env.task.age.clamp_max(self.first_step.ticks-1)
                chosen[guided] = self.first_step.action(ticks)[guided]
            cycle_prefix = prefix & cyclic
            if cycle_prefix.any():
                chosen[cycle_prefix] = self.cycle.action(env.task.age)[cycle_prefix]
            value = agent.value(obs)
            old_forward = env.target_forward()
            old_steps = env.task.step_count.clone()
            previous_com = env.poses[:,0,:3] + env.com_relative
            rate, failed, deadline, ok = env.step(chosen)
            done = failed | deadline
            ok &= ~self.stride_start
            requested = (env.target_forward() - old_forward) / env.dt
            current_com = env.poses[:,0,:3] + env.com_relative
            com_height = env.state["height"] + env.com_relative[:,2]
            soles, half = env.poses[:,env.feet], env.half[env.feet]
            gap = forward_capture_gap(soles, half, env.load, previous_com, current_com, env.dt,
                                      com_height, requested)
            lateral_gap = lateral_capture_gap(soles, half, env.load, previous_com, current_com, env.dt, com_height)
            strike = (env.task.step_count > old_steps) & ~failed
            lead = env.state["foot_forward"][:,1] - env.state["foot_forward"][:,0]
            right_placement = (strike & (h["last_support"] == -1) & (lead >= .045)
                               & (env.state["yaw"].abs() < .60) & (env.state["lateral"].abs() < .20))
            first = (guided | cycle_prefix) & right_placement & (self.right_tick < 0)
            self.right_tick = torch.where(first, env.task.age, self.right_tick)
            # Demand actual alternating passes and a loaded, upright catch
            # before taking over, even when the teacher touches down early.
            next_side = torch.where(self.cycle_count % 2 == 0, -1, 1)
            progress = (cycle_prefix & strike & (h["last_support"] == next_side) & (-next_side*lead >= .045)
                        & (env.task.age - self.cycle_last_tick >= round(.20/env.dt))
                        & (env.state["yaw"].abs() < .60) & (env.state["lateral"].abs() < .20))
            self.cycle_count += progress.long()
            self.cycle_last_tick = torch.where(progress, env.task.age, self.cycle_last_tick)
            caught = self.cycle_load.update(progress & (self.cycle_count >= self.cycle_goal),
                                            h["last_support"], env.load.sum(2))
            self.cycle_ready |= cycle_prefix & caught & (env.state["up"] > .82) & ~failed
            # Retry a missed launch. PPO never receives a made-up landing or
            # a reward/advantage for the training-only teacher prefix.
            rejected = guided & (env.task.age >= self.first_step.ticks) & (self.right_tick < 0)
            deadline = torch.where(self.cycle_goal == 3, round(3.4/env.dt), round(2.4/env.dt))
            missed_cycle = cycle_prefix & (env.task.age >= deadline) & ~self.cycle_ready
            done |= rejected | missed_cycle
            accepted = self.landings.update(strike & student & walking, h["last_support"], env.load.sum(2))
            tracking, landing = transfer_utility(env.state["speed"], requested, gap, accepted & ~failed,
                                                 env.task.step_count)
            targets = -env.clips[env.clip_ids, env.task.age][:, env.foot_sites, 1]
            next_travel = -env.upcoming_motion()[:, :2, 1]
            placement, passing = foot_placement(env.state, targets, next_travel, env.load.sum(2),
                                                h["last_support"], strike)
            form = form_reward(env.state, contact_slip(env.state, env.load.sum(2)))
            # Lateral COM normally leaves the stance foot during swing. Test
            # the catch once the landing foot supports body weight.
            catch = accepted * (.16 / (1 + (lateral_gap/.07).square()))
            two_feet = env.state["contact"].all(1)
            drift = .17 * two_feet * (lateral_gap/.16).clamp_max(1.)
            walking_rate = tracking + form + placement - drift
            reward = (ppo.reward(env, rate + walking*walking_rate, failed, ok, energy, walk_objective=True)
                      + walking*(landing + passing + catch))
            walk = student & walking
            valid_motion = ~env.bad & torch.isfinite(env.last_upper_body_excess)
            excess = torch.where(valid_motion, env.last_upper_body_excess, 0.)
            reward -= walking * (EXCESS_MOTION_WEIGHT * excess * env.dt)
            # PPO has already charged the current tick's energy. Project only
            # the time after this tick, at the rate observed since handover.
            cost_rate = effort_cost_rate(env.last_energy.clamp(0., 5000.) / env.dt, excess, energy)
            reward -= self.fall_effort.update(cost_rate, walk & valid_motion, walk & failed,
                                              (env.task.horizon - env.task.age) * env.dt)
            rows.append((obs, raw, dist.log_prob(raw), value, reward, done, student, dist.mean, dist.stddev))
            joules += torch.where(walk, env.last_energy, 0.).sum()
            motion += torch.where(walk, excess, 0.).sum()
            totals += torch.stack((student.sum(), walk.sum(), (take & (self.goals == 1)).sum(),
                                   (take & (self.goals == 2)).sum(), (failed & student).sum(),
                                   (done & student).sum(), (walk & strike & (env.task.step_count == 3)).sum(),
                                   (walk & strike & (env.task.step_count == 4)).sum(), (failed & prefix).sum(),
                                   (reward * student).sum(), (student & self.stride_start).sum(),
                                   scripted_take.sum(), rejected.sum(), (cycle_take & (self.cycle_goal == 2)).sum(),
                                   (cycle_take & (self.cycle_goal == 3)).sum(), missed_cycle.sum()))
            reset = self.ids[done.cpu().numpy()]
            if len(reset):
                self.reset(reset)
        batch = practice_batch(rows, agent.value(env.observe()))
        samples, walk, first, second, falls, episodes, thirds, fourths, prefix_falls, total_reward, stride_samples, straight_handoffs, missed, caught_handoffs, third_handoffs, missed_cycle = totals.tolist()
        return batch, dict(policy_samples=int(samples), walk_samples=int(walk),
                           walk_power_w=float(joules) / (max(walk,1)*env.dt),
                           upper_body_excess_m_s=float(motion) / max(walk,1),
                           launch_prefix_samples=len(rows)*env.n-int(samples),
                           first_swing_handoffs=int(first), second_swing_handoffs=int(second),
                           reference_start_samples=int(stride_samples), straight_handoffs=int(straight_handoffs),
                           missed_straight_prefixes=int(missed), caught_second_handoffs=int(caught_handoffs),
                           caught_third_handoffs=int(third_handoffs), missed_cycle_prefixes=int(missed_cycle),
                           falls=int(falls), episodes=int(episodes), prefix_falls=int(prefix_falls),
                           third_landings=int(thirds), fourth_landings=int(fourths),
                           reward_per_s=total_reward / (samples*env.dt))
