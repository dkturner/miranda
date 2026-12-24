"""Measure pelvis pace after the launch ramp in unassisted physical trials."""
import math

import torch


# Points per metre of upper-body motion above the reference speed envelope.
EXCESS_MOTION_WEIGHT = .45


def effort_cost_rate(power_w, excess_m_s, energy):
    """One second of energy and excess-motion cost at these measured rates."""
    return energy * (power_w / 1000.) + EXCESS_MOTION_WEIGHT * excess_m_s


class Pace:
    def __init__(self, zeros, dt, ramp_seconds):
        self.dt = dt
        self.start_tick = round(ramp_seconds / dt)
        self.interval = max(1, round(.25 / dt))
        self.elapsed = zeros.clone()
        self.distance = zeros.clone()
        self.requested = zeros.clone()
        self.squared_error = zeros.clone()
        self.block_time = zeros.clone()
        self.previous_forward = zeros.clone()
        self.previous_goal = zeros.clone()
        self.block_distance = zeros.clone()
        self.block_goal = zeros.clone()

    def step(self, tick, forward, goal, live):
        if tick <= self.start_tick:
            self.previous_forward.copy_(forward)
            self.previous_goal.copy_(goal)
            return
        self.block_time += live * self.dt
        end_block = (tick - self.start_tick) % self.interval == 0
        # Keep each lane's last achieved distances when its trial terminates.
        delta = torch.where(live, forward - self.previous_forward, 0.)
        target = torch.where(live, goal - self.previous_goal, 0.)
        self.previous_forward = torch.where(live, forward, self.previous_forward)
        self.previous_goal = torch.where(live, goal, self.previous_goal)
        self.block_distance += delta
        self.block_goal += target
        self.distance += delta
        self.requested += target
        self.elapsed += live * self.dt
        if end_block:
            self.squared_error += self._block_error()
            self.block_time.zero_()
            self.block_distance.zero_()
            self.block_goal.zero_()

    def _block_error(self):
        return (self.block_distance - self.block_goal).square() / self.block_time.clamp_min(self.dt)

    def results(self):
        duration = self.elapsed.clamp_min(self.dt)
        error = self.squared_error + self._block_error()
        return self.distance / duration, self.requested / duration, (error / duration).sqrt()


def contact_slip(state, foot_load):
    """Tangential speed under the currently loaded feet, weighted by normal force."""
    weights = torch.where(state["contact"], foot_load, 0.)
    return (state["slip"] * weights).sum(1) / weights.sum(1).clamp_min(1.)


def form_reward(state, slip):
    """Steer along the requested direction during forward, supported motion."""
    heading = (state["yaw"] / .35).square()
    side = (state["lateral"] / .12).square()
    skid = (slip / .25).square()
    # Giving the motor a posture bonus at rest favours avoiding the first step.
    advancement = (state["speed"] / .30).clamp(0., 1.) * state["contact"].any(1)
    return advancement * (.14 / (1 + heading) + .12 / (1 + side) + .10 / (1 + skid))


class WalkingForm:
    def __init__(self, zeros):
        self.ticks = zeros.clone()
        self.loaded = zeros.clone()
        self.square_yaw = zeros.clone()
        self.square_lateral = zeros.clone()
        self.slip = zeros.clone()
        self.steps = zeros.clone()
        self.planted = zeros.clone()
        self.last_side = zeros.clone()
        self.last_time = torch.full_like(zeros, -1.)
        self.lead = zeros.clone()

    def landing(self, state, count, side, seconds, live):
        new = (count > self.steps) & live
        self.steps = torch.where(live, count, self.steps)
        lead = side * (state["foot_forward"][:, 0] - state["foot_forward"][:, 1])
        self.lead += torch.where(new, lead, 0.)
        planted = (new & (side != self.last_side) & (seconds - self.last_time >= .20)
                   & (lead >= .045) & (state["yaw"].abs() <= math.radians(35))
                   & (state["lateral"].abs() <= .20))
        self.planted += planted
        self.last_side = torch.where(planted, side, self.last_side)
        self.last_time = torch.where(planted, seconds, self.last_time)

    def step(self, state, foot_load, live):
        contact = live & state["contact"].any(1)
        self.ticks += live
        self.loaded += contact
        self.square_yaw += torch.where(live, state["yaw"].square(), 0.)
        self.square_lateral += torch.where(live, state["lateral"].square(), 0.)
        self.slip += torch.where(contact, contact_slip(state, foot_load), 0.)

    def results(self, controlled, pace=None):
        ticks = self.ticks.clamp_min(1)
        heading = (self.square_yaw / ticks).sqrt()
        lateral = (self.square_lateral / ticks).sqrt()
        slip = self.slip / self.loaded.clamp_min(1)
        straight = (controlled & (self.loaded > 0) & (self.planted >= 4) & (heading <= math.radians(15)) &
                    (lateral <= .12) & (slip <= .25))
        gait = {}
        if pace is not None:
            speed, requested, error = pace
            on_pace = ((speed-requested).abs() <= .15) & (speed > 0) & (error <= .45)
            gait = {"paced_two_advancing": (on_pace & (self.planted >= 2)).float(),
                    "paced_three_advancing": (on_pace & (self.planted >= 3)).float()}
        return dict(**gait, heading_rms_deg=torch.rad2deg(heading), lateral_rms_m=lateral,
                    stance_slip_m_s=slip, advancing_placements=self.planted,
                    two_advancing=(self.planted >= 2).float(), three_advancing=(self.planted >= 3).float(),
                    four_advancing=(self.planted >= 4).float(),
                    mean_landing_lead_m=self.lead/self.steps.clamp_min(1), straight_walk=straight.float())


def qualified(completed, steps, distance, target, speed, requested_speed, speed_rmse):
    """At least four loaded advancing landings, full trial, correct pace and travel."""
    return (completed & (steps >= 4) & ((distance-target).abs() <= .24) &
            ((speed-requested_speed).abs() <= .10) & (speed_rmse <= .45))


def landing_tier(walk, control):
    milestones = ("two_touchdowns", "three_touchdowns", "four_touchdowns", "two_advancing",
                  "paced_two_advancing", "three_advancing", "paced_three_advancing", "four_advancing",
                  "controlled_walk", "straight_walk")
    return max((i for i, key in enumerate(milestones, 1) if walk.get(key, 0.) - control.get(key, 0.) >= .25), default=0)


def walking_score(walk, control):
    """Prefer a controlled full clip, then sustained command-specific steps and pace."""
    def difference(key):
        return max(0., walk[key] - control[key])
    # A static actor may stay upright for four seconds; a walking champion
    # must retain its repeatable, command-dependent landing milestone.
    tier = landing_tier(walk, control)
    form = 0.
    if "heading_rms_deg" in walk:
        form = .18 * max(0., walk["advancing_placements"]-control["advancing_placements"]) + (.16 / (1 + walk["heading_rms_deg"] / 15.) +
                .12 / (1 + walk["lateral_rms_m"] / .12) +
                .12 / (1 + walk["stance_slip_m_s"] / .25)) * walk["clip_fraction"]
    # Retain selection pressure for real transfers at the requested speed
    # between discrete milestones, including the first few passing trials.
    paced = sum(w * max(0., walk.get(key, 0.) - control.get(key, 0.))
                for key, w in (("paced_two_advancing", .6), ("paced_three_advancing", 1.2),
                               ("three_advancing", 1.2), ("four_advancing", 2.4)))
    return (form + paced - walk.get("effort_cost_per_s", 0.) + 10 * tier + 4 * difference("controlled_walk") + difference("four_touchdowns") +
            .6 * difference("three_touchdowns") + .25 * difference("two_touchdowns") +
            .6 * walk["completed_clip"] + .35 * walk["clip_fraction"] +
            .30 * walk["clip_fraction"] / (1 + walk["pace_rmse_m_s"] / .30) +
            .15 * walk["clip_fraction"] / (1 + walk["marker_error_m"] / .12))


def preserves_form(walk, prior):
    """Reject a bigger step count bought through a much larger twist, drift or skid."""
    limits = {"heading_rms_deg": 15., "lateral_rms_m": .12, "stance_slip_m_s": .25}
    if not all(k in prior and k in walk for k in limits):
        return True
    if "effort_cost_per_s" in prior and "effort_cost_per_s" in walk:
        old_cost = prior["effort_cost_per_s"]
        if walk["effort_cost_per_s"] > old_cost + max(.12, .2 * old_cost):
            return False
    if walk.get("straight_walk", 0.) > prior.get("straight_walk", 0.):
        return True
    pace = prior.get("requested_speed_m_s", 0.)
    if pace > 0 and prior.get("post_ramp_speed_m_s", 0.) >= .5*pace:
        if walk.get("post_ramp_speed_m_s", pace) < .25*pace:
            return False
    if (walk.get("seconds", 0.) < .85*prior.get("seconds", 0.) and
            walk.get("three_advancing", 0.) <= prior.get("three_advancing", 0.)):
        return False
    if walk.get("two_advancing", 0.) >= prior.get("two_advancing", 0.) + .25:
        limits["stance_slip_m_s"] = .35
    return all(walk[k] <= max(limit, 1.30 * prior[k]) for k, limit in limits.items())
