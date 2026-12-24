"""External task commands, dense rewards and episode-level skill tests.

Inputs use metres, seconds, radians, and the forward direction fixed at reset.
All updates are batched. Each lane owns its own clock, gait and hold history.
No pose targets, actuator overrides or torque commands are generated here.
"""

import math

import torch

from .gait import RAMP_SECONDS, nominal_speed, stride_hz

SKILLS = ("stand", "crouch", "walk", "run", "grasp")
STAND, CROUCH, WALK, RUN, GRASP = range(5)
COMMAND_NAMES = SKILLS + (
    "difficulty",
    "elapsed_fraction",
    "target_depth_m",
    "target_forward_mps",
    "rhythm_sin",
    "rhythm_cos",
    "target_lift_m",
    "target_grip_hold_s",
)


def _match(error, width):
    return torch.exp(-torch.square(error / width))


def _smooth(x):
    x = x.clamp(0.0, 1.0)
    return x.square() * (3.0 - 2.0 * x)


class Tasks:
    """The caller integrates the reward rate once and handles termination."""

    def __init__(self, batch, device, dt, height):
        self.dt, self.height = float(dt), float(height)
        if self.height <= 0 or not 0.0 < self.dt <= 1.0 / 20:
            raise ValueError("Expected positive pelvis height and a control rate of at least 20 Hz")
        self.skill = torch.zeros(batch, device=device, dtype=torch.long)
        self.age = torch.zeros_like(self.skill)
        self.horizon = torch.ones_like(self.skill)
        self.difficulty = torch.zeros(batch, device=device)
        self._one_hot = torch.eye(5, device=device)
        self._start_seconds = self.difficulty.new_tensor([1.5, 3.0, 4.0, 4.0, 3.0])
        self._extra_seconds = self.difficulty.new_tensor([4.5, 2.0, 3.0, 3.0, 3.0])
        self._history = {}
        for k in (
            "stable",
            "steady_end",
            "error_sum",
            "slip_sum",
            "loaded_ticks",
            "low_streak",
            "best_low",
            "achieved_drop",
            "rise_streak",
            "max_drop",
            "grip_streak",
            "peak_lift",
            "advance",
            "last_support",
            "flight_time",
            "flight_peak",
            "air_ticks",
            "steps",
            "flights",
            "single_ticks",
            "ever_failed",
        ):
            self._history[k] = torch.zeros_like(self.difficulty)
        for k in ("air_time", "swing_peak", "toe_off", "loaded"):
            self._history[k] = self.difficulty.new_zeros((batch, 2))
        self.reset(torch.arange(batch, device=device), self.skill.clone(), self.difficulty.clone())

    def reset(self, ids, skill, difficulty):
        """Initialise only the selected lanes, preserving all ongoing episodes."""
        self.skill[ids] = skill
        self.difficulty[ids] = difficulty.clamp(0.0, 1.0)
        d = self.difficulty[ids]
        self.horizon[ids] = (
            ((self._start_seconds[skill] + d * self._extra_seconds[skill]) / self.dt).round().long()
        )
        self.age[ids] = 0
        for value in self._history.values():
            value[ids] = 0.0

    def _goals(self):
        d = self.difficulty
        t = self.age / self.horizon
        depth = (0.08 + 0.28 * d) * (self.skill == CROUCH)
        lift = (0.06 + 0.08 * d) * (self.skill == GRASP) * (d > 0)
        duration = (0.12 + 0.68 * d) * (self.skill == GRASP)
        # A down / hold / rise cycle, parameterised by height only.
        offset = depth * _smooth((t - 0.08) / 0.28) * _smooth((0.88 - t) / 0.24)
        speed = nominal_speed(d, False) * (self.skill == WALK) + nominal_speed(d, True) * (
            self.skill == RUN
        )
        current_speed = speed * _smooth(self.age * (self.dt / RAMP_SECONDS))
        return t, depth, offset, speed, current_speed, lift, duration

    def command(self):
        phase, _, offset, nominal, speed, lift, hold = self._goals()
        moving = (self.skill == WALK) | (self.skill == RUN)
        # Optional clock for a feed-forward actor. No phase or foot order is rewarded.
        clock = (2.0 * math.pi * self.dt) * self.age * stride_hz(nominal)
        return torch.cat(
            (
                self._one_hot[self.skill],
                torch.stack(
                    (
                        self.difficulty,
                        phase,
                        offset,
                        speed,
                        clock.sin() * moving,
                        clock.cos() * moving,
                        lift,
                        hold,
                    ),
                    1,
                ),
            ),
            1,
        )

    @property
    def step_count(self):
        return self._history["steps"]

    def update_foot_contacts(self, s):
        """Count alternating landings after a real, advancing swing.

        A running flight must lead into a valid alternating strike. Missed
        ground-force samples alone, slides and two-foot hops earn no flight.
        """
        h = self._history
        dt = self.dt
        contact = s["contact"].bool()
        clearance = s["clearance"]
        loc = s["foot_forward"]
        run = self.skill == RUN
        # Register an initial grounded state before any foot can count as swinging.
        qualified = (
            (h["air_time"] >= 0.08)
            & (h["swing_peak"] >= 0.02)
            & ((loc - h["toe_off"]) >= 0.055)
            & (h["loaded"] > 0)
        )
        touch = qualified & contact
        # Simultaneous landings of both feet or a release without travel do not count.
        side = touch[:, 0].float() - touch[:, 1].float()
        strike = (side != 0) & (side != h["last_support"])
        flight = (h["flight_time"] >= 0.032) & (h["flight_peak"] >= 0.008)
        flying_strike = strike & flight
        h["steps"] += strike.float()
        h["flights"] += flying_strike.float()
        h["last_support"] = torch.where(strike, side, h["last_support"])
        h["loaded"] = torch.maximum(h["loaded"], contact.float())
        h["toe_off"] = torch.where(contact, loc, h["toe_off"])
        h["air_time"] = (h["air_time"] + dt) * (~contact)
        h["swing_peak"] = torch.maximum(h["swing_peak"], clearance) * (~contact)
        off = ~contact.any(1)
        h["flight_time"] = (h["flight_time"] + dt) * off
        h["flight_peak"] = torch.maximum(h["flight_peak"], clearance.amin(1)) * off
        h["air_ticks"] += (off & (clearance.amin(1) > 0.003)).float()
        single = contact[:, 0] ^ contact[:, 1]
        h["single_ticks"] += single.float()
        # A bounded reward pulse per step. A running step without flight earns less.
        return strike.float() * torch.where(run & ~flight, 0.35, 1.0), single

    def failed(self, s):
        return (
            s["invalid"].bool()
            | s["ground_hit"].bool()
            | (s["up"] < 0.45)
            | (s["pelvis_up"] < 0.4)
            | (s["height"] < self.height * torch.where(self.skill == CROUCH, 0.49, 0.64))
            | ((self.skill == GRASP) & s["dropped"].bool())
        )

    def step(self, s):
        """Return reward per second, failure, timeout, and completed-task success.

        Success is always false before the deadline or after any failure.
        Both failure and the observable task deadline terminate the episode.
        The caller resets that lane after recording its verdict.
        """
        h, d, dt = self._history, self.difficulty, self.dt
        stand, crouch, walk, run, grasp = (self.skill == k for k in range(5))
        t, depth, offset, speed, current_speed, lift, hold = self._goals()
        fwd, side = s["forward"], s["lateral"]
        contact = s["contact"].bool()
        grounded = contact.any(1)
        bilateral = contact.all(1)
        slip = (contact.float() * s["slip"]).sum(1) / contact.float().sum(1).clamp_min(1.0)
        h["slip_sum"] += slip
        h["loaded_ticks"] += grounded.float()
        h["advance"] = fwd.clone()
        # No station or continuous-contact requirement is imposed during running.
        failed = self.failed(s)
        strike, single = self.update_foot_contacts(s)
        posture = (s["up"] > 0.85) & (s["pelvis_up"] > 0.77)
        upright = _match(1.0 - s["up"], 0.18) * _match(1.0 - s["pelvis_up"], 0.27)
        bearing = _match(s["yaw"], 0.52)
        grip = grounded.float() * _match(slip, 0.30)
        displacement = torch.hypot(fwd, side)
        quiet = _match(displacement, 0.14) * _match(torch.hypot(s["speed"], s["side_speed"]), 0.38)
        descent = self.height - s["height"]
        h["max_drop"] = torch.maximum(h["max_drop"], descent)
        drop_error = (descent - offset).abs()
        # Require a stable finish in station. Momentary ground contact is noisy.
        stationed = (
            posture & grounded & (displacement < 0.21) & (s["yaw"].abs() < 0.65) & (slip < 0.40)
        )
        steady = (
            stationed & (descent.abs() < 0.105) & (torch.hypot(s["speed"], s["side_speed"]) < 0.34)
        )
        h["stable"] += steady.float()
        h["steady_end"] = (h["steady_end"] + dt) * steady

        # Test the actual low hold then require a separate return to high stance.
        # A bowed head, hip collapse, tipped body or one-legged fall cannot substitute.
        low = (
            (t >= 0.31)
            & (t <= 0.73)
            & bilateral
            & stationed
            & crouch
            & ((descent - depth).abs() < (0.035 + 0.035 * d))
            & (s["knee"].amin(1) > 0.16 + 0.35 * d)
        )
        h["low_streak"] = (h["low_streak"] + dt) * low
        h["best_low"] = torch.maximum(h["best_low"], h["low_streak"])
        low_achieved = h["best_low"] >= 0.20 + 0.32 * d
        # Even at the shallowest setting, the acceptance bands must not permit
        # a single constant height to pass as both low and high.
        h["achieved_drop"] = torch.where(
            low & low_achieved, torch.maximum(h["achieved_drop"], descent), h["achieved_drop"]
        )
        risen = (
            steady
            & (t >= 0.78)
            & low_achieved
            & (descent < 0.055 + 0.025 * d)
            & (h["achieved_drop"] - descent > depth * 0.45)
        )
        h["rise_streak"] = (h["rise_streak"] + dt) * risen
        height_quality = _match(drop_error, torch.where(crouch, 0.07, 0.12))
        standing_rate = (
            0.28 * upright
            + 0.24 * height_quality
            + 0.22 * quiet
            + 0.16 * grip
            + 0.06 * bilateral.float()
            + 0.04 * bearing
        )
        crouch_rate = (
            0.18 * upright
            + 0.43 * height_quality
            + 0.12 * quiet
            + 0.12 * grip
            + 0.08 * bilateral.float()
            + 0.07 * (low | risen).float()
        )

        # Smooth speed reward, positive progress, swing clearance and sparse
        # touchdown credit let the policy improve before the first full stride.
        tracking = _match(s["speed"] - current_speed, 0.25 + 0.32 * speed)
        h["error_sum"] += tracking
        straight = _match(s["side_speed"], 0.28 + 0.1 * speed) * bearing * _match(side, 0.55)
        progress = (s["speed"] / speed.clamp_min(0.25)).clamp(0.0, 1.0)
        swing = (s["clearance"] * (~contact)).amax(1)
        # First allow unloading one foot, then pay for raising it and moving
        # forward over the other. Remaining on one leg earns little credit.
        transfer = single.float() * _match(slip, 0.24)
        swing_quality = transfer * (swing / 0.055).clamp(0.0, 1.0)
        along = _match(1.0 - progress, 0.8) * straight
        gait_rate = (
            0.18 * upright
            + 0.27 * tracking
            + 0.10 * straight
            + 0.12 * along
            + 0.06 * grip
            + 0.05 * transfer
            + 0.08 * swing_quality
            + 0.07 * _match(descent, 0.21)
            + 0.07 * (run | grounded).float()
            + (0.06 / dt) * strike * upright * bearing
        )

        # The first grasp task acquires contact. Every later level must lift,
        # clear the support and maintain a quiet grip until the episode ends.
        pinch = s["pinch"].bool()
        reach = _match(s["reach"], 0.17) + _match(s["reach"], 0.055)
        supported = grounded & posture & (displacement < 0.28)
        clear = s.get("object_clearance", s["lift"]) > 0.015
        lifted = (s["lift"] >= lift) & clear
        held = (
            supported
            & pinch
            & ((d == 0) | lifted)
            & (s["object_speed"] < 0.28)
            & (s["reach"] < 0.095)
            & grasp
        )
        h["grip_streak"] = (h["grip_streak"] + dt) * held
        h["peak_lift"] = torch.maximum(h["peak_lift"], s["lift"])
        lift_progress = (s["lift"] / lift.clamp_min(0.06)).clamp(0.0, 1.0) * pinch
        grasp_rate = (
            0.24 * standing_rate
            + 0.13 * reach
            + 0.19 * pinch.float()
            + 0.14 * lift_progress
            + 0.17 * held.float()
        )

        self.age += 1
        finished = self.age >= self.horizon
        elapsed = self.age * dt
        air_fraction = h["air_ticks"] / self.age
        enough_slip_control = (
            h["slip_sum"] / h["loaded_ticks"].clamp_min(1.0) < 0.31 + 0.19 * run.float()
        )
        stance_ok = (h["stable"] / self.age >= 0.50 + 0.28 * d) & (h["steady_end"] >= 0.15) & steady
        crouch_ok = h["rise_streak"] >= 0.20 + 0.15 * d
        pace = fwd / elapsed
        # Dead reckoning is measured in the original frame, never the moving pelvis frame.
        gait_ok = (
            (pace >= speed * (0.46 + 0.22 * d))
            & (pace <= speed * 1.55)
            & (side.abs() < 0.36 + 0.06 * fwd)
            & (s["yaw"].abs() < 0.60)
            & posture
            & (h["single_ticks"] / self.age > 0.12)
            & enough_slip_control
            & (h["error_sum"] / self.age > 0.24 + 0.15 * d)
            & (h["steps"] >= (2.0 + 4.0 * d).round())
        )
        walk_ok = gait_ok & (air_fraction < 0.06) & (h["flights"] <= 1)
        run_ok = (
            gait_ok
            & (air_fraction > 0.015)
            & (air_fraction < 0.55)
            & (h["flights"] >= (1.0 + 3.0 * d).round())
        )
        grasp_ok = (h["grip_streak"] >= hold) & supported
        ok = (
            (stand & stance_ok)
            | (crouch & crouch_ok)
            | (walk & walk_ok)
            | (run & run_ok)
            | (grasp & grasp_ok)
        )
        rates = torch.where(
            stand,
            standing_rate,
            torch.where(crouch, crouch_rate, torch.where(grasp, grasp_rate, gait_rate)),
        )
        failed = failed | ~torch.isfinite(rates)
        h["ever_failed"] = torch.maximum(h["ever_failed"], failed.float())
        success = finished & ok & (h["ever_failed"] == 0)
        rate = torch.where(failed, 0.0, 0.1 + 0.9 * rates)
        return rate, failed, finished, success

    def metrics(self):
        """Per-lane aggregates, to be read before terminal lanes are reset."""
        h = self._history
        n = self.age.float().clamp_min(1.0)
        return {
            "progress": h["advance"],
            "steps": h["steps"],
            "flights": h["flights"],
            "pelvis_drop": h["max_drop"],
            "crouch_hold_s": h["best_low"],
            "stood_back_up_s": h["rise_streak"],
            "grip_hold_s": h["grip_streak"],
            "mean_slip": h["slip_sum"] / h["loaded_ticks"].clamp_min(1.0),
            "mean_speed": h["advance"] / (n * self.dt),
            "peak_lift": h["peak_lift"],
            "good_stance": h["stable"] / n,
            "flight_fraction": h["air_ticks"] / n,
            "tracking": h["error_sum"] / n,
        }
