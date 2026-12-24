"""Live settings shared by the full PPO worker and its training window."""
import json
from pathlib import Path

from .learn import actuation_noise, energy_weight, run_duration


FULL_ACTIONS = ("standing", "walking")


def full_actions(actions):
    if not actions or any(a not in FULL_ACTIONS for a in actions):
        raise ValueError("Select standing, walking, or both")
    return [a for a in FULL_ACTIONS if a in actions]


def live_settings(directory, defaults):
    path = Path(directory) / "latest.pt"
    ticks = defaults["eval_ticks"]
    if path.with_name("duration-seconds.json").exists():
        ticks = 60 * run_duration(path, 10)
    try:
        actions = json.loads(path.with_name("full-actions.json").read_text())
    except FileNotFoundError:
        actions = defaults.get("actions", ["standing"])
    return dict(actions=full_actions(actions), energy=energy_weight(path, defaults["energy"]) if path.with_name("energy-weight.json").exists() else defaults["energy"],
                noise=actuation_noise(path, defaults["noise"]) if path.with_name("actuation-noise.json").exists() else defaults["noise"], eval_ticks=ticks)
