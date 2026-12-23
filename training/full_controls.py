"""Live settings shared by the full PPO worker and its training window."""
from pathlib import Path

from .learn import actuation_noise, energy_weight, run_duration


def live_settings(directory, defaults):
    path = Path(directory) / "latest.pt"
    ticks = defaults["eval_ticks"]
    if path.with_name("duration-seconds.json").exists():
        ticks = 60 * run_duration(path, 10)
    return dict(energy=energy_weight(path, defaults["energy"]) if path.with_name("energy-weight.json").exists() else defaults["energy"],
                noise=actuation_noise(path, defaults["noise"]) if path.with_name("actuation-noise.json").exists() else defaults["noise"], eval_ticks=ticks)
