"""Energy weight shared by the walking trainer and its preview, in points per kJ."""
import json
import math
import os
from pathlib import Path

from filelock import FileLock

DEFAULT_WALK_ENERGY = .20


def _weight(value):
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value) or value < 0:
        raise ValueError("Walking energy weight must be finite and nonnegative")
    return float(value)


def read_energy(run, fallback=DEFAULT_WALK_ENERGY):
    path = Path(run) / "walking-settings.json"
    try:
        return _weight(json.loads(path.read_text(encoding="utf-8"))["energy_points_per_kj"])
    except FileNotFoundError:
        return _weight(fallback)


def _save(run, value):
    value = _weight(value)
    path = Path(run) / "walking-settings.json"
    tmp = path.with_suffix(".writing")
    tmp.write_text(json.dumps({"energy_points_per_kj": value}) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return value


def set_energy(run, value):
    with FileLock(Path(run) / ".walking-settings.lock"):
        return _save(run, value)


def adjust_energy(run, delta, fallback=DEFAULT_WALK_ENERGY):
    with FileLock(Path(run) / ".walking-settings.lock"):
        return _save(run, max(0., round(read_energy(run, fallback) + delta, 8)))
