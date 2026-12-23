"""Student-only weights and resumable PPO checkpoints."""

import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch

from .full_policy import FullPolicy


def new_student(model, layout, imitation):
    return {
        "format": "miranda-full-v1",
        "phase": "imitation",
        "layout": layout,
        "model": model.state_dict(),
        "imitation": imitation,
        "update": 0,
    }


def read_student(path):
    obj = torch.load(path, map_location="cpu", weights_only=True)
    if obj.get("format") != "miranda-full-v1" or obj["layout"]["dynamics"] != "miranda-full-v1":
        raise ValueError("Expected a student checkpoint. Run the clone command first.")
    if len(obj["layout"]["actions"]) != 67 or len(obj["layout"]["observations"]) != 269:
        raise ValueError("Incompatible student schema")
    return obj


def load_policy(obj, place="cpu"):
    model = FullPolicy()
    model.load_state_dict(obj["model"], strict=True)
    return model.to(place).eval()


def save(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix="." + path.name, delete=False) as f:
        tmp = Path(f.name)
    try:
        torch.save(obj, tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
