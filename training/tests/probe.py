"""One short physical episode per base skill. This is a diagnostic, not a training gate."""

import argparse
import json

import numpy as np
import torch
from hotfish import direct

from miranda_motor.runner import Agent, load
from miranda_motor.tasks import SKILLS
from miranda_motor.world import Simulator


@torch.no_grad()
def probe(checkpoint, backend, seed):
    device = direct.Device()
    try:
        env = Simulator(device, 5, backend, seed)
        agent = Agent()
        data = load(checkpoint, agent)
        actor = agent.actor.to(env.place).eval()
        env.seed(seed)
        env.reset(range(5), range(5), [0.0] * 5)
        active = torch.ones(5, device=env.place, dtype=torch.bool)
        metrics = {}
        for tick in range(1, int(env.task.horizon.max()) + 1):
            raw = actor(env.observe())
            _, fail, end, ok = env.step(raw)
            ended = active & (fail | end)
            ids = np.flatnonzero(ended.cpu().numpy())
            if not len(ids):
                continue
            for i in ids:
                info = env.task.metrics()
                metrics[SKILLS[i]] = dict(
                    success=bool(ok[i]),
                    failed=bool(fail[i]),
                    seconds=tick * env.dt,
                    invalid=bool(env.bad[i]),
                    **{k: float(v[i]) for k, v in info.items()},
                )
            active &= ~ended
            if not active.any():
                break
            env.reset(ids, [0] * len(ids), [0.0] * len(ids))
        if len(metrics) != 5:
            raise RuntimeError("Missing trial")
        print(
            json.dumps(
                dict(
                    seed=seed,
                    backend=str(env.place),
                    actor=data["kind"],
                    level=0.0,
                    results=metrics,
                ),
                indent=2,
                allow_nan=False,
            )
        )
    finally:
        device.wait_idle()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", nargs="?", default="initial.pt")
    p.add_argument("--backend", default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--seed", type=int, default=713)
    args = p.parse_args()
    probe(args.checkpoint, args.backend, args.seed)
