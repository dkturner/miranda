"""Persistent PPO members and infrequent, single-offspring population selection."""
from copy import deepcopy

import torch

COHORT_SIZE = 4
SELECTION_INTERVAL = 40


def member(model_id, policy, generation, parent=None):
    return dict(id=model_id, parent=parent, born=generation, updates=0, best_generation=generation,
                policy=deepcopy(policy.state_dict()), best=deepcopy(policy.actor.state_dict()), optimizer=None)


def rank(result):
    return result["seconds"], result["score"]


def champion_fields(members, results, incumbent):
    # Keep the incumbent on an exact tie.
    winner = max(range(len(members)), key=lambda i: (*rank(results[i]), members[i]["id"] == incumbent))
    elite, result = members[winner], results[winner]
    return dict(champion_id=elite["id"], best_generation=elite["best_generation"],
                best=elite["best"], champion_eval=result, seconds=result["seconds"], score=result["score"])


def next_member(state):
    count = len(state["members"])
    for offset in range(count):
        index = (state["cursor"] + offset) % count
        if state["members"][index]["id"] != state["protected_id"]:
            return index
    raise ValueError("Cohort has no trainable members")


def evolve(state, policy, generator):
    """Replace at most one mature member after a full selection interval."""
    if state["pool_updates"] % SELECTION_INTERVAL:
        return
    members, results = state["members"], state["evaluations"]
    parent = next(m for m in members if m["id"] == state["champion_id"])
    eligible = [i for i, m in enumerate(members)
                if m["id"] not in (parent["id"], state["protected_id"])
                and state["generation"] - m["born"] >= SELECTION_INTERVAL]
    if not eligible:
        return
    loser = min(eligible, key=lambda i: rank(results[i]))
    best, worst = state["champion_eval"], results[loser]
    if (best["seconds"] - worst["seconds"] < .05 and
            best["score"] - worst["score"] < .01 * best["duration_seconds"]):
        return
    policy.load_state_dict(parent["policy"])
    policy.actor.load_state_dict(parent["best"])
    with torch.no_grad():
        for parameter in policy.actor.parameters():
            noise = torch.randn(parameter.shape, device=parameter.device, generator=generator)
            parameter.add_(noise, alpha=.015)
    members[loser] = member(state["next_id"], policy, state["generation"], parent["id"])
    state["next_id"] += 1
    results[loser] = None  # Assess the new actor before the next comparison.
