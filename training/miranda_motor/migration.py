"""Expand the original 29-joint checkpoint into the articulated head and neck rig."""

import torch

from .policy import SCHEMA


def upgrade_v1(data, agent):
    # The new hinges follow the original body hinges and precede the six hand
    # hinges. The three action blocks each use this same joint order.
    joints = torch.cat((torch.arange(23), torch.arange(25, 31)))
    actions = torch.cat([block * 31 + joints for block in range(3)])
    # In Simulator.observe(), angles, rates and references are joint-major
    # blocks, each pair of activations is adjacent, and last uses action order.
    obs = torch.cat((
        torch.arange(33),
        *(33 + block * 31 + joints for block in range(3)),
        33 + 3 * 31 + (2 * joints[:, None] + torch.arange(2)).flatten(),
        33 + 5 * 31 + actions,
        torch.arange(33 + 8 * 31, 330),
    ))
    columns = {
        "actor.feedback.0.weight": obs[:-8],
        "actor.adapter.0.weight": torch.cat((torch.arange(192), 192 + obs)),
        "critic.0.weight": obs,
    }
    rows = {
        "actor.logstd", "actor.adapt_std", "actor.feedback.4.weight", "actor.feedback.4.bias",
        "actor.drive.weight", "actor.quick.weight", "actor.adapter.4.weight", "actor.adapter.4.bias",
    }
    params = dict(agent.named_parameters())

    def expand(name, value, moment=False):
        shape = params[name].shape
        if name in columns:
            axis, indices = 1, columns[name]
        elif name in rows:
            axis, indices = 0, actions
        else:
            if value.shape != shape:
                raise ValueError(f"Unexpected version 1 shape for {name}: {tuple(value.shape)}")
            return value
        result = value.new_zeros(shape)
        if not moment and name in {"actor.logstd", "actor.adapt_std"}:
            result.copy_(value.new_tensor([0.024, 0.045, 0.065]).log().repeat_interleave(31))
        return result.index_copy_(axis, indices, value)

    for group in ("actor", "critic"):
        if group in data:
            for key, value in data[group].items():
                data[group][key] = expand(f"{group}.{key}", value)

    if "optimizer" in data:
        opt = data["optimizer"]
        actor_names = list(dict(agent.actor.named_parameters()))
        if data["course"]["mode"] == "adapter":
            actor_names = [n for n in actor_names if n == "adapt_std" or n.startswith("adapter.")]
        groups = (("actor", actor_names), ("critic", list(dict(agent.critic.named_parameters()))))
        for group, (prefix, names) in zip(opt["param_groups"], groups, strict=True):
            for param_id, name in zip(group["params"], names, strict=True):
                state = opt["state"].get(param_id, {})
                for key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                    if key in state:
                        state[key] = expand(f"{prefix}.{name}", state[key], moment=True)
    data["schema"] = SCHEMA


def upgrade_marker_inputs(data, agent):
    """Append marker feedback channels with zero initial influence and fresh moments."""
    from .marker_policy import SCHEMA as marker_schema, LEGACY_MARKER_WIDTHS

    old_width = LEGACY_MARKER_WIDTHS[data["schema"]]

    def extend(value, target):
        if value.shape != (target.shape[0], old_width):
            raise ValueError(f"Expected {old_width} marker input columns, got shape {tuple(value.shape)}")
        result = value.new_zeros(target.shape)
        result[:, :value.shape[1]] = value
        return result

    for group_name, name in (("actor", "feedback.0.weight"), ("critic", "0.weight")):
        if group_name in data:
            layer = getattr(agent, group_name).get_parameter(name)
            data[group_name][name] = extend(data[group_name][name], layer)

    ppo_groups = [(agent.actor, "feedback.0.weight"), (agent.critic, "0.weight")]
    for key in ("optimizer", "ppo_critic_optimizer"):
        optimizer = data.get(key)
        if optimizer is None:
            continue
        supervised = key == "optimizer" and data.get("phase") == "marker_pretrain"
        groups = [(agent.actor.feedback, "0.weight")] if supervised else ppo_groups
        for group, (module, input_name) in zip(optimizer["param_groups"], groups, strict=True):
            for param_id, (name, param) in zip(group["params"], module.named_parameters(), strict=True):
                if name == input_name:
                    moments = optimizer["state"].get(param_id, {})
                    for key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                        if key in moments:
                            moments[key] = extend(moments[key], param)
    data["schema"] = marker_schema
    data["upgraded_marker_inputs"] = True
