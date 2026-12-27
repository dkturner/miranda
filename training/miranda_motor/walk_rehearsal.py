"""Rehearse physically verified gait corrections during the PPO actor update."""
import torch

from .walk_launch import _action_error


def leg_joints(rig):
    return [i for i, (name, *_) in enumerate(rig.joints)
            if name.startswith(("upperleg", "lowerleg", "hip_", "ankle_", "foot", "toe"))]


class GaitReplay:
    capacity = 4096

    def __init__(self, env, saved=None):
        self.device = env.place
        leg = leg_joints(env.rig)
        self.channels = torch.tensor([head * env.j + i for head in range(3) for i in leg],
                                     dtype=torch.long, device=env.place)
        self.examples = None if saved is None else tuple(t.to(self.device) for t in saved)

    def __len__(self):
        return 0 if self.examples is None else len(self.examples[0])

    def clear(self):
        self.examples = None

    def add(self, examples, seed):
        # Give fresh examples room even after a long run. Keep the buffer and
        # sampling indices on the learner's device until checkpoint serialization.
        x, target = (t.detach().to(self.device) for t in examples)
        if not len(x) or len(x) != len(target):
            raise ValueError("Expected paired gait observations and actions")
        fresh = (x, target.index_select(1, self.channels))
        gen = torch.Generator(device=self.device).manual_seed(seed)

        def sample(pair, limit):
            if len(pair[0]) <= limit:
                return pair
            ids = torch.randperm(len(pair[0]), device=self.device, generator=gen)[:limit]
            return tuple(t.index_select(0, ids) for t in pair)

        keep = min(len(self), self.capacity // 2)
        fresh = sample(fresh, self.capacity - keep)
        if keep:
            old = sample(self.examples, keep)
            self.examples = tuple(torch.cat((a, b)) for a, b in zip(old, fresh, strict=True))
        else:
            self.examples = fresh

    def loss(self, actor):
        x, y = self.examples
        ids = torch.randint(len(x), (min(96, len(x)),), device=self.device)
        prediction = actor(x[ids]).index_select(1, self.channels)
        return .5 * _action_error(prediction, y[ids])
