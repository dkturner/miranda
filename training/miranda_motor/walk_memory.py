"""Recall a physical demonstration by current proprioception and requested motion."""
import torch
from torch import nn


class WalkMemory(nn.Module):
    fields = ("states", "commands", "valid", "center", "scale")
    radius = 5
    neighbors = 5

    def __init__(self, states, commands, valid, center, scale):
        super().__init__()
        for name, value in zip(self.fields, (states, commands, valid, center, scale), strict=True):
            self.register_buffer(name, value.detach())
        self.register_buffer("squared_norms", states.square().sum(-1), persistent=False)

    @staticmethod
    def sensors(obs):
        # Root motion, hinges and rates, filtered muscle references and activations,
        # followed by the feet/knees and shoulder/pelvis/nose marker errors.
        return torch.cat((obs[..., :164], obs[..., 322:334], obs[..., 346:358]), -1)

    @classmethod
    @torch.no_grad()
    def fit(cls, obs, commands, ticks):
        if not len(obs) or len(obs) != len(commands) or len(obs) != len(ticks):
            raise ValueError("Expected aligned walking states, muscle commands and marker frames")
        sensory = cls.sensors(obs)
        center = sensory.mean(0)
        # Balance the seven sensor groups independently of their channel count.
        weight = torch.cat([sensory.new_full((n,), (w/n)**.5) for n,w in
                            ((9,1.), (31,.6), (31,.5), (31,.4), (62,1.2), (12,.8), (12,.7))])
        scale = weight / sensory.std(0, unbiased=False).clamp_min(.06)
        features = (sensory-center)*scale
        order = ticks.argsort(stable=True)
        t = ticks[order].long()
        counts = t.bincount()
        column = torch.arange(len(t), device=t.device) - (counts.cumsum(0)-counts)[t]
        shape = (len(counts), int(counts.max()))
        states = features.new_zeros((*shape, features.shape[1]))
        values = commands.new_zeros((*shape, commands.shape[1]))
        valid = torch.zeros(shape, device=t.device, dtype=torch.bool)
        states[t,column], values[t,column], valid[t,column] = features[order], commands[order], True
        return cls(states, values, valid, center, scale)

    def forward(self, obs, frame, fallback):
        query = (self.sensors(obs)-self.center)*self.scale
        offsets = torch.arange(-self.radius, self.radius+1, device=obs.device)
        ticks = (frame[:,None]+offsets).clamp(0, len(self.states)-1)
        squared = query.square().sum(-1, keepdim=True)
        distances = []
        # One bank at a time bounds temporary memory for full PPO minibatches.
        for t in ticks.unbind(1):
            dot = torch.bmm(self.states[t], query.unsqueeze(-1)).squeeze(-1)
            d = (self.squared_norms[t] + squared - 2*dot).clamp_min(0.)
            d = d + .004*(t-frame).square()[:,None]
            distances.append(d.masked_fill(~self.valid[t], torch.inf))
        distance = torch.cat(distances, 1)
        near, rows = distance.topk(min(self.neighbors, distance.shape[1]), largest=False)
        width = self.states.shape[1]
        t = ticks.gather(1, rows//width)
        weights = torch.softmax(-near/.35, 1).nan_to_num()
        command = (self.commands[t, rows % width] * weights[:,:,None]).sum(1)
        use = (frame < len(self.states)+self.radius) & torch.isfinite(near[:,0])
        return torch.where(use[:,None], command, fallback)
