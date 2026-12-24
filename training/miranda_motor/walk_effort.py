"""Upper-body marker speeds above the envelope requested by a gait clip."""
import torch
from torch.nn import functional as F

from .world import rotate


class UpperBodyMotion:
    """Measure unscripted arm and torso speed without charging pelvis translation.

    Displacements are world-oriented so rapid turning, torso rocking and arm
    swinging remain visible. Each marker is relative to its proximal anchor.
    A small allowance above the clip leaves room for balance corrections.
    """
    markers = ("hand.L", "hand.R", "elbow.L", "elbow.R", "shoulder.L", "shoulder.R", "nose", "pelvis")
    anchors = (4, 5, 4, 5, 7, 7, 7)
    # Extra marker speed in m/s. More freedom at the hands than the nearer elbows.
    allowance = (.35, .35, .25, .25, .18, .18, .18)

    def __init__(self, env):
        self.dt = env.dt
        self.site = env.site_ids.new_tensor([env.sites.names.index(name) for name in self.markers])
        self.parent = self.site.new_tensor(self.anchors)
        self.body = env.site_ids[self.site]
        self.local = env.offsets[self.site]
        reference = self.relative(env.clips.index_select(2, self.site))
        speeds = torch.zeros_like(reference[..., 0])
        speeds[:, 1:] = reference.diff(dim=1).norm(dim=-1) / self.dt
        # A mildly early/late arm swing can still fit the requested pace.
        radius = round(.10 / self.dt)
        envelope = F.max_pool1d(speeds.transpose(1, 2), 2 * radius + 1, stride=1, padding=radius)
        self.limit = (envelope.transpose(1, 2) + speeds.new_tensor(self.allowance)).contiguous()

    def relative(self, sites):
        return sites[..., :-1, :] - sites.index_select(-2, self.parent)

    def measure(self, before, actual, clip_ids, ticks):
        """Per-lane RMS excess speed (m/s) of the elapsed physical interval.

        ``before`` is the full link pose tensor at the start of this step,
        including its reset pose on a new lane. ``actual`` is the existing
        post-step landmark measurement; ``ticks`` identifies its target frame.
        """
        previous = before.index_select(1, self.body)
        point = previous[..., :3] + rotate(previous[..., 3:], self.local.expand_as(previous[..., :3]))
        travel = actual.index_select(1, self.site) - point
        speed = self.relative(travel).norm(dim=-1) / self.dt
        excess = torch.relu(speed - self.limit[clip_ids, ticks])
        return excess.square().mean(1).sqrt()
