"""Serializable settings shared by the trainer, viewer and replay."""
from dataclasses import dataclass


@dataclass(frozen=True)
class PPOSettings:
    members: int = 4
    architecture: str = "small"
    decision_hz: int = 15
    block_steps: int = 64
    minibatch: int = 1024
    episode_decisions: int | None = None

    stance: bool = False

    def __post_init__(self):
        if self.stance and (self.members != 1 or self.decision_hz != 15):
            raise ValueError("Impedance standing uses one learner at 15 Hz")
        if self.members not in (1, 4) or self.decision_hz not in (15, 30):
            raise ValueError("Use 1 or 4 members and a decision rate of 15 or 30 Hz")
        if self.episode_decisions is not None and self.episode_decisions < 1:
            raise ValueError("The artificial training horizon must be positive")
        if self.architecture not in ("small", "wide") or min(self.block_steps, self.minibatch) < 1:
            raise ValueError("Invalid PPO architecture, block size or minibatch")

    @property
    def interval(self):
        return 60 // self.decision_hz
