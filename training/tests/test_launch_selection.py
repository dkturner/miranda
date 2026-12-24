import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from miranda_motor import runner


class LaunchSelection(unittest.TestCase):
    def test_launch_is_separately_previewable_but_must_win_general_selection(self):
        cases = [
            # Walking and standing two-step fractions, mixed score, save, adopt.
            (1., 0., .2, True, False),
            (1., 0., .8, True, True),
            (1., 1., .8, False, False),
            (.25, 0., .8, False, False),
        ]
        for walk, stand, score, written, adopted in cases:
            with self.subTest(walk=walk, stand=stand, score=score), tempfile.TemporaryDirectory() as tmp:
                args = SimpleNamespace(seed=713, backend="cpu", noise=.005, energy=.04)
                agent = SimpleNamespace(actor=nn.Linear(1, 1))
                candidate = nn.Linear(1, 1)
                with torch.no_grad():
                    candidate.bias.fill_(2.)
                before = agent.actor.bias.detach().clone()
                with (patch.object(runner, "MarkerSimulator"),
                      patch("miranda_motor.physical_validation.PhysicalValidation") as screen,
                      patch("miranda_motor.walk_launch.distill_launch", return_value=candidate),
                      patch.object(runner, "evaluate", side_effect=[{"two_touchdowns": walk},
                                                                    {"two_touchdowns": stand}]),
                      patch.object(runner, "write_progress")):
                    screen.return_value.evaluate.side_effect = [{"candidates": [{"score": s}]}
                                                                 for s in (.5, score)]
                    selected = runner.try_walk_launch(agent, None, args, Path(tmp), Path(tmp)/"stop", 35)
                self.assertEqual(selected, adopted)
                self.assertEqual((Path(tmp)/"walking-launch.pt").exists(), written)
                torch.testing.assert_close(agent.actor.bias, candidate.bias if adopted else before)
