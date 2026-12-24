import io
import json
import tempfile
import unittest
from contextlib import ExitStack, redirect_stderr
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from miranda_motor import walk_training
from miranda_motor.__main__ import main


class ReplayTests(unittest.TestCase):
    def test_replay_excludes_both_search_parameters(self):
        with patch("miranda_motor.walk_training.train_walk") as train:
            main(["walk", "--replay-demo", "saved.json"])
            self.assertEqual(train.call_args.args[0].replay_demo, "saved.json")
            for option in (["--demo-plan", "plan.json"], ["--demo-generations", "0"]):
                with self.subTest(option=option), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    main(["walk", "--replay-demo", "saved.json", *option])
            self.assertEqual(train.call_count, 1)

    def test_replay_uses_recorded_conditions_and_champion(self):
        class TinyAgent(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.actor = torch.nn.Linear(1, 1)
                self.critic = torch.nn.Linear(1, 1)

        with tempfile.TemporaryDirectory() as tmp, ExitStack() as mocks:
            run = Path(tmp)
            plan = [[.25]]
            saved = dict(teacher_plan=plan, validation_seed=907, validation_lanes=32, actuation_noise=.014)
            source = run / "source.json"
            source.write_text(json.dumps(saved))
            stop = run / "stop"
            (run / "walking-launch.pt").touch()
            (run / "walking.pt").touch()
            launch, champion = TinyAgent(), TinyAgent()
            old_result = dict(walk=dict(lanes=8), score=1.)
            def load(path):
                if path.name == "walking-launch.pt":
                    return launch, {}
                return champion, dict(update=11, walk_energy=walk_training.DEFAULT_WALK_ENERGY, validation_version=walk_training.VALIDATION_VERSION, validation_seed=70874,
                                      validation=old_result)
            def replay(actor, env, trajectory, seed, **kwargs):
                self.assertIs(actor, champion.actor)
                self.assertEqual((env.n, env.noise, trajectory, seed), (32, .014, plan, 907))
                stop.touch()
                return None, dict(saved, successes=0)
            mocks.enter_context(patch.object(walk_training, "MarkerAgent", TinyAgent))
            mocks.enter_context(patch.object(walk_training, "checkpoint_agent", side_effect=load))
            mocks.enter_context(patch.object(walk_training, "MarkerSimulator", side_effect=lambda d,n,b,s,noise:
                                            SimpleNamespace(n=n, noise=noise, shared=False, place="cpu", inputs=402)))
            mocks.enter_context(patch.object(walk_training, "WalkPractice"))
            mocks.enter_context(patch("miranda_motor.walk_transfer.replay_walk_demonstration", side_effect=replay))
            search = mocks.enter_context(patch("miranda_motor.walk_transfer.distill_walk_transfer"))
            args = SimpleNamespace(run=tmp, replay_demo=source, demo_plan=None, demo_generations=None,
                                   updates=1, backend="cpu", eval_lanes=8, lanes=16, seed=3)
            walk_training._train(args, run, stop, None)
            search.assert_not_called()
            result = json.loads((run / "walking-teacher.json").read_text())
            self.assertEqual((result["source_update"], result["replayed_from"]), (11, str(source)))
            checkpoint = torch.load(run / "walking-practice.pt", weights_only=True)
            self.assertEqual(checkpoint["demonstrations"], result)

    def test_missing_or_invalid_physical_settings_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.json"
            good = dict(teacher_plan=[[.1]], validation_seed=99, validation_lanes=8, actuation_noise=0.)
            for field, invalid in (("validation_seed", -1), ("validation_lanes", False),
                                   ("actuation_noise", float("nan")), ("teacher_plan", None)):
                with self.subTest(field=field):
                    path.write_text(json.dumps({**good, field: invalid}))
                    with self.assertRaisesRegex(ValueError, field):
                        walk_training.load_demo_report(path)
                    path.write_text(json.dumps({k: v for k, v in good.items() if k != field}))
                    with self.assertRaisesRegex(ValueError, field):
                        walk_training.load_demo_report(path)
