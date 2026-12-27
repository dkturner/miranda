"""The preview can read a live or older journal while the trainer appends rows."""
import tempfile
import unittest
from pathlib import Path

from miranda_motor.dashboard import LossHistory


class WalkingServiceTests(unittest.TestCase):
    def test_default_dashboard_always_follows_shared_checkpoint(self):
        from types import SimpleNamespace
        from unittest.mock import Mock, patch
        from miranda_motor import dashboard
        from miranda_motor.course import NAMES
        with (tempfile.TemporaryDirectory() as directory,
              patch("miranda_motor.dashboard.find_trainer") as find,
              patch("miranda_motor.preview.preview") as preview):
            run = Path(directory)
            args = SimpleNamespace(run=run, asset="mesh", skill=None, level=None, seed=10, backend="auto")
            for task, skill, file in (("walk", None, "latest.pt"), ("train", None, "latest.pt"),
                                      (None, None, "latest.pt")):
                process = Mock()
                process.cmdline.return_value = ["python", "-m", "training", task, "--run", directory]
                find.return_value = process if task is not None else None
                dashboard.watch(args)
                self.assertEqual(preview.call_args.args[0], run / file)
                self.assertEqual(preview.call_args.args[2], NAMES.index(skill) if skill else None)
                self.assertEqual(preview.call_args.kwargs["watch_run"], run)

    def test_shared_controls_leave_active_walking_trainer_alone(self):
        from unittest.mock import Mock, patch
        from miranda_motor.dashboard import TrainingService
        with tempfile.TemporaryDirectory() as directory:
            panel = TrainingService(Path(directory))
            proc = Mock()
            proc.cmdline.return_value = ["python", "-m", "training", "walk"]
            with patch("miranda_motor.dashboard.find_trainer", return_value=proc), \
                 patch("miranda_motor.dashboard.start_worker") as start:
                panel.start()
                panel.stop()
                self.assertEqual(panel.status, "Walking trainer is using this run")
                start.assert_not_called()
                proc.terminate.assert_not_called()

    def test_specialist_preview_resumes_walking_command(self):
        from unittest.mock import patch
        from miranda_motor.dashboard import TrainingService, start_worker
        with tempfile.TemporaryDirectory() as directory, patch("miranda_motor.dashboard.subprocess.Popen") as popen:
            run = Path(directory)
            (run / "latest.pt").touch()
            panel = TrainingService(run, walking=True)
            panel._read_course()
            start_worker(run, panel.mode, "cuda")
            argv = popen.call_args.args[0]
            self.assertEqual(argv[1:], ["-m", "training", "walk", "--run", str(run), "--backend", "cuda"])


class HistoryTests(unittest.TestCase):
    def test_partial_records_and_transition_to_ppo_loss(self):
        with tempfile.TemporaryDirectory() as directory:
            history = LossHistory(Path(directory))
            history.poll()
            self.assertEqual(history.bindings("Model 0")["history"], [])
            history.path.write_bytes(b'{"update":7,"value_mse":0.25}\n{"update":8,"loss":')
            history.poll()
            self.assertIn("Critic loss", history.bindings("")["metric"])
            with history.path.open("ab") as stream:
                stream.write(b'-0.012,"value_mse":0.1}\n')
            history.poll()
            history.poll()
            self.assertEqual(list(history.points), [dict(step=8, value=-0.012)])
            self.assertIn("PPO loss", history.bindings("")["metric"])

    def test_replaced_journal_restarts_chart(self):
        with tempfile.TemporaryDirectory() as directory:
            history = LossHistory(Path(directory))
            history.path.write_text('{"update":10,"loss":0.25}\n')
            history.poll()
            replacement = history.path.with_suffix(".new")
            replacement.write_text('{"update":1,"loss":-0.125}\n')
            replacement.replace(history.path)
            history.poll()
            self.assertEqual(list(history.points), [dict(step=1, value=-0.125)])


class ServiceTests(unittest.TestCase):
    def test_attached_stop_is_scoped_to_worker_and_run(self):
        import psutil
        from unittest.mock import patch
        from miranda_motor.dashboard import TrainingService, trainer_session

        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            other = run / "other"
            other.mkdir()
            with trainer_session(run) as stop, trainer_session(other) as other_stop:
                proc = psutil.Process()
                with patch.object(proc, "terminate", side_effect=AssertionError("expected cooperative stop")), \
                     patch("miranda_motor.dashboard.find_trainer", return_value=proc), \
                     patch("miranda_motor.dashboard.start_worker") as spawn:
                    panel = TrainingService(run)
                    panel.start()
                    spawn.assert_not_called()
                    panel.stop()
                    self.assertTrue(stop.exists())
                    self.assertFalse(other_stop.exists())
                    self.assertEqual(panel.status, "Stopping…")
                    panel.start()
                    spawn.assert_not_called()
            self.assertFalse(stop.exists())
            with patch("miranda_motor.dashboard.find_trainer", return_value=None), \
                 patch("miranda_motor.dashboard.start_worker") as spawn:
                spawn.return_value.poll.return_value = None
                panel = TrainingService(run)
                panel.start()
                panel.start()
                # The child is starting and doesn't yet hold the writer lock.
                spawn.assert_called_once_with(run.resolve(), "base", "auto")
