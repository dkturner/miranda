"""The preview can read a live or older journal while the trainer appends rows."""
import tempfile
import unittest
from pathlib import Path

from miranda_motor.dashboard import LossHistory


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
