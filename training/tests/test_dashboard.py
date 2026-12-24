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
