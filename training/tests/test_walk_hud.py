from pathlib import Path
import unittest

from hotfish import canvas
from miranda_motor import preview


class WalkingHUDTests(unittest.TestCase):
    def test_only_walking_preview_shows_weight_and_gait_metrics(self):
        data = {"validation": {"walk": {"power_proxy": 1340., "upper_body_excess_m_s": .87}}}
        general = preview.walking_hud(data, None, True)
        self.assertFalse(general["walkControls"])
        self.assertEqual(general["panelHeight"], 260)
        self.assertFalse(general["showExcess"])
        walking = preview.walking_hud(data, .20, True)
        self.assertTrue(walking["walkControls"])
        self.assertIn("0.20 pts/kJ", walking["energyText"])
        self.assertIn("1.34 kW", walking["powerText"])
        self.assertIn("0.87 m/s", walking["excessText"])
        self.assertGreater(walking["controlsY"], walking["excessY"] + 184)

    def test_old_actor_needs_no_validation_and_zero_weight_disables_decrease(self):
        settings = preview.walking_hud({}, 0., True)
        self.assertTrue(settings["lessEnergyDisabled"])
        self.assertFalse(settings["showPower"])
        self.assertFalse(settings["showExcess"])
        path = Path(preview.__file__).with_name("loss.xml")
        self.assertIsNotNone(canvas.Canvas.load(path))
