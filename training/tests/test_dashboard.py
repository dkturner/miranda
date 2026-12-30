"""The preview can read a live or older journal while the trainer appends rows."""
import tempfile
import unittest
from pathlib import Path

from miranda_motor.dashboard import LossHistory


class TrackingCameraTests(unittest.TestCase):
    def test_subject_motion_preserves_the_orbited_view(self):
        from unittest.mock import Mock, patch
        import numpy as np
        from miranda_motor.preview import TrackingCamera

        graph = Mock()
        # A rotated view with a user pan and zoom, in Hotfish column order.
        local = np.array([[0., 1., 0., 0.], [-1., 0., 0., 0.], [0., 0., 1., 0.],
                          [.25, -.5, -3., 1.]])
        graph.view.return_value = local.tolist()
        camera = TrackingCamera(graph)
        with patch("miranda_motor.preview.pyscene.OrbitControl") as control:
            for focus in (np.zeros(3), np.array([2., -3., 1.]), np.zeros(3)):
                camera.update(focus, (0., -4., 0.))
                world_view = graph.camera.call_args.args[0]
                np.testing.assert_allclose(np.r_[focus, 1.] @ world_view, local[3])
            control.assert_called_once_with(graph, 4.)
            control.return_value.frame.assert_not_called()
            camera.update(focus, (2., 0., 0.), allow_input=False)
            control.return_value.frame.assert_called_once_with((0., 0., 0.), 2.)
            control.return_value.update.assert_called_with(allow_input=False)


class TargetOverlayTests(unittest.TestCase):
    def test_overlay_projects_all_markers_and_only_marks_real_sites(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        import numpy as np
        from miranda_motor.marker_clips import Landmarks
        from miranda_motor.rig import Rig
        from miranda_motor.target_overlay import TargetOverlay

        sites = Landmarks(Rig())
        overlay = TargetOverlay(Mock(), Mock(), sites.names)
        self.assertEqual(set(overlay.edges.flatten()), set(range(len(sites.names) + 1)))
        frame, graph = Mock(), Mock()
        frame.render_target_size.return_value = SimpleNamespace(width=800, height=600)
        graph.view.return_value = np.eye(4)
        graph.view.return_value[3, 2] = 1.  # Put the soles in front of the near plane.
        graph.projection.return_value = np.diag([1., -1., .25, 1.])
        overlay.draw(frame, graph, sites.bind)
        packed = frame.set_per_frame_data.call_args.args[-1]
        lines = np.frombuffer(packed, np.float32).reshape(-1, 2, 2)
        dots = lines[len(overlay.edges):]
        expected = (sites.bind[:, :2] * [1, -1] + 1) * [400, 300]
        np.testing.assert_allclose(dots[:, 0], expected, atol=.0001)
        np.testing.assert_array_equal(dots[:, 0], dots[:, 1])
        chest = expected[overlay.shoulders].mean(axis=0)
        np.testing.assert_allclose(lines[:len(overlay.edges)],
                                   np.vstack((expected, chest))[overlay.edges], atol=.0001)
        frame.draw_vertices.assert_called_once_with(6 * len(lines))
        graph.view.return_value[3, 2] = -5.
        overlay.draw(frame, graph, sites.bind)
        frame.draw_vertices.assert_called_once_with(6 * len(lines))


class WalkingServiceTests(unittest.TestCase):
    def test_supervised_updates_label_the_combined_objective(self):
        with tempfile.TemporaryDirectory() as directory:
            history = LossHistory(Path(directory))
            history.path.write_text('{"update":1,"loss":0.01}\n'
                                    '{"update":2,"loss":0.4408,"supervised_loss":0.4397}\n')
            history.poll()
            bindings = history.bindings("Stand")
            self.assertEqual(bindings["history"], [dict(step=2, value=.4408)])
            self.assertIn("PPO + supervision", bindings["metric"])

    def test_preview_separates_clip_mean_from_final_worst_marker(self):
        from types import SimpleNamespace
        import torch
        from miranda_motor.preview import marker_summary

        env = SimpleNamespace(task=SimpleNamespace(age=torch.tensor([90])),
                              error_sum=torch.tensor([4.5]),
                              sites=SimpleNamespace(names=("pelvis", "finger_tip.R")),
                              positions=lambda: torch.tensor([[[0., 0., 0.], [.3, .4, 0.]]]),
                              targets=lambda tick: torch.zeros(1, 2, 3))
        self.assertIn("mean error 5.0 cm", marker_summary(env))
        self.assertIn("finger_tip.R 50.0 cm", marker_summary(env))
        self.assertEqual(marker_summary(SimpleNamespace()), "")

    def test_shared_dashboard_always_follows_shared_checkpoint(self):
        from types import SimpleNamespace
        from unittest.mock import Mock, patch
        from miranda_motor import dashboard
        from miranda_motor.course import NAMES
        with (tempfile.TemporaryDirectory() as directory,
              patch("miranda_motor.dashboard.find_trainer") as find,
              patch("miranda_motor.preview.preview") as preview):
            run = Path(directory)
            args = SimpleNamespace(run=run, asset="mesh", skill=None, level=None, seed=10, backend="auto", shared=True)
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
    def test_fixed_trajectory_check_starts_a_separate_series(self):
        with tempfile.TemporaryDirectory() as directory:
            history = LossHistory(Path(directory))
            history.path.write_text(
                '{"update":1351,"loss":0.27,"supervised_loss":0.26}\n'
                '{"update":1352,"loss":0.31,"trajectory_check_m":0.19,"trajectory_rmse_m":0.47}\n')
            history.poll()
            hud = history.bindings("Stand")
            self.assertIn("Trajectory RMS (m)", hud["metric"])
            self.assertEqual(hud["history"], [dict(step=1352, value=.19)])

    def test_hud_reports_all_eight_success_rates_at_displayed_level(self):
        import json
        from miranda_motor.course import NAMES
        from miranda_motor import dashboard
        with tempfile.TemporaryDirectory() as directory:
            history = LossHistory(Path(directory))
            checks = [dict(skill=action, level=d, success=i / 8 if d == .5 else 1., marker_error_m=.05)
                      for d in (.5, 0.) for i, action in enumerate(NAMES)]
            history.path.write_text(json.dumps(dict(update=75, validation=checks)) + "\n")
            history.poll()
            hud = history.bindings("Walk", "walk", .5)
            self.assertTrue(hud["showValidation"])
            xml = Path(dashboard.__file__).with_name("loss.xml").read_text()
            for action, rate in zip(NAMES, ("0%", "12.5%", "25%", "37.5%", "50%", "62.5%", "75%", "87.5%"), strict=True):
                self.assertEqual(hud[action + "Rate"], rate)
                self.assertIn("${" + action + "Rate}", xml)
            self.assertEqual(history.bindings("Stand", "stand", 0.)["standRate"], "100%")
            self.assertFalse(history.bindings("Specialist")["showValidation"])

    def test_old_loss_cutoff_and_per_skill_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            history = LossHistory(Path(directory))
            history.path.write_text(
                '{"update":319,"actor_steps":1,"loss":0.0121,"supervised_updates":1,"supervised_loss":0.2017}\n'
                '{"update":320,"actor_steps":0,"value_mse":0.014,"validation":['
                '{"skill":"stand","level":0,"marker_error_m":0.033,"success":0.75},'
                '{"skill":"walk","level":0,"marker_error_m":0.251,"success":0}]}\n')
            history.poll()
            stand = history.bindings("Stand", "stand", 0.)
            self.assertEqual(stand["history"], [dict(step=319, value=.2017)])
            self.assertIn("Gait supervision", stand["metric"])
            self.assertIn("75% passed", stand["validationText"])
            self.assertEqual(stand["walkRate"], "0%")
            self.assertEqual(stand["runRate"], "—")
            self.assertIn("25.1 cm", history.bindings("Walk", "walk", 0.)["validationText"])
            self.assertFalse(history.bindings("Stand", "stand", .5)["showValidation"])
            with history.path.open("a") as stream:
                stream.write('{"update":321,"actor_steps":2,"actor_loss":0.32,"loss":0.33,'
                             '"supervised_updates":2,"supervised_loss":0.31}\n')
            history.poll()
            self.assertEqual(list(history.points), [dict(step=321, value=.33)])
            self.assertIn("Eval 320", history.bindings("Stand", "stand", 0.)["validationText"])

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
                    self.assertEqual(panel.status, "Stopping...")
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


class ImitationDashboardTests(unittest.TestCase):
    def test_default_watch_and_explicit_shared(self):
        from unittest.mock import patch
        from miranda_motor.__main__ import main
        from miranda_motor.dashboard import HERE
        with patch("miranda_motor.preview.preview") as preview:
            main(["watch"])
            self.assertEqual(preview.call_args.args[0], HERE / "runs/imitate-walk/best.pt")
            self.assertTrue(preview.call_args.kwargs["imitation"])
            main(["watch", "--shared"])
            self.assertEqual(preview.call_args.args[0], HERE / "runs/markers-energy/latest.pt")
            self.assertFalse(preview.call_args.kwargs["imitation"])

    def test_start_resume_and_complete_without_ppo_course(self):
        import torch
        from unittest.mock import patch
        from miranda_motor.dashboard import TrainingService
        from miranda_motor.imitate import KIND, STAGES
        with (tempfile.TemporaryDirectory() as directory,
              patch("miranda_motor.dashboard.find_trainer", return_value=None),
              patch("miranda_motor.dashboard.subprocess.Popen") as spawn):
            run = Path(directory)
            TrainingService(run, "cpu", imitation=True, seed=317).start()
            self.assertEqual(spawn.call_args.args[0][1:], [
                "-m", "training.miranda_motor", "imitate", "--run", str(run.resolve()), "--backend", "cpu",
                "--until-complete", "--seed", "317"])
            torch.save(dict(kind=KIND, stage=1), run / "latest.pt")
            TrainingService(run, imitation=True).start()
            self.assertEqual(spawn.call_args.args[0][-2:], ["--until-complete", "--resume"])
            torch.save(dict(kind=KIND, stage=len(STAGES)), run / "latest.pt")
            service = TrainingService(run, imitation=True)
            service.start()
            self.assertEqual(service.status, "Walk complete")
            self.assertEqual(spawn.call_count, 2)

    def test_chart_separates_horizons_and_reports_actual_trial(self):
        import json
        with tempfile.TemporaryDirectory() as directory:
            history = LossHistory(Path(directory))
            rows = [dict(phase="transfer", update=i, horizon=h, predicted_after_m=.03,
                         avbd_after=dict(rms_m=.05, left_share=.75, steps=1, fell=False))
                    for i, h in enumerate([24, 24, 42], 1)]
            history.path.write_text("".join(json.dumps(row) + "\n" for row in rows))
            history.poll()
            hud = history.bindings("Transfer")
            self.assertEqual(hud["history"], [dict(step=3, value=.05)])
            self.assertIn("AVBD", hud["metric"])
            self.assertIn("75%", hud["imitationTrial"])
            self.assertIn("3.00 cm", hud["imitationProgress"])
            self.assertFalse(hud["showValidation"])
            with history.path.open("a") as journal:
                print(json.dumps(dict(rows[-1], update=4, rejected=True)), file=journal)
            history.poll()
            self.assertIn("Rejected trial", history.bindings("Transfer")["imitationProgress"])
            with history.path.open("a") as journal:
                print(json.dumps(dict(rows[-1], update=5, horizon=240, window_ticks=8,
                                      avbd_after=dict(rms_m=.1, steps=3, ticks=105,
                                                      left_share=1., fell=True))), file=journal)
            history.poll()
            self.assertEqual(history.bindings("Walk")["imitationTrial"], "Tick 105  ·  Landings 3  ·  Fell")
