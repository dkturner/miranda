"""Exercise the native worker without running a renderer or opening a camera."""
from pathlib import Path
import sqlite3
import sys
import tempfile
import time
import unittest
from unittest.mock import patch
import io

sys.path.insert(0, sys.argv.pop(1))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _thinkbot import ThinkingService
from app.camera import Capture
from app.overlay import Overlay

SIZE = 320*180*3


class ServiceTest(unittest.TestCase):
    def packet(self, service, predicate, timeout=4):
        end = time.monotonic()+timeout
        while time.monotonic() < end:
            packet = service.poll()
            self.assertFalse(packet["error"], packet["error"])
            if predicate(packet):
                return packet
            time.sleep(0.03)
        self.fail("timed out waiting for native worker")

    def test_frame_identity_and_shutdown(self):
        service = ThinkingService("", "test")
        self.addCleanup(service.stop)
        with self.assertRaises(ValueError):
            service.submit_frame(b"short")
        frame = bytes([55, 155, 88]) * (SIZE//3)
        service.submit_frame(frame)
        packet = self.packet(service, lambda p: p["frame"] and any(e[2]=="observation" for e in p["events"]))
        seq, _, seen = packet["frame"]
        self.assertEqual(seen, frame)
        self.assertIsNone(service.poll(0, seq)["frame"])
        self.assertEqual(service.poll(packet["events"][-1][0], seq)["events"], [])
        service.stop()
        with self.assertRaises(RuntimeError):
            service.submit_frame(frame)

    def test_disconnected_capture_keeps_last_complete_frame(self):
        frame = bytes([90, 55, 40]) * (SIZE//3)
        with patch("app.camera.subprocess.Popen") as spawn:
            spawn.return_value.stdout = io.BytesIO(frame + b"partial")
            service = ThinkingService("", "video-test")
            self.addCleanup(service.stop)
            with Capture(service, "/dev/video0") as capture:
                deadline = time.monotonic()+2
                while not capture.error and time.monotonic()<deadline:
                    time.sleep(.01)
                self.assertEqual(capture.error, "Camera disconnected")
                packet = self.packet(service, lambda p: p["frame"])
                viewer = Overlay("Camera")
                viewer.update(packet, capture.error)
                viewer.update(service.poll(viewer.event_id, viewer.frame_id), capture.error)
                self.assertEqual(viewer.image.tobytes(), frame)
                self.assertEqual(viewer.status, "Camera disconnected")

    def test_background_follow_up_and_caption_after_restart(self):
        with tempfile.TemporaryDirectory() as directory:
            db = Path(directory)/"memory.sqlite"
            service = ThinkingService(str(db), "test")
            try:
                service.submit_frame(bytes([20])*SIZE)
                self.packet(service, lambda p: any(e[2]=="observation" for e in p["events"]))
                time.sleep(2.1)
                service.submit_frame(bytes([80])*SIZE)
                self.packet(service, lambda p: any(e[2]=="plan" for e in p["events"]))
            finally:
                service.stop()
            # Move the durable appointment to the current instant to exercise
            # restart recovery without an eight-second wait.
            with sqlite3.connect(db) as conn:
                conn.execute("UPDATE items SET due=? WHERE kind='intention'", (int(time.time()),))
            conn.close()
            service = ThinkingService(str(db), "test")
            try:
                self.packet(service, lambda p: any(e[2]=="attention" and "fresh" in e[3] for e in p["events"]))
                time.sleep(1.1)
                service.submit_frame(bytes([130])*SIZE)
                packet = self.packet(service, lambda p: any(e[2]=="speech" for e in p["events"]))
                self.assertEqual([e[3] for e in packet["events"] if e[2]=="speech"],
                                 ["The view has grown brighter since my last check."])
            finally:
                service.stop()


if __name__ == "__main__":
    unittest.main()
