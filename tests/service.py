"""Exercise the native worker without running a renderer or opening a camera."""
from pathlib import Path
import sqlite3
import sys
import tempfile
import time
import unittest
from unittest.mock import patch
import io
import json
from contextlib import closing

sys.path.insert(0, sys.argv.pop(1))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _miranda import ThinkingService
from app.camera import Capture
from app.overlay import Overlay
from app.monitor import Monitor
from app.runtime import configured_server
from app.shared_files import SharedFiles

SIZE = 320*180*3


class ServiceTest(unittest.TestCase):
    def test_cmake_selected_server_survives_moving_the_build(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            build = root/"first"
            (build/"bin").mkdir(parents=True)
            name = "llama-server.exe" if sys.platform == "win32" else "llama-server"
            server = build/"bin"/name
            server.touch(mode=0o755)
            manifest = build/"miranda-llama-server.txt"
            manifest.write_text(f"bin/{name}\n")
            build.rename(root/"moved")
            module = root/"moved"/"_miranda.so"
            self.assertEqual(Path(configured_server(module)), module.parent/"bin"/name)
            installed = root/name
            installed.touch(mode=0o755)
            module.with_name(manifest.name).write_text(str(installed))
            self.assertEqual(Path(configured_server(module)), installed)

    def test_shared_folder_pagination_binary_and_scope(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            files = SharedFiles(root/"shared")
            def read(path, offset=0):
                return json.loads(files.inspect(path, offset))
            (root/"outside").write_text("private")
            (files.path/"link").symlink_to(root, target_is_directory=True)
            for i in range(30):
                (files.path/f"{i:02}.txt").write_text("read me")
            (files.path/"text").write_text("a"*3071 + "π and λ")
            (files.path/"binary").write_bytes(bytes(range(256))*4)
            first = read(".")
            rest = read(".", first["next_offset"])
            self.assertEqual(first["total"], 32)
            self.assertEqual(len(first["entries"] + rest["entries"]), 32)
            self.assertIsNone(rest["next_offset"])
            first = read("text")
            self.assertEqual(read("text", first["next_offset"])["text"], "π and λ")
            self.assertEqual(bytes.fromhex(read("binary", 512)["hex"]), bytes(range(256))*2)
            for path in ("../outside", str(root/"outside"), "link/outside", "missing"):
                self.assertIn("error", read(path))
            special = files.path/"odd names"
            special.mkdir()
            (special/"100%2F\udcff").write_bytes(b"example")
            name = read("odd names")["entries"][0]["name"]
            self.assertEqual(read("odd names/"+name)["text"], "example")
            self.assertIn("error", read("%2e%2e/outside"))

    def packet(self, service, predicate, timeout=4):
        end = time.monotonic()+timeout
        while time.monotonic() < end:
            packet = service.poll()
            self.assertFalse(packet["error"], packet["error"])
            if predicate(packet):
                return packet
            time.sleep(0.03)
        self.fail("timed out waiting for native worker")

    def test_monitor_reopens_saved_work_before_the_first_tick(self):
        with tempfile.TemporaryDirectory() as directory:
            db = str(Path(directory)/"desk.sqlite")

            def open_screen():
                service = ThinkingService(db, "test", avatar=True)
                try:
                    return service.poll()["display"]
                finally:
                    service.stop()

            def save(kind, body):
                with closing(sqlite3.connect(db)) as conn, conn:
                    conn.execute("INSERT INTO events(key,at,kind,source,body,handled) VALUES(?,1,?,'test',?,1)",
                                 (kind, kind, json.dumps(body)))

            monitor = Monitor()
            monitor.update(open_screen(), 0)
            self.assertTrue(monitor.pages[0][1])  # The empty workspace has visible body text.
            with closing(sqlite3.connect(db)) as conn, conn:
                conn.execute("UPDATE notebook_state SET reflection='A public notebook entry.'")
            self.assertEqual(open_screen()[2][0][2], "A public notebook entry.")
            page = {"title": "Tide tables", "url": "https://example.org/tides", "excerpt": "Lunar tides vary."}
            save("web_page", page)
            save("reading_note", {"title": page["title"], "url": page["url"], "text": "Already read."})
            monitor.update(open_screen(), 1)
            self.assertEqual(monitor.pages[0], ("example.org", ["Lunar tides vary."]))
            save("python_result", {"purpose": "Test a sum", "code": "print(1+2)", "exit_status": 0, "output": "3"})
            monitor.update(open_screen(), 2)
            self.assertEqual(monitor.pages[:2], [("Output (exit 0)", ["3"]), ("Python", ["print(1+2)"])])

    def test_sidebar_restores_five_open_tasks_in_dispatch_order(self):
        with tempfile.TemporaryDirectory() as directory:
            db = str(Path(directory)/"tasks.sqlite")
            ThinkingService(db, "test").stop()
            with closing(sqlite3.connect(db)) as conn, conn:
                for i, (kind, status) in enumerate([
                    ("article_read","open"), ("commitment","completed"), ("article_question","open"),
                    ("commitment","open"), ("article_read","open"), ("commitment","blocked"),
                    ("article_question","cancelled"), ("article_read","open"), ("commitment","open"),
                ], 1):
                    event = conn.execute("INSERT INTO events(key,at,kind,source,body,handled) "
                                         "VALUES(?,0,'transcript','test','{}',1)", (str(i),))
                    conn.execute("INSERT INTO tasks(source,kind,status,goal) VALUES(?,?,?,?)",
                                 (event.lastrowid, kind, status, f"Task {i}"))
            service = ThinkingService(db, "test")
            try:
                overlay = Overlay("Camera")
                overlay.update(service.poll(), "")
                self.assertEqual(overlay.active_tasks, [(i, f"Task {i}") for i in (4,9,3,1,5)])
            finally:
                service.stop()

    def test_frame_identity_and_shutdown(self):
        service = ThinkingService("", "test")
        self.addCleanup(service.stop)
        with self.assertRaises(ValueError):
            service.submit_frame(b"short")
        frame = bytes([55, 155, 88]) * (SIZE//3)
        service.submit_frame(frame)
        packet = self.packet(service, lambda p: p["frame"] and p["events"])
        self.assertFalse(any(e[2] == "observation" for e in packet["events"]))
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
                self.packet(service, lambda p: p["frame"])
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
