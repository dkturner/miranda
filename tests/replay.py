"""Black-box checks against separate invocations of the public executable."""
import json
from contextlib import closing
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

BINARY, FIXTURES = Path(sys.argv[1]), Path(sys.argv[2])
SHADOW = FIXTURES / "shadow.json"


def run(*args):
    return json.loads(subprocess.check_output([BINARY, *args], text=True))


def matching(rows, kind):
    return [row for row in rows if row["kind"] == kind]


class ReplayTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.db = Path(self.temp.name) / "robot.sqlite"

    def shadow(self, *args):
        return run("replay", SHADOW, "--db", self.db, *args)

    def variant(self, **changes):
        document = json.loads(SHADOW.read_text())
        document.update(changes)
        fixture = Path(self.temp.name) / "variant.json"
        fixture.write_text(json.dumps(document))
        return fixture

    def test_restart_and_context_rebuild(self):
        midway = self.shadow("--until", "300")
        self.assertEqual(matching(midway["items"], "intention")[0]["status"], "open")
        self.assertEqual([a["kind"] for a in midway["actions"]], ["speak"])
        self.assertEqual(midway, run("inspect", self.db))

        due = self.shadow("--until", "605")
        action, = matching(due["actions"], "inspect_camera")
        self.assertEqual(action["status"], "pending")
        self.assertIsNone(action["result"])
        self.assertFalse(matching(due["events"], "camera_frame"))
        self.assertEqual(matching(due["items"], "hypothesis")[0]["version"], 1)

        final = self.shadow()
        action, = matching(final["actions"], "inspect_camera")
        frame, = matching(final["events"], "camera_frame")
        self.assertEqual(frame["at"], action["requested"] + 1)
        self.assertEqual(frame["id"], action["result"])
        self.assertEqual(frame["body"]["value"], 46)
        first, baseline = matching(final["events"], "observation")
        self.assertEqual(action["requested"], baseline["at"] + 600)
        self.assertEqual(matching(final["items"], "intention")[0]["status"], "completed")
        hypothesis, = matching(final["items"], "hypothesis")
        links = [link for link in final["evidence"] if link["item"] == hypothesis["id"]]
        self.assertEqual([e["event"] for e in links if e["version"] == 1], [first["id"], baseline["id"]])
        self.assertEqual([e["event"] for e in links if e["version"] == 2], [baseline["id"], frame["id"]])
        self.assertEqual(final, run("replay", SHADOW))
        self.assertEqual(final, self.shadow())

    def test_missing_or_stale_camera(self):
        for frames in ([], [{"at_s": 605, "feature": "edge", "unit": "px", "value": 99}]):
            result = run("replay", self.variant(camera=frames))
            action, = matching(result["actions"], "inspect_camera")
            missing, = matching(result["events"], "camera_missing")
            self.assertEqual(action["status"], "failed")
            self.assertEqual(action["result"], missing["id"])
            self.assertEqual(missing["at"], action["requested"] + 5)
            self.assertFalse(matching(result["events"], "camera_frame"))
            self.assertTrue(any("No fresh frame" in r["text"] for r in result["revisions"]))

    def test_other_scene_without_speech(self):
        result = run("replay", FIXTURES / "lamp.json")
        self.assertEqual([a["kind"] for a in result["actions"]], ["inspect_camera"])
        self.assertTrue(any("unchanged at 130.0 lux" in r["text"] for r in result["revisions"]))

    def test_unchanged_observations_are_silent(self):
        observations = json.loads(SHADOW.read_text())["inputs"][:2]
        observations[1]["value"] = observations[0]["value"]
        result = run("replay", self.variant(inputs=observations))
        self.assertEqual(result["actions"], [])
        self.assertEqual(result["items"], [])

    def test_failed_commit_leaves_due_event_retryable(self):
        self.shadow("--until", "300")
        with closing(sqlite3.connect(self.db)) as conn, conn:
            conn.execute("CREATE TRIGGER fault BEFORE INSERT ON outbox BEGIN SELECT RAISE(ABORT,'test fault'); END")
        failed = subprocess.run([BINARY, "replay", SHADOW, "--db", self.db], capture_output=True)
        self.assertNotEqual(failed.returncode, 0)
        self.assertIn(b"test fault", failed.stderr)
        state = run("inspect", self.db)
        self.assertEqual(matching(state["events"], "intention_due")[0]["handled"], 0)
        self.assertEqual(matching(state["items"], "intention")[0]["status"], "open")
        self.assertFalse(matching(state["actions"], "inspect_camera"))
        with closing(sqlite3.connect(self.db)) as conn, conn:
            conn.execute("DROP TRIGGER fault")
        self.assertEqual(self.shadow(), run("replay", SHADOW))

    def test_resume_rejects_changed_fixture(self):
        initial = self.shadow("--until", "300")
        changed = self.variant(camera=[])
        result = subprocess.run([BINARY, "replay", changed, "--db", self.db], capture_output=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(b"different replay fixture", result.stderr)
        self.assertEqual(initial, run("inspect", self.db))


if __name__ == "__main__":
    unittest.main(argv=[sys.argv[0]], verbosity=2)
