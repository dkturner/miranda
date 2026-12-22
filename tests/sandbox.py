"""Bubblewrap integration with a small offline wheel and no external services."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.sandbox import PythonSandbox


class SandboxTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not shutil.which("bwrap") or not Path("/usr/bin/python3.14").is_file():
            raise unittest.SkipTest("Requires Linux Bubblewrap and system Python 3.14")
        check = subprocess.run(["bwrap", "--unshare-all", "--unshare-user", "--disable-userns",
                                "--ro-bind", "/usr", "/usr", "--symlink", "usr/lib", "/lib",
                                "--symlink", "usr/lib64", "/lib64", "--", "/usr/bin/true"], capture_output=True)
        if check.returncode:
            raise unittest.SkipTest("Host does not permit a Bubblewrap namespace")

    def setUp(self):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        root = Path(directory)
        self.private = root/"private.txt"
        self.private.write_text("private")
        files = {"example_math.py": "def twice(x): return x*2\n",
                 "example_math-1.0.dist-info/METADATA": "Metadata-Version: 2.1\nName: example-math\nVersion: 1.0\n",
                 "example_math-1.0.dist-info/WHEEL": "Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n"}
        record = "example_math-1.0.dist-info/RECORD"
        files[record] = "".join(f"{path},,\n" for path in [*files, record])
        with zipfile.ZipFile(root/"example_math-1.0-py3-none-any.whl","w") as wheel:
            for path, content in files.items():
                wheel.writestr(path, content)
        self.sandbox = PythonSandbox(root)

    def run_code(self, code, packages=()):
        return self.sandbox.run(code, packages, lambda: False)

    def test_shared_directory_is_read_only(self):
        shared = self.private.parent/"shared"
        shared.mkdir()
        (shared/"example").write_bytes(b"sample")
        sandbox = PythonSandbox(self.private.parent, shared)
        self.assertEqual(sandbox.run("print(open('/shared/example').read())", [], lambda: False), (0,"sample"))
        status, _ = sandbox.run("open('/shared/example','w')", [], lambda: False)
        self.assertNotEqual(status, 0)
        self.assertEqual((shared/"example").read_bytes(), b"sample")

    def test_install_and_isolation(self):
        self.assertEqual(self.sandbox.packages, ["example-math"])
        self.assertEqual(self.run_code("import example_math; print(example_math.twice(9))", ["example-math"]), (0,"18"))
        check = f"""
import os, socket
assert not os.path.exists({str(self.private)!r})
assert not os.path.exists('/wheels/private.txt')
assert not os.path.exists('/proc')
assert 'HOME' in os.environ and os.environ['HOME'] == '/tmp'
try:
    socket.socket()
except PermissionError:
    pass
else:
    raise AssertionError('socket unexpectedly available')
open('marker', 'w').close()
print('isolated')
"""
        self.assertEqual(self.run_code(check), (0,"isolated"))
        self.assertEqual(self.run_code("import os; print(os.path.exists('marker'))"), (0,"False"))
        self.assertNotEqual(self.run_code("import example_math")[0], 0)
        self.assertNotEqual(self.run_code("print(1)", ["--index-url"])[0], 0)

    def test_output_and_cancellation(self):
        self.assertIn("exceeded", self.run_code("print('x'*9000)")[1])
        start = time.monotonic()
        result = self.sandbox.run("while True: pass", [], lambda: time.monotonic()-start > 0.2)
        self.assertIn("interrupted",result[1])
        self.assertLess(time.monotonic()-start, 3)


if __name__ == "__main__":
    unittest.main()
