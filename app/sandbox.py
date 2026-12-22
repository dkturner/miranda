"""Run disposable Python experiments in a networkless Linux Bubblewrap namespace."""
import importlib.util
import json
import os
from pathlib import Path
import re
import selectors
import shutil
import subprocess
import sys
import time
from contextlib import ExitStack
from tempfile import TemporaryFile


class PythonSandbox:
    def __init__(self, wheelhouse, shared_folder=None):
        self.shared_folder = shared_folder
        bwrap = shutil.which("bwrap")
        python = Path(f"/usr/bin/python{sys.version_info.major}.{sys.version_info.minor}")
        pip = importlib.util.find_spec("pip")
        if not bwrap or not python.is_file() or pip is None or not sys.platform.startswith("linux"):
            raise RuntimeError("Bubblewrap, system Python 3.14 and app-environment pip are required")
        triplet = subprocess.check_output([python, "-ISc",
            "import sysconfig;print(sysconfig.get_config_var('MULTIARCH') or '')"], text=True).strip()
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", triplet):
            raise RuntimeError("Cannot identify the system Python runtime libraries")
        lib = Path("/usr/lib") / triplet
        self.command = [bwrap, "--unshare-all", "--unshare-user", "--disable-userns",
                        "--cap-drop", "ALL", "--new-session", "--die-with-parent", "--clearenv",
                        "--setenv", "HOME", "/tmp", "--setenv", "PATH", "/usr/bin",
                        "--setenv", "OPENBLAS_NUM_THREADS", "1", "--setenv", "LANG", "C.UTF-8",
                        "--ro-bind", str(python), str(python),
                        "--ro-bind", f"/usr/lib/{python.name}", f"/usr/lib/{python.name}",
                        "--ro-bind", str(lib), str(lib), "--symlink", "usr/lib", "/lib",
                        "--ro-bind-try", "/usr/lib64", "/usr/lib64", "--symlink", "usr/lib64", "/lib64",
                        "--dev-bind", "/dev/null", "/dev/null", "--dev-bind", "/dev/urandom", "/dev/urandom",
                        "--size", str(192 * 1024**2), "--tmpfs", "/tmp",
                        "--ro-bind", str(Path(pip.origin).parent), "/installer/pip",
                        "--ro-bind", str(Path(__file__).with_name("sandbox_guest.py")), "/guest.py"]
        # Mount individual wheels. Other files alongside a wheel are never shared.
        packages = set()
        for wheel in sorted(Path(wheelhouse).glob("*.whl")):
            if wheel.is_symlink() or not wheel.is_file():
                continue
            name = wheel.name.split("-", 1)[0].lower().replace("_", "-")
            if re.fullmatch(r"[a-z0-9][a-z0-9.-]{0,63}", name):
                self.command.extend(["--ro-bind", str(wheel.resolve()), f"/wheels/{wheel.name}"])
                packages.add(name)
        self.packages = sorted(packages)
        self.guest = ["--remount-ro", "/", "--chdir", "/tmp", "--", str(python), "-ISBu", "/guest.py"]

    def run(self, code, packages, cancelled):
        if not isinstance(code, str) or len(code.encode()) > 4096 or len(packages) > 4:
            return 1, "Invalid experiment size"
        if any(name not in self.packages for name in packages):
            return 1, "Package unavailable in the wheel collection"
        data = json.dumps({"code": code, "packages": packages}, ensure_ascii=False).encode()
        # A regular temporary input avoids blocking on an unconsumed stdin pipe.
        with ExitStack() as files:
            temp = files.enter_context(TemporaryFile())
            temp.write(data)
            temp.flush()
            source = files.enter_context(open(f"/proc/self/fd/{temp.fileno()}", "rb"))
            mounts = []
            fds = ()
            if self.shared_folder is not None:
                folder = os.open(self.shared_folder, os.O_DIRECTORY | os.O_NOFOLLOW)
                files.callback(os.close, folder)
                mounts = ["--ro-bind-fd", str(folder), "/shared"]
                fds = (folder,)
            with subprocess.Popen(self.command + mounts + self.guest, pass_fds=fds, stdin=source, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, env={}, start_new_session=True) as child:
                deadline = time.monotonic() + 15
                output = bytearray()
                try:
                    with selectors.DefaultSelector() as reader:
                        reader.register(child.stdout, selectors.EVENT_READ)
                        while True:
                            if cancelled():
                                return 1, "Experiment interrupted"
                            if time.monotonic() >= deadline:
                                return 1, "Experiment exceeded 15 seconds"
                            if not reader.select(0.05):
                                continue
                            chunk = os.read(child.stdout.fileno(), 4096)
                            if not chunk:
                                # A script may close stdout and continue running.
                                if child.poll() is None:
                                    time.sleep(0.02)
                                    continue
                                break
                            output.extend(chunk)
                            if len(output) > 8192:
                                return 1, "Experiment exceeded 8 KiB of output"
                finally:
                    if child.poll() is None:
                        child.kill()
                    child.wait()
        text = output.decode("utf-8", errors="replace").strip()
        text = "".join(c if c.isprintable() or c == "\n" else " " for c in text)
        return child.returncode, text[:1600]

    def probe(self):
        status, text = self.run("print('ready')", [], lambda: False)
        if status or text != "ready":
            raise RuntimeError(text or f"Bubblewrap exited with status {status}")
