"""Own a loopback llama.cpp child for the lifetime of the application."""
from contextlib import contextmanager
import http.client
import os
from pathlib import Path
import shutil
import socket
import subprocess
import time


def configured_server(module_file):
    location = module_file.with_name("miranda-llama-server.txt")
    if location.is_file():
        binary = location.parent / location.read_text(encoding="utf-8").strip()
        if shutil.which(str(binary)):
            return str(binary)
    return shutil.which(str(module_file.with_name("llama-server"))) or "llama-server"


@contextmanager
def model_server(binary, model, projector, alias, *, gpu_voice=False):
    for path in (model, projector):
        if not Path(path).is_file():
            raise ValueError(f"Missing local model file: {path}")
    if not shutil.which(str(binary)):
        raise ValueError(f"Missing llama-server executable: {binary}")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1",0))
        port = sock.getsockname()[1]
    env = os.environ.copy()
    if gpu_voice:
        # Caramel's vocoder and the viewer allocate after llama.cpp fits its layers.
        env.setdefault("LLAMA_ARG_FIT_TARGET", "3072")
    process = subprocess.Popen([
        str(binary), "--offline", "--host", "127.0.0.1", "--port", str(port), "--alias", alias,
        "-m", str(model), "--mmproj", str(projector), "-np", "1", "-c", "16384", "-fa", "on",
        "-ctk", "q8_0", "-ctv", "q8_0", "--no-webui", "--reasoning-budget", "0",
    ], env=env)
    try:
        deadline = time.monotonic()+180
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise RuntimeError(f"llama-server exited during startup (status {process.returncode})")
            conn = http.client.HTTPConnection("127.0.0.1",port,timeout=1)
            try:
                conn.request("GET","/health")
                if conn.getresponse().status == 200:
                    break
            except OSError:
                pass
            finally:
                conn.close()
            time.sleep(0.2)
        else:
            raise RuntimeError("Local model startup timed out")
        yield port
    finally:
        process.terminate()
        try:
            process.wait(timeout=8)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
