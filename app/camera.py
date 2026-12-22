"""Bounded RGB capture for the native service. Pixel buffers stay in RAM."""
import math
import subprocess
import threading
import time

import numpy as np

WIDTH, HEIGHT = 320, 180


def calibration_frame(seconds):
    # A moving luminance ramp gives the service a repeatable visual stimulus.
    x = np.linspace(0, 1, WIDTH)
    y = np.linspace(0, 1, HEIGHT)[:, None]
    colors = np.array([[212, 214, 204], [206, 177, 92], [85, 168, 168], [109, 153, 110],
                       [161, 112, 142], [190, 105, 92], [90, 120, 163], [97, 104, 108]])
    bands = colors[np.minimum((x * len(colors)).astype(int), len(colors)-1)]
    light = 0.70 + 0.28 * math.sin(seconds * 0.27)
    shade = np.where(x + 0.25*y < 0.40 + 0.20*math.sin(seconds*0.37), 0.58, 1.0)
    return (bands[None, :, :] * (light * shade)[:, :, None]).astype(np.uint8).tobytes()


class Capture:
    def __init__(self, service, device):
        self.service = service
        self.device = device
        self.error = ""
        self.done = threading.Event()
        self.process = None
        self.thread = None

    def __enter__(self):
        self.lock = threading.Lock()
        self.thread = threading.Thread(target=self._run, name="camera")
        self.thread.start()
        return self

    def _connect(self):
        command = [
            "gst-launch-1.0", "-q", "v4l2src", f"device={self.device}", "!", "decodebin",
            "!", "videoconvert", "!", "videoscale", "!", "videorate", "!",
            f"video/x-raw,format=RGB,width={WIDTH},height={HEIGHT},framerate=5/1,pixel-aspect-ratio=1/1",
            "!", "fdsink", "fd=1",
        ]
        with self.lock:
            if self.done.is_set():
                return
            self.process = subprocess.Popen(command, stdout=subprocess.PIPE)
        try:
            while not self.done.is_set():
                pixels = self.process.stdout.read(WIDTH*HEIGHT*3)
                if len(pixels) != WIDTH*HEIGHT*3:
                    self.error = "Camera disconnected"
                    return
                self.service.submit_frame(pixels)
                self.error = ""
        finally:
            with self.lock:
                process, self.process = self.process, None
            process.terminate()
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            process.stdout.close()

    def _run(self):
        start = time.monotonic()
        try:
            while not self.done.is_set():
                if self.device:
                    try:
                        self._connect()
                    except OSError as error:
                        self.error = f"Cannot start camera: {error.strerror}"
                    self.done.wait(3)
                else:
                    self.service.submit_frame(calibration_frame(time.monotonic()-start))
                    self.done.wait(0.2)
        except RuntimeError as error:
            self.error = str(error)

    def __exit__(self, *exc):
        self.done.set()
        with self.lock:
            if self.process:
                # Release the blocked stdout read even if a device stops producing frames.
                self.process.kill()
        self.thread.join()
