"""Queue synthesized phrases and sample their visemes at speaker presentation time."""
from collections import deque
import threading
import time


class Playback:
    def __init__(self, device, rate):
        self.device = device
        self.rate = rate
        self.cancelled = threading.Event()
        self.tail_written = threading.Event()
        self.finished_input = False
        self.audible_until = 0.
        self.stream = None
        # One producer, one PortAudio callback. Only the callback consumes phrases.
        self.queue = deque()
        self.current = None
        self.offset = 0
        self.schedule = ()
        self.block = max(1, rate//50)
        self.silence = bytes(2*self.block)

    def weights(self):
        if self.cancelled.is_set():
            return None
        now = time.monotonic()
        for start, end, offset, track in self.schedule:
            if start <= now < end:
                pos = min((offset/self.rate + now-start)*100, len(track)-1)
                i = int(pos)
                fraction = pos-i
                return track[i]*(1-fraction) + track[min(i+1, len(track)-1)]*fraction
        return None

    def render(self, outdata, frames, timing, status):
        out = memoryview(outdata).cast('B')
        out[:] = self.silence
        if self.cancelled.is_set():
            raise self.device.CallbackAbort
        # PortAudio's timestamps share a clock with each other. Translate its
        # first-sample DAC timestamp onto the monotonic clock used by the viewer.
        now = time.monotonic()
        dac = now + max(0., timing.outputBufferDacTime-timing.currentTime)
        spans = [span for span in self.schedule if span[1] > now]
        written = 0
        while written < frames:
            if self.current is None:
                if not self.queue:
                    break
                self.current = self.queue.popleft()
                self.offset = 0
            pcm, track = self.current
            count = min(frames-written, len(pcm)//2-self.offset)
            out[2*written:2*(written+count)] = pcm[2*self.offset:2*(self.offset+count)]
            self.audible_until = dac + (written+count)/self.rate
            if track is not None:
                spans.append((dac+written/self.rate, self.audible_until, self.offset, track))
            written += count
            self.offset += count
            if 2*self.offset == len(pcm):
                self.current = None
        self.schedule = tuple(spans)
        if self.finished_input and self.current is None and not self.queue:
            self.tail_written.set()

    def submit(self, pcm, track):
        while self.queue and not self.cancelled.wait(.01):
            self.check_stream()
        if self.cancelled.is_set():
            return
        self.queue.append((memoryview(pcm), track))
        if self.stream is None:
            self.stream = self.device.RawOutputStream(
                samplerate=self.rate, channels=1, dtype='int16', latency='low', blocksize=self.block,
                callback=self.render)
            self.stream.start()

    def check_stream(self):
        if self.stream and not self.stream.active and not self.cancelled.is_set():
            raise RuntimeError('Speaker stream stopped unexpectedly')

    def finish(self):
        if self.stream is None:
            return
        self.finished_input = True
        while not self.cancelled.is_set() and not self.tail_written.wait(.02):
            self.check_stream()
        # Keep the final cues accessible until their samples reach the speaker.
        # Stop from the producer thread, which also works on PulseAudio hosts
        # that do not notify finished_callback after a callback-requested stop.
        if not self.cancelled.wait(max(0., self.audible_until-time.monotonic())):
            self.stream.stop(ignore_errors=False)

    def close(self):
        if self.stream is not None:
            self.stream.close()
