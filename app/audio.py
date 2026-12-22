"""Local, half-duplex speech with bounded PCM buffers."""
from collections import deque
import shutil
import subprocess
import threading
import time

import numpy as np

RATE = 16000
BLOCK = 512  # One 32 ms Silero window at 16 kHz
END_SILENCE = 16


class SpeechDetector:
    """Streaming state for the Silero v6 network shipped with faster-whisper."""
    def __init__(self):
        from faster_whisper.vad import get_vad_model
        self.session = get_vad_model().session
        self.reset()

    def reset(self):
        self.h = np.zeros((1, 1, 128), dtype=np.float32)
        self.c = np.zeros_like(self.h)
        self.context = np.zeros(64, dtype=np.float32)

    def voiced(self, block, continuing):
        samples = np.frombuffer(block, dtype="<i2").astype(np.float32) / 32768
        window = np.concatenate((self.context, samples))[None, :]
        score, self.h, self.c = self.session.run(None, {"input": window, "h": self.h, "c": self.c})
        self.context = samples[-64:]
        return score.item() >= (0.35 if continuing else 0.60)



class Utterance:
    def __init__(self):
        self.lead = deque(maxlen=8)
        self.blocks = []
        self.quiet = 0
        self.voiced = 0

    def feed(self, block, voiced):
        started = voiced and not self.blocks
        if started:
            self.blocks.extend(self.lead)
            self.lead.clear()
        if not self.blocks and not voiced:
            self.lead.append(block)
            return False, None
        self.blocks.append(block)
        self.voiced += int(voiced)
        self.quiet = 0 if voiced else self.quiet+1
        if self.quiet < END_SILENCE and len(self.blocks) < 375:
            return started, None
        data = b"".join(self.blocks) if self.voiced >= 4 else b""
        self.__init__()
        return started, data


class Recognizer:
    def __init__(self, path):
        from faster_whisper import WhisperModel
        self.model = WhisperModel(str(path), device="cpu", compute_type="int8",
                                  cpu_threads=4, local_files_only=True)

    def text(self, pcm):
        samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32)/32768
        segments, _ = self.model.transcribe(samples, language="en", beam_size=1,
                                            condition_on_previous_text=False, vad_filter=True)
        return " ".join(segment.text.strip() for segment in segments).strip()


class Voice:
    def __init__(self, path):
        from piper_tts import PiperVoice
        self.name = "Piper"
        self.model = PiperVoice.load(path, use_cuda=False)
        self.rate = self.model.config.sample_rate

    def samples(self, words, cancelled=lambda: False):
        for chunk in self.model.synthesize(words):
            if cancelled():
                return
            yield chunk.audio_int16_bytes


class Audio:
    def __init__(self, service, recognizer=None, voice=None):
        self.service = service
        self.recognizer = recognizer
        self.voice = voice
        self.cv = threading.Condition()
        self.done = False
        self.muted = False
        self.hearing = self.decoding = self.speaking = False
        self.quiet_until = 0
        self.segment = self.words = None
        self.input = self.output = None
        self.threads = []

    def __enter__(self):
        if self.voice and not shutil.which("aplay"):
            raise RuntimeError("Speaker output requires ALSA aplay")
        if self.recognizer:
            self.detector = SpeechDetector()
            self.input = subprocess.Popen([
                "gst-launch-1.0", "-q", "autoaudiosrc", "!", "audioconvert", "!", "audioresample", "!",
                "audio/x-raw,format=S16LE,rate=16000,channels=1,layout=interleaved", "!", "fdsink", "fd=1",
            ], stdout=subprocess.PIPE)
            self.start(self.capture)
            self.start(self.transcribe)
            self.service.device_status("Microphone on. Listening for speech.")
        if self.voice:
            self.start(self.play)
            self.service.device_status(f"Speaker on ({self.voice.name}). Press M to mute or interrupt.")
        return self

    def start(self, target):
        thread = threading.Thread(target=target, name=target.__name__)
        self.threads.append(thread)
        thread.start()

    def capture(self):
        gate = Utterance()
        try:
            while True:
                block = self.input.stdout.read(BLOCK*2)
                with self.cv:
                    if self.done:
                        return
                    if len(block) != BLOCK*2:
                        raise OSError("Microphone disconnected")
                    if self.speaking or self.decoding or time.monotonic() < self.quiet_until:
                        gate = Utterance()
                        self.detector.reset()
                        continue
                    started, data = gate.feed(block, self.detector.voiced(block, self.hearing))
                    if started:
                        self.hearing = True
                        self.service.listening(True)
                    if data is not None:
                        self.hearing = False
                        if data:
                            self.decoding = True
                            self.segment = data
                            self.cv.notify_all()
                        else:
                            self.service.listening(False)
                            self.cv.notify_all()
        except (OSError, RuntimeError) as exc:
            self.service.device_status(str(exc))
        finally:
            with self.cv:
                self.hearing = False
                if not self.decoding:
                    self.service.listening(False)
                self.cv.notify_all()

    def transcribe(self):
        while True:
            with self.cv:
                self.cv.wait_for(lambda: self.done or self.segment is not None)
                if self.done:
                    return
                segment, self.segment = self.segment, None
            try:
                text = self.recognizer.text(segment)
                with self.cv:
                    if text and not self.done:
                        self.words = None  # A new confirmed turn supersedes queued playback.
                        self.service.submit_transcript(text)
            except (ValueError, OSError, RuntimeError) as exc:
                self.service.device_status(f"Transcription failed: {exc}")
            finally:
                with self.cv:
                    self.service.listening(False)
                    self.decoding = False
                    self.cv.notify_all()

    def say(self, caption_id, words):
        with self.cv:
            if self.voice and not (self.done or self.muted):
                self.words = (caption_id,words,time.monotonic()+10)
                self.cv.notify_all()

    def toggle_mute(self):
        if not self.voice:
            return
        with self.cv:
            self.muted = not self.muted
            self.words = None
            if self.muted and self.output:
                self.output.terminate()
        self.service.device_status("Speaker muted." if self.muted else "Speaker on.")

    def play(self):
        while True:
            with self.cv:
                self.cv.wait_for(lambda: self.done or (self.words is not None and not self.hearing and not self.decoding))
                if self.done:
                    return
                caption_id, words, expiry = self.words
                self.words = None
                if self.muted or time.monotonic() >= expiry:
                    continue
                self.speaking = True
            proc = None
            try:
                proc = subprocess.Popen(["aplay","-q","-t","raw","-f","S16_LE","-c","1","-r",str(self.voice.rate)],
                                        stdin=subprocess.PIPE)
                with self.cv:
                    self.output = proc
                    if self.done or self.muted:
                        proc.terminate()

                def cancelled():
                    with self.cv:
                        return self.done or self.muted or proc.poll() is not None

                for samples in self.voice.samples(words, cancelled):
                    if cancelled():
                        break
                    proc.stdin.write(samples)
                interrupted = cancelled()
                proc.stdin.close()
                rc = proc.wait(timeout=15)
                if rc and not (self.done or self.muted):
                    raise OSError(f"Audio player exited with status {rc}")
                outcome = "interrupted" if interrupted or rc else "delivered"
                self.service.playback_result(caption_id,outcome)
                self.service.device_status("Playback interrupted." if interrupted or rc else "Playback completed.")
            except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired) as exc:
                self.service.playback_result(caption_id,"interrupted" if self.done or self.muted else "failed")
                self.service.device_status("Playback interrupted." if self.done or self.muted else f"Playback failed: {exc}")
            finally:
                if proc and proc.poll() is None:
                    proc.kill()
                    proc.wait()
                if proc and not proc.stdin.closed:
                    try:
                        proc.stdin.close()
                    except BrokenPipeError:
                        pass
                with self.cv:
                    self.output = None
                    self.speaking = False
                    self.quiet_until = time.monotonic()+0.4

    def __exit__(self, *exc):
        with self.cv:
            self.done = True
            self.cv.notify_all()
            if self.output:
                self.output.terminate()
        if self.input:
            self.input.terminate()
            try:
                self.input.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.input.kill()
                self.input.wait()
        for thread in self.threads:
            thread.join()
        if self.input:
            self.input.stdout.close()
