"""Local, half-duplex speech with bounded PCM buffers."""
from collections import deque
import select
import subprocess
import threading
import time

import numpy as np

from .caramel import CaramelVoice, phrases
from .playback import Playback

RATE = 16000
BLOCK = 512  # One 32 ms Silero window at 16 kHz
PREROLL_BLOCKS = (2*RATE + BLOCK-1) // BLOCK  # Keep quiet words preceding a confident speech onset.
END_SILENCE = 24  # Allow a brief pause after a greeting or the first words of a question.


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
        return score.item() >= (0.35 if continuing else 0.50)



class Utterance:
    def __init__(self):
        self.reset()

    def reset(self):
        self.lead = deque(maxlen=PREROLL_BLOCKS)
        self.blocks = []
        self.prefix = 0
        self.quiet = 0
        self.voiced = 0

    def feed(self, block, voiced):
        started = voiced and not self.blocks
        if started:
            self.blocks.extend(self.lead)
            self.prefix = len(self.lead)
            self.lead.clear()
        if not self.blocks and not voiced:
            self.lead.append(block)
            return False, None
        self.blocks.append(block)
        self.voiced += int(voiced)
        self.quiet = 0 if voiced else self.quiet+1
        if self.quiet < END_SILENCE and len(self.blocks)-self.prefix < 375:
            return started, None
        data = b"".join(self.blocks) if self.voiced >= 4 else b""
        prior = self.blocks
        self.reset()
        if not data:
            # A tentative onset can be the first soft syllable of the next turn.
            self.lead.extend(prior[-PREROLL_BLOCKS:])
        return started, data


class Recognizer:
    def __init__(self, path):
        from faster_whisper import WhisperModel
        self.model = WhisperModel(str(path), device="cpu", compute_type="int8",
                                  cpu_threads=4, local_files_only=True)

    def text(self, pcm):
        # Provide a short acoustic baseline even when speech starts at the first captured sample.
        samples = np.pad(np.frombuffer(pcm, dtype="<i2").astype(np.float32)/32768, (RATE//4, 0))
        segments, _ = self.model.transcribe(samples, language="en", beam_size=5,
                                            condition_on_previous_text=False, vad_filter=False)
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
    def __init__(self, service, recognizer=None, voice=None, *, lip_sync=False, mic_source=None):
        self.service = service
        self.recognizer = recognizer
        self.voice = voice
        if isinstance(voice, CaramelVoice):
            voice.on_cpu_fallback = service.device_status
        self.lip_sync = lip_sync
        self.mic_source = mic_source
        self.capture_status = None
        self.aligner = None
        self.cv = threading.Condition()
        self.done = False
        self.muted = False
        self.hearing = self.decoding = False
        self.quiet_until = 0
        self.segments = deque()
        self.words = deque()
        self.input = self.output = None
        self.threads = []

    def __enter__(self):
        if self.voice:
            import sounddevice
            self.device = sounddevice
            if self.lip_sync:
                from .visemes import Aligner
                self.aligner = Aligner()
        if self.recognizer:
            self.detector = SpeechDetector()
            self.start(self.capture)
            self.start(self.transcribe)
        if self.voice:
            self.start(self.play)
            label = self.voice.name
            if isinstance(self.voice, CaramelVoice):
                label += f" on {self.voice.device.type.upper()}"
            self.service.device_status(f"Speaker on ({label}). Press M to mute or interrupt.")
        return self

    def start(self, target):
        thread = threading.Thread(target=target, name=target.__name__)
        self.threads.append(thread)
        thread.start()

    def capture(self):
        while True:
            with self.cv:
                if self.done:
                    return
            try:
                self.capture_stream()
                return  # Shutdown requested.
            except Exception as exc:
                # Device and ONNX backends raise their own exception types.
                with self.cv:
                    self.hearing = False
                    if not self.decoding and not self.segments:
                        self.service.listening(False)
                    self.cv.notify_all()
                    if self.done:
                        return
                    error = f"{exc}. Reconnecting microphone."
                    if self.capture_status != error:
                        self.service.device_status(error)
                        self.capture_status = error
                    self.cv.wait_for(lambda: self.done, timeout=2)

    def capture_stream(self):
        source_name = self.mic_source
        if not source_name:
            try:
                default = subprocess.run(["pactl", "get-default-source"], capture_output=True,
                                         text=True, timeout=2)
                if default.returncode == 0:
                    source_name = default.stdout.strip()
            except (OSError, subprocess.TimeoutExpired):
                pass  # Systems without a PulseAudio server can use GStreamer's default input.
        # Leave the Pulse stream unpinned so the desktop can move it when the default changes.
        source = ["pulsesrc"] if source_name else ["autoaudiosrc"]
        if self.mic_source:
            source.append(f"device={self.mic_source}")
        command = ["gst-launch-1.0", "-q", *source, "!", "audioconvert", "!", "audioresample", "!",
                   "audio/x-raw,format=S16LE,rate=16000,channels=1,layout=interleaved", "!", "fdsink", "fd=1"]
        with self.cv:
            if self.done:
                return
            process = self.input = subprocess.Popen(command, stdout=subprocess.PIPE, bufsize=0)

        try:
            gate = Utterance()
            self.detector.reset()
            pending = bytearray()
            first_block = True
            while True:
                if not select.select([process.stdout], [], [], 4)[0]:
                    raise OSError("No microphone samples for four seconds")
                chunk = process.stdout.read(2*BLOCK - len(pending))
                if not chunk:
                    raise OSError("Microphone disconnected")
                pending.extend(chunk)
                if len(pending) < 2*BLOCK:
                    continue
                if first_block:
                    source_label = f" ({self.mic_source})" if self.mic_source else " (system default)"
                    self.capture_status = f"Microphone connected{source_label}. Listening for speech."
                    self.service.device_status(self.capture_status)
                    first_block = False
                self.feed_microphone(gate, pending)
                pending = bytearray()
        finally:
            with self.cv:
                self.input = None
            process.kill()
            process.wait()
            process.stdout.close()

    def feed_microphone(self, gate, block):
        with self.cv:
            if self.output and self.output.audible_until:
                self.quiet_until = max(self.quiet_until, self.output.audible_until + 0.4)
            if time.monotonic() < self.quiet_until:
                gate.reset()
                self.detector.reset()
                if self.hearing:
                    self.hearing = False
                    self.service.listening(self.decoding or bool(self.segments))
                    self.cv.notify_all()
                return
            started, data = gate.feed(block, self.detector.voiced(block, self.hearing))
            if started:
                self.hearing = True
                self.service.listening(True)
            if data is not None:
                self.hearing = False
                if data and len(self.segments) < 4:
                    self.segments.append(data)
                elif data:
                    self.service.device_status("Transcription queue full. A speech segment was missed.")
                if not self.decoding and not self.segments:
                    self.service.listening(False)
                self.cv.notify_all()

    def transcribe(self):
        while True:
            with self.cv:
                self.cv.wait_for(lambda: self.done or self.segments)
                if self.done:
                    return
                self.decoding = True
                segment = self.segments.popleft()
            try:
                text = self.recognizer.text(segment)
                with self.cv:
                    if text and not self.done:
                        self.discard_pending("a new speech turn arrived")
                        if self.output:
                            self.output.cancelled.set()
                        self.service.submit_transcript(text)
                    elif not self.done:
                        self.service.device_status("Speech detected, but Whisper returned no words.")
            except (ValueError, OSError, RuntimeError) as exc:
                self.service.device_status(f"Transcription failed: {exc}")
            finally:
                with self.cv:
                    self.decoding = False
                    self.service.listening(self.hearing or bool(self.segments))
                    self.cv.notify_all()

    def skipped(self, caption_id, reason):
        self.service.playback_result(caption_id, "interrupted")
        self.service.device_status(f"Reply skipped: {reason}.")

    def discard_pending(self, reason):
        while self.words:
            caption_id, _, _ = self.words.popleft()
            self.skipped(caption_id, reason)

    def say(self, caption_id, words, at=None):
        with self.cv:
            if not self.voice or self.done:
                return
            remaining = 10 if at is None else 10 - max(0, time.time()-at)
            if self.muted:
                self.skipped(caption_id, "speaker muted")
            elif remaining <= 0:
                self.skipped(caption_id, "caption expired before playback")
            else:
                # A follow-up may arrive while the first response is still being synthesized.
                # Confirmed user speech and mute clear every queued caption for the old turn.
                expiry = None if self.output or self.words else time.monotonic()+remaining
                self.words.append((caption_id, words, expiry))
                self.cv.notify_all()

    def toggle_mute(self):
        if not self.voice:
            return
        with self.cv:
            self.muted = not self.muted
            if self.muted:
                self.discard_pending("speaker muted")
            if self.muted and self.output:
                self.output.cancelled.set()
            self.cv.notify_all()
        self.service.device_status("Speaker muted." if self.muted else "Speaker on.")

    def mouth_weights(self):
        with self.cv:
            playback = self.output
        return playback.weights() if playback else None

    def play(self):
        while True:
            with self.cv:
                self.cv.wait_for(lambda: self.done or (self.words and not self.hearing
                                                       and not self.decoding and not self.segments))
                if self.done:
                    return
                caption_id, words, expiry = self.words.popleft()
                if expiry is not None and time.monotonic() >= expiry:
                    self.skipped(caption_id, "caption expired while waiting to speak")
                    continue
                playback = self.output = Playback(self.device, self.voice.rate)
            try:
                for phrase in phrases(words):
                    if playback.cancelled.is_set():
                        break
                    pcm = b"".join(self.voice.samples(phrase, playback.cancelled.is_set))
                    if playback.cancelled.is_set():
                        break
                    if not pcm:
                        raise RuntimeError("Voice produced no audio")
                    track = None
                    if self.aligner:
                        try:
                            track = self.aligner.track(phrase, pcm, self.voice.rate)
                        except Exception as exc:
                            self.service.device_status(f"Lip sync unavailable for this phrase: {exc}")
                    with self.cv:
                        self.cv.wait_for(lambda: playback.cancelled.is_set() or
                                         (not self.hearing and not self.decoding and not self.segments))
                    playback.submit(pcm, track)
                playback.finish()
                interrupted = playback.cancelled.is_set()
                self.service.playback_result(caption_id, "interrupted" if interrupted else "delivered")
                self.service.device_status("Playback interrupted." if interrupted else "Playback completed.")
            except Exception as exc:
                interrupted = playback.cancelled.is_set()
                self.service.playback_result(caption_id, "interrupted" if interrupted else "failed")
                self.service.device_status("Playback interrupted." if interrupted else f"Playback failed: {exc}")
            finally:
                try:
                    playback.close()
                except Exception as exc:
                    self.service.device_status(f"Could not close speaker stream: {exc}")
                finally:
                    with self.cv:
                        if playback.audible_until:
                            self.quiet_until = playback.audible_until + 0.4
                        self.output = None

    def __exit__(self, *exc):
        with self.cv:
            self.done = True
            self.cv.notify_all()
            if self.output:
                self.output.cancelled.set()
            if self.input:
                self.input.kill()
        for thread in self.threads:
            thread.join()
