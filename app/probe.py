"""Exercise real local speech and vision models using only in-memory test inputs."""
import time
import numpy as np
from .audio import BLOCK, SpeechDetector, Utterance


def run(service_type, port, alias, recognizer, voice):
    prompt = "What color is the image?"
    if voice and recognizer:
        pcm = np.frombuffer(b"".join(voice.samples(prompt)),dtype="<i2")
        # Resample the synthesized mono speech to the microphone contract.
        pcm16 = np.interp(np.arange(0,len(pcm),voice.rate/16000),np.arange(len(pcm)),pcm).astype("<i2")
        detector = SpeechDetector()
        gate = Utterance()
        # Feed the same 32 ms windows that the microphone delivers. Start with
        # room noise above the old amplitude threshold, then speech and silence.
        noise = np.random.default_rng(7).normal(0, 850, 80*BLOCK).astype("<i2")
        samples = np.concatenate((noise, pcm16, np.zeros(32*BLOCK, dtype="<i2")))
        heard = []
        for start in range(0, len(samples)-BLOCK+1, BLOCK):
            block = samples[start:start+BLOCK].tobytes()
            started, utterance = gate.feed(block, detector.voiced(block, bool(gate.blocks)))
            if started and start < len(noise):
                raise RuntimeError("Synthetic room noise interrupted the probe")
            if utterance:
                heard.append(recognizer.text(utterance))
        prompt = " ".join(heard)
        if "color" not in prompt.lower() and "colour" not in prompt.lower():
            raise RuntimeError(f"Speech round trip failed: {prompt!r}")
        print(f"{voice.name} → Whisper: {prompt}", flush=True)
    for name, pixel in (("red",bytes([255,0,0])),("blue",bytes([0,0,255]))):
        service = service_type("", "probe", port, alias, internet=False)
        try:
            start = time.monotonic()
            service.listening(True)
            service.submit_frame(pixel*(320*180))
            service.submit_transcript(prompt)
            deadline = time.monotonic()+90
            while time.monotonic() < deadline:
                packet = service.poll()
                if packet["error"]:
                    raise RuntimeError(packet["error"])
                errors = [e[3] for e in packet["events"] if e[2]=="model"]
                if errors:
                    raise RuntimeError(errors[-1])
                replies = [e[3] for e in packet["events"] if e[2]=="speech"]
                if replies:
                    if name not in replies[0].lower():
                        raise RuntimeError(f"Expected {name}, received {replies[0]!r}")
                    if voice and not any(voice.samples(replies[0])):
                        raise RuntimeError("Empty synthesized reply")
                    print(f"{name} frame → {replies[0]} ({time.monotonic()-start:.2f} s including synthesis)", flush=True)
                    break
                time.sleep(0.05)
            else:
                raise RuntimeError(f"Timed out waiting for {name} probe")
        finally:
            service.stop()
