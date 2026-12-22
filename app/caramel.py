"""Offline Caramel-2 synthesis using the pinned PyTorch port of the original weights."""
import gc
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import re

import numpy as np

from . import BUILD

DIRECTORY = BUILD / "caramel-2"
FEMALE = "caramel-2-female"
MALE = "caramel-2-male"
RUNTIME_SHA256 = "9ce2dec0b8529d119fb0bf414ddcd2e22b714fff3e4948871a248c25f8b9566b"


def phrases(words):
    # Bound latency and vocoder working memory while keeping sentence prosody.
    for sentence in re.split(r"(?<=[.!?])\s+", words.strip()):
        phrase = ""
        for word in sentence.split():
            if phrase and len(phrase) + len(word) >= 140:
                yield phrase
                phrase = ""
            phrase = f"{phrase} {word}".strip()
        if phrase:
            yield phrase


class CaramelVoice:
    rate = 48000

    def __init__(self, preset=FEMALE):
        if preset not in (FEMALE, MALE):
            raise ValueError(f"Unknown Caramel-2 voice {preset!r}. Choose {FEMALE} or {MALE}.")
        path = DIRECTORY / "generate_caramel2.py"
        files = ("config.json", "tokenizer.json", "model.safetensors", "vocoder.safetensors", "voices.safetensors")
        if not path.is_file() or any(not (DIRECTORY / name).is_file() for name in files):
            raise ValueError("Caramel-2 is missing. Run python tools/prepare_models.py.")
        source = path.read_bytes()
        if sha256(source).hexdigest() != RUNTIME_SHA256:
            raise ValueError("Caramel-2 runtime checksum mismatch")
        spec = spec_from_file_location("miranda_caramel_runtime", path)
        runtime = module_from_spec(spec)
        exec(compile(source, str(path), "exec"), runtime.__dict__)
        # The upstream CLI prints every patch. Keep progress out of the activity stream.
        runtime.print = lambda *args, **kwargs: None
        self.runtime = runtime
        self.name = preset
        torch = runtime.torch
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.on_cpu_fallback = None
        self.engine = None
        try:
            self._load_engine()
        except torch.cuda.OutOfMemoryError:
            if self.device.type != "cuda":
                raise
        else:
            return
        # Leave the exception handler before freeing the engine. Its traceback
        # can still own weights or intermediate tensors from the failed call.
        self._switch_to_cpu()
        self._load_engine()

    def _load_engine(self):
        if self.device.type == "cpu":
            torch = self.runtime.torch
            torch.set_num_threads(min(6, torch.get_num_threads()))
        self.engine = self.runtime.CaramelEngine(DIRECTORY, self.device)

    def _switch_to_cpu(self):
        self.engine = None
        self.device = self.runtime.torch.device("cpu")
        gc.collect()
        self.runtime.torch.cuda.empty_cache()
        if self.on_cpu_fallback:
            self.on_cpu_fallback("GPU memory is full. Retrying speech on CPU.")

    def _render(self, phrase, check):
        if self.engine is None:
            self._load_engine()
        with self.runtime.torch.inference_mode(), self.engine.model.stop_head.register_forward_hook(check):
            candidates = self.engine.generate_patches(
                phrase, self.name, seed=697, steps=16, style="normal",
                schedule="cosine125_180", best_of=1,
            )
            check()
            return self.engine.vocoder.decode(candidates[0][0])

    def samples(self, words, cancelled=lambda: False):
        class Cancelled(Exception):
            pass

        def check(*_):
            if cancelled():
                raise Cancelled

        for phrase in phrases(words):
            try:
                while not cancelled():
                    try:
                        waveform = self._render(phrase, check)
                        break
                    except self.runtime.torch.cuda.OutOfMemoryError:
                        if self.device.type != "cuda":
                            raise
                    self._switch_to_cpu()
                else:
                    return
            except Cancelled:
                return
            if cancelled():
                return
            audio = self.runtime.master_audio(waveform)
            if audio.size == 0 or not np.isfinite(audio).all():
                raise RuntimeError("Caramel-2 produced invalid audio")
            pcm = np.rint(np.clip(audio, -1, 1) * 32767).astype("<i2")
            for start in range(0, len(pcm), 2048):
                if cancelled():
                    return
                yield pcm[start:start + 2048].tobytes()
