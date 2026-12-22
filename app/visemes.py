"""Align synthesized English speech to Miranda's retained Blender shape keys."""
from math import gcd
from pathlib import Path
import re

import numpy as np

# The acoustic model reports ARPAbet phones in 10 ms frames.
GROUPS = {
    'vis_aa': 'AA AE AH AX HH', 'vis_E': 'EH', 'vis_I': 'IH IY Y',
    'vis_O': 'AO', 'vis_U': 'UH UW W', 'vis_RR': 'R ER',
    'vis_nn': 'N L', 'vis_SS': 'S Z', 'vis_CH': 'CH JH SH ZH',
    'vis_kk': 'K G NG', 'vis_DD': 'D T', 'vis_TH': 'TH DH',
    'vis_FF': 'F V', 'vis_PP': 'P B M', 'vis_sil': 'SIL',
}
NAMES = tuple(GROUPS)
PHONES = {phone: (NAMES.index(name),) for name, phones in GROUPS.items() for phone in phones.split()}
for phone, shapes in {'AW': ('aa', 'U'), 'AY': ('aa', 'I'), 'EY': ('E', 'I'),
                      'OW': ('O', 'U'), 'OY': ('O', 'I')}.items():
    PHONES[phone] = tuple(NAMES.index('vis_'+shape) for shape in shapes)


def blend_track(segments, frames):
    """Crossfade phone boundaries over 40 ms while retaining short closures."""
    from scipy.ndimage import convolve1d

    silence = NAMES.index('vis_sil')
    shapes = np.full(frames, silence)
    for phone, start, stop in segments:
        targets = PHONES.get(phone, (silence,))
        middle = start + (stop-start)*2//3
        shapes[start:middle] = targets[0]
        shapes[middle:stop] = targets[-1]
    weights = np.eye(len(NAMES), dtype=np.float32)[shapes]
    return convolve1d(weights, [1/9, 2/9, 3/9, 2/9, 1/9], axis=0, mode='nearest')


class Aligner:
    def __init__(self):
        from pocketsphinx import Decoder, get_model_path

        self.decoder = Decoder(lm=None, loglevel='FATAL')
        phones = Path(get_model_path())/'en-us/en-us-phone.lm.bin'
        self.decoder.add_allphone_file('phones', str(phones))

    def track(self, text, pcm, rate):
        from scipy.signal import resample_poly

        samples = np.frombuffer(pcm, dtype='<i2')
        divisor = gcd(16000, rate)
        signal = resample_poly(samples.astype(np.float32), 16000//divisor, rate//divisor)
        data = signal.round().clip(-32768, 32767).astype('<i2').tobytes()
        decoder = self.decoder

        def decode():
            decoder.start_utt()
            try:
                decoder.process_raw(data, full_utt=True)
            finally:
                decoder.end_utt()

        frames = max(1, (len(signal)+159)//160)
        if len(signal) < 400 or np.max(np.abs(signal)) < 8:
            return blend_track([], frames)
        words = ' '.join(re.findall(r"[\w]+(?:'[\w]+)*", text.lower().replace('’', "'")))
        try:
            decoder.set_align_text(words)
            decode()
            decoder.set_alignment()
            decode()
            segments = [(phone.name, phone.start, phone.start+phone.duration)
                        for word in decoder.get_alignment() for phone in word]
        except RuntimeError:
            # Names, numbers and code tokens can be outside the pronunciation dictionary.
            decoder.activate_search('phones')
            decode()
            segments = [(s.word, s.start_frame, s.end_frame+1) for s in decoder.seg() or ()]
        return blend_track(segments, frames)


class Face:
    def __init__(self, graph, drawable):
        self.instances = []
        for i in range(graph.morph_count(drawable)):
            morph = graph.morph(drawable, i)
            targets = [(j, NAMES.index(name)) for j, name in enumerate(morph.names) if name in NAMES]
            if targets:
                self.instances.append((morph, targets, morph.weights))
        self.at_rest = True

    def apply(self, speech):
        if speech is None and self.at_rest:
            return
        for morph, targets, rest in self.instances:
            weights = morph.weights
            for mesh_index, speech_index in targets:
                weights[mesh_index] = rest[mesh_index] if speech is None else float(speech[speech_index])
            morph.weights = weights
        self.at_rest = speech is None
