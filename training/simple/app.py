from time import perf_counter

from hotfish.direct import Window, DrawScope
from hotfish.pyscene import OrbitControl
from .model import DT, SimpleWalker


def _stand(model: SimpleWalker) -> list[float]:
    """Hold the rest pose by shifting tension between opposing muscles."""
    activations = []
    for angle, _ in model.joint_state():
        bias = max(-0.5, min(0.5, -1.7 * angle))
        activations.extend((0.5 + bias, 0.5 - bias))
    return activations


def main():
    w = Window(title="miranda | simple model training")
    model = SimpleWalker(w)
    orbit = OrbitControl(model.renderer, 10)
    orbit.frame([0.0, 0.0, 0.0], 10)
    previous = perf_counter()
    remaining = 0.0
    while not w.should_close():
        w.poll_events()
        orbit.update()
        now = perf_counter()
        remaining += min(now - previous, 0.1)
        previous = now
        while remaining >= DT:
            model.step(_stand(model))
            remaining -= DT
        with DrawScope(w) as dc:
            model.draw(dc)
