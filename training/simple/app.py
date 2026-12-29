"""Replay the muscle-driven trot and chart the last stride."""

from collections import deque
from pathlib import Path
from time import perf_counter

import numpy as np
from hotfish import canvas
from hotfish.direct import Window, DrawScope
from hotfish.pyscene import OrbitControl

from .ik import solve_gait
from .model import DT, SimpleWalker, _FLOOR


class History:
    def __init__(self, ticks):
        self.samples = deque(maxlen=ticks)

    def bindings(self):
        ticks = len(self.samples)
        # Shared axis bounds keep all eight pairs comparable during playback.
        charts = []
        for i, leg in enumerate(("Front left", "Front right", "Back left", "Back right")):
            for j, joint in enumerate(("hip", "knee")):
                index = 4*i + 2*j
                points = [
                    dict(time=n*DT, positive=float(a[index]), negative=float(a[index+1]), limit=n%2)
                    for n, (a, _) in enumerate(self.samples)
                ]
                charts.append(dict(x=12+220*j, y=73+130*i, label=f"{leg}  ·  {joint}", points=points))
        costs = [dict(time=n*DT, cost=cost, zero=0.) for n, (_, cost) in enumerate(self.samples)]
        energy = sum(cost for _, cost in self.samples)
        return dict(charts=charts, costs=costs, duration=f"Last {ticks*DT:.2f} s",
                    energy=f"{energy:.1f} J  ·  {ticks*DT:.2f} s")


def main():
    gait = solve_gait()
    ticks = len(gait.activations)
    history = History(ticks)
    w = Window(title="miranda | diagonal trot", width=1280, height=800)
    render_pass = w.add_render_pass()
    scene = render_pass.add_subpass()
    scene.clear_color([0.036, 0.055, 0.08, 1.0])
    walker = SimpleWalker(w, scene)
    document = canvas.Canvas.load(Path(__file__).with_name("gait.xml"))
    scene_end = render_pass.get_subpass(render_pass.subpass_count() - 1)
    ui = canvas.CanvasRenderer(document, w, scene_end, render_pass.add_subpass(), render_pass.add_subpass())

    graph = walker.renderer
    eye = [5.4, -3.2, 1.8]
    graph.camera(eye, [0., 0., 0.])
    orbit = OrbitControl(graph, float(np.linalg.norm(eye)))
    local_view = graph.view()
    gait.start(walker.world)
    tick = 0
    previous = perf_counter()
    remaining = DT
    try:
        while not w.should_close():
            w.poll_events()
            now = perf_counter()
            remaining += min(now - previous, 0.1)
            previous = now
            while remaining >= DT:
                if tick % ticks == 0 and tick:
                    x, y, z = walker.torso_position
                    if abs(y) > _FLOOR.size[1]/2 - 3 or abs(x) > _FLOOR.size[0]/2 - 1 or z < -.65:
                        gait.start(walker.world)
                        history.samples.clear()
                inputs = gait.controlled_activations(tick, walker.world)
                walker.step(inputs.tolist())
                history.samples.append((inputs, walker.energy_j))
                tick += 1
                remaining -= DT

            # Orbit about the moving walker and leave room for the charts.
            graph.camera(local_view)
            orbit.update()
            local_view = graph.view()
            view = np.array(local_view)
            focus = np.array(walker.torso_position)
            focus[2] = -.4
            view[3, :3] -= focus @ view[:3, :3]
            view[3, 0] += 1.45
            graph.camera(view.tolist())
            with DrawScope(w) as dc:
                ui.update(dc, history.bindings())
                walker.draw(dc)
                ui.draw(dc)
    finally:
        w.wait_idle()


if __name__ == "__main__":
    main()
