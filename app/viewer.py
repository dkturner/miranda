import struct
import time
from pathlib import Path

from hotfish import direct, pyscene

from .camera import Capture
from .overlay import Overlay

MIRANDA = Path(__file__).resolve().parent / "assets" / "miranda.blend"

# A transparent overlay rendered after Hotfish's scene color transform. One GPU
# storage region per in-flight frame lets capture update without racing a draw.
VERTEX = """#version 450
layout(location=0) out vec2 uv;
void main() {
    vec2 p = vec2((gl_VertexIndex << 1) & 2, gl_VertexIndex & 2);
    uv = p;
    gl_Position = vec4(p*2.0-1.0, 0, 1);
}
"""
FRAGMENT = """#version 450
layout(location=0) in vec2 uv;
layout(location=0) out vec4 color;
layout(std430,set=0,binding=0) readonly buffer Surface { uint pixels[]; };
layout(push_constant) uniform Layout { ivec2 size; } layoutData;
void main() {
    ivec2 xy = clamp(ivec2(uv*layoutData.size), ivec2(0), layoutData.size-1);
    vec4 rgba = unpackUnorm4x8(pixels[xy.y*layoutData.size.x + xy.x]);
    if (rgba.a == 0) discard;
    vec3 linear = mix(rgba.rgb/12.92, pow((rgba.rgb+0.055)/1.055, vec3(2.4)),
                      greaterThan(rgba.rgb, vec3(0.04045)));
    color = vec4(linear, rgba.a);
}
"""


class Surface:
    def __init__(self, window, subpass):
        descriptors = window.add_descriptor_set()
        self.binding = descriptors.add_per_frame_data(1600*1000*4)
        self.descriptors = descriptors.create()
        builder = window.add_pipeline()
        builder.vertex_shader(VERTEX)
        builder.fragment_shader(FRAGMENT)
        builder.add_descriptor_set(self.descriptors)
        builder.add_push_constants(8)
        builder.depth_test(False)
        builder.depth_write(False)
        builder.backface_cull(False)
        builder.color_blend()
        self.pipeline = builder.attach(subpass)
        self.cache_key = None
        self.uploaded = {}

    def draw(self, frame, overlay):
        size = frame.framebuffer_size()
        if not size.width or not size.height:
            return
        scale = min(1600/size.width, 1000/size.height, 1)
        width, height = max(1, round(scale*size.width)), max(1, round(scale*size.height))
        # Keep layout readable in a small window by scaling the logical canvas.
        if width < 720 or height < 420:
            scale = min(1600/width, 1000/height, max(720/width, 420/height))
            width, height = max(720, round(scale*width)), max(420, round(scale*height))
        key = (width, height, overlay.version)
        if key != self.cache_key:
            self.data = overlay.paint(width, height)
            self.cache_key = key
        slot = frame.frame_slot()
        if self.uploaded.get(slot) != key:
            frame.set_per_frame_data(self.descriptors, self.binding, self.data)
            self.uploaded[slot] = key
        frame.pipeline(self.pipeline)
        frame.descriptor_set(0, self.descriptors)
        frame.push_constants(struct.pack("=ii", width, height))
        frame.draw_vertices(3)


def run(service, device, frame_limit, audio):
    window = direct.Window(title="Thinkbot · Miranda", width=1180, height=720)
    try:
        scene = pyscene.Scene()
        avatar = scene.load_blender(MIRANDA)
        lights = scene.add_parallel()
        lights.add(scene.add_light("Key", direction=(-0.45, 1, -0.55),
                                   color=(1, 0.91, 0.82), intensity=3.1))
        lights.add(scene.add_light("Fill", direction=(0.8, 0.5, -0.1),
                                   color=(0.75, 0.89, 1), intensity=1.5))
        builder = scene.add_renderer()
        light_id = builder.add_drawable(lights)
        avatar_id = builder.add_drawable(avatar)
        render_pass = window.add_render_pass()
        graph = builder.create(window, render_pass)
        render_pass.get_subpass(0).clear_color((0.035, 0.057, 0.062, 1))
        surface = Surface(window, render_pass.get_subpass(render_pass.subpass_count()-1))
        model, lighting = graph.drawable(avatar_id), graph.drawable(light_id)
        rigs = [graph.rig(avatar_id, i) for i in range(graph.rig_count(avatar_id))]
        graph.camera((0.36, -2.10, 1.73), (0.36, 0, 1.58))
        overlay = Overlay("Camera" if device else "Simulated camera")
        count = 0
        with Capture(service, device) as capture, audio:
            while not window.should_close() and (frame_limit is None or count < frame_limit):
                started = time.monotonic()
                window.poll_events()
                for event in window.input_events():
                    key = event.data
                    if isinstance(key, direct.KeyEvent) and key.key == direct.Key.M and key.action == direct.KeyAction.PRESS:
                        audio.toggle_mute()
                packet = service.poll(overlay.event_id, overlay.frame_id)
                for caption_id, at, text in packet["playback"]:
                    if time.time()-at < 10:
                        audio.say(caption_id,text)
                overlay.update(packet, capture.error)
                with direct.DrawScope(window) as frame:
                    for rig in rigs:
                        rig.record(frame)
                    lighting.draw(frame)
                    model.draw(frame)
                    surface.draw(frame, overlay)
                count += 1
                time.sleep(max(0, 1/30-(time.monotonic()-started)))
    finally:
        window.wait_idle()
