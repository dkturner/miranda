import struct
import subprocess
import time
from pathlib import Path

from hotfish import direct, pyscene

from .camera import Capture
from .monitor import Monitor
from .overlay import Overlay
from .posture import ChairMotion, DESK
from .visemes import Face

MIRANDA = Path(__file__).resolve().parent / "assets" / "miranda.blend"

# Blit a PIL surface to a render pass. Each in-flight frame owns its upload region.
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
layout(push_constant) uniform Layout { ivec2 size; ivec2 canvas; } layoutData;
void main() {
    ivec2 xy = ivec2(uv * layoutData.canvas);
    if (any(greaterThanEqual(xy, layoutData.size))) discard;
    vec4 rgba = unpackUnorm4x8(pixels[xy.y*layoutData.size.x + xy.x]);
    if (rgba.a == 0) discard;
    vec3 linear = mix(rgba.rgb/12.92, pow((rgba.rgb+0.055)/1.055, vec3(2.4)),
                      greaterThan(rgba.rgb, vec3(0.04045)));
    color = vec4(linear, rgba.a);
}
"""


class Surface:
    def __init__(self, window, subpass, fixed_size=None, *, overlay_size=None):
        self.fixed_size = overlay_size or fixed_size
        self.native_overlay = overlay_size is not None
        self.canvas_extent = None
        w, h = self.fixed_size or (1600, 1000)
        descriptors = window.add_descriptor_set()
        self.binding = descriptors.add_per_frame_data(w*h*4)
        self.descriptors = descriptors.create()
        builder = window.add_pipeline()
        builder.vertex_shader(VERTEX)
        builder.fragment_shader(FRAGMENT)
        builder.add_descriptor_set(self.descriptors)
        builder.add_push_constants(16)
        builder.depth_test(False)
        builder.depth_write(False)
        builder.backface_cull(False)
        builder.color_blend()
        self.pipeline = builder.attach(subpass)
        self.cache_key = None
        self.uploaded = {}

    @staticmethod
    def canvas_size(size):
        scale = min(1600/size.width, 1000/size.height, 1)
        width, height = max(1, round(scale*size.width)), max(1, round(scale*size.height))
        # Keep layout readable in a small window by scaling the logical canvas.
        if width < 720 or height < 420:
            scale = min(1600/width, 1000/height, max(720/width, 420/height))
            width, height = max(720, round(scale*width)), max(420, round(scale*height))
        return width, height

    def draw(self, frame, content):
        size = frame.framebuffer_size()
        if not size.width or not size.height:
            return
        width, height = self.fixed_size or self.canvas_size(size)
        self.canvas_extent = (width, height)
        if self.native_overlay:
            # One HUD texel per framebuffer pixel. Shrink only if the controls cannot fit.
            scale = max(1., width/size.width, height/size.height)
            self.canvas_extent = round(size.width*scale), round(size.height*scale)
        key = (width, height, content.version)
        if key != self.cache_key:
            self.data = content.paint(width, height)
            self.cache_key = key
        slot = frame.frame_slot()
        if self.uploaded.get(slot) != key:
            frame.set_per_frame_data(self.descriptors, self.binding, self.data)
            self.uploaded[slot] = key
        frame.pipeline(self.pipeline)
        frame.descriptor_set(0, self.descriptors)
        frame.push_constants(struct.pack("=4i", width, height, *self.canvas_extent))
        frame.draw_vertices(3)


def run(service, device, frame_limit, audio, files_dir):
    window = direct.Window(title="Miranda", width=1180, height=720)
    try:
        scene = pyscene.Scene()
        avatar = scene.load_blender(MIRANDA, morph_mode=pyscene.MorphMode.RETAIN)
        station = scene.load_blender(MIRANDA.with_name("desktop.blend"))
        monitor = Monitor()
        image = window.allocate_image(*monitor.size)
        screen_pass = window.add_render_pass(image)
        screen = Surface(window, screen_pass.add_subpass(), monitor.size)
        shader = pyscene.ShaderGraph()
        shader.fragment(shader.texture("document"))
        material = scene.add_technique(shader).create_material()
        material.bind_texture("document", image)
        station["Monitor_Screen"].set(material)
        lights = scene.add_parallel()
        lights.add(scene.add_light("Key", direction=(-0.45, 1, -0.55),
                                   color=(1, 0.91, 0.82), intensity=3.1))
        lights.add(scene.add_light("Fill", direction=(0.8, 0.5, -0.1),
                                   color=(0.75, 0.89, 1), intensity=1.5))
        builder = scene.add_renderer()
        light_id = builder.add_drawable(lights)
        avatar_id = builder.add_drawable(avatar)
        desk_id = builder.add_drawable(station["Desk"])
        chair_id = builder.add_drawable(station["Chair"])
        render_pass = window.add_render_pass()
        graph = builder.create(window, render_pass)
        render_pass.get_subpass(0).clear_color((0.035, 0.057, 0.062, 1))
        surface = Surface(window, render_pass.get_subpass(render_pass.subpass_count()-1))
        model, lighting = graph.drawable(avatar_id), graph.drawable(light_id)
        rigs = [graph.rig(avatar_id, i) for i in range(graph.rig_count(avatar_id))]
        face = Face(graph, avatar_id)
        motion = ChairMotion(rigs)
        desk, chair = graph.drawable(desk_id), graph.drawable(chair_id)
        graph.camera((.27, -3.16, 1.55), (.27, -.4, .82))
        last_tick = time.monotonic()
        overlay = Overlay("Camera" if device else "Simulated camera")
        count = 0
        files_pressed = False
        launcher = None
        with Capture(service, device) as capture, audio:
            while not window.should_close() and (frame_limit is None or count < frame_limit):
                started = time.monotonic()
                window.poll_events()
                if launcher is not None and launcher.poll() is not None:
                    if launcher.returncode:
                        overlay.files_error = "Could not open the shared folder"
                        overlay.version += 1
                    launcher = None
                win_size = window.window_size()
                if surface.cache_key and win_size.width and win_size.height:
                    width, height, _ = surface.cache_key
                    left, top, right, bottom = overlay.files_bounds(width, height)
                    for pointer in window.pointer_events():
                        x = pointer.position.x * width / win_size.width
                        y = pointer.position.y * height / win_size.height
                        inside = left <= x < right and top <= y < bottom
                        if pointer.type == direct.PointerEventType.PRESS:
                            files_pressed = inside
                        elif pointer.type == direct.PointerEventType.RELEASE:
                            if files_pressed and inside and launcher is None:
                                try:
                                    launcher = subprocess.Popen(["xdg-open", str(files_dir)])
                                    overlay.files_error = ""
                                except OSError:
                                    overlay.files_error = "Could not open the shared folder"
                                overlay.version += 1
                            files_pressed = False
                        elif pointer.type == direct.PointerEventType.CANCEL:
                            files_pressed = False
                for event in window.input_events():
                    key = event.data
                    if isinstance(key, direct.KeyEvent) and key.action == direct.KeyAction.PRESS:
                        if key.key == direct.Key.M:
                            audio.toggle_mute()
                        elif key.key == direct.Key.PAGE_UP:
                            overlay.scroll_activity(-1)
                        elif key.key == direct.Key.PAGE_DOWN:
                            overlay.scroll_activity(1)
                        elif key.key == direct.Key.END:
                            overlay.scroll_activity(None)
                packet = service.poll(overlay.event_id, overlay.frame_id)
                for caption_id, at, text in packet["playback"]:
                    audio.say(caption_id, text, at)
                overlay.update(packet, capture.error)
                avatar_matrix, chair_matrix = motion.update(packet["posture"], started-last_tick)
                last_tick = started
                monitor.update(packet["display"], started)
                with direct.DrawScope(window) as frame:
                    # Miranda's skinned face applies retained morphs in rig.record.
                    face.apply(audio.mouth_weights())
                    for rig in rigs:
                        rig.record(frame)
                    screen.draw(frame, monitor)
                    size = frame.framebuffer_size()
                    panel = min(370, max(235, size.width*.32))
                    graph.prepare_projection(frame, (-panel/max(size.width, 1), 0))
                    lighting.draw(frame)
                    desk.draw(frame, DESK.T.tolist())
                    chair.draw(frame, chair_matrix)
                    model.draw(frame, avatar_matrix)
                    surface.draw(frame, overlay)
                count += 1
                time.sleep(max(0, 1/30-(time.monotonic()-started)))
    finally:
        window.wait_idle()
