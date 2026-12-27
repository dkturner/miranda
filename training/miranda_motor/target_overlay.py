"""Draw the marker clip in the preview camera, over the rendered character."""
import struct

import numpy as np


def connections(names):
    # The shoulder midpoint joins the spine to the shoulder line. It isn't
    # a scored marker, so only the original points get joint dots.
    chest = len(names)
    shoulders = [names.index("shoulder" + side) for side in (".L", ".R")]
    pelvis = names.index("pelvis")
    edges = [(pelvis, chest), (chest, names.index("nose")), tuple(shoulders)]
    for side in (".L", ".R"):
        shoulder, elbow, hand, thumb, finger, knee, foot, heel, toe = (
            names.index(name + side) for name in
            ("shoulder", "elbow", "hand", "thumb_tip", "finger_tip", "knee", "foot", "heel", "forefoot")
        )
        edges.extend(((shoulder, elbow), (elbow, hand), (hand, thumb), (hand, finger),
                      (pelvis, knee), (knee, foot), (foot, heel), (foot, toe)))
    return shoulders, np.asarray(edges)


# Each segment is a screen-space quad. Zero-length segments are joint dots.
VERTEX = """#version 450
layout(std430, set=0, binding=0) readonly buffer Lines { vec4 endpoints[]; };
layout(push_constant) uniform Layout { vec2 size; float scale; int bones; } hud;
layout(location=0) out vec2 local;
layout(location=1) flat out vec2 shape;
const vec2 corners[6] = vec2[](vec2(0,-1), vec2(1,-1), vec2(1,1),
                               vec2(0,-1), vec2(1,1), vec2(0,1));
void main() {
    int i = gl_VertexIndex / 6;
    vec4 line = endpoints[i];
    vec2 delta = line.zw - line.xy;
    float len = length(delta);
    vec2 axis = len > 0.001 ? delta / len : vec2(1, 0);
    float radius = (i < hud.bones ? 2.2 : 4.8) * hud.scale;
    vec2 corner = corners[gl_VertexIndex % 6];
    local = vec2(corner.x * len, 0) + vec2(2*corner.x-1, corner.y) * (radius + 1);
    shape = vec2(len, radius);
    vec2 pixel = line.xy + mat2(axis, vec2(-axis.y, axis.x)) * local;
    gl_Position = vec4(2 * pixel / hud.size - 1, 0, 1);
}
"""

FRAGMENT = """#version 450
layout(location=0) in vec2 local;
layout(location=1) flat in vec2 shape;
layout(location=0) out vec4 color;
void main() {
    float d = length(local - vec2(clamp(local.x, 0, shape.x), 0)) - shape.y;
    vec3 ink = shape.x == 0 ? vec3(1, .72, .12) : vec3(.06, .94, 1);
    color = vec4(mix(ink, vec3(.005, .026, .044), smoothstep(-1.6, -.6, d)),
                 1 - smoothstep(-.5, .5, d));
}
"""


class TargetOverlay:
    def __init__(self, device, subpass, names):
        self.shoulders, self.edges = connections(names)
        self.render_pass = subpass.render_pass()
        descriptors = device.add_descriptor_set()
        self.binding = descriptors.add_per_frame_data(16 * (len(self.edges) + len(names)))
        self.descriptors = descriptors.create()
        builder = device.add_pipeline()
        builder.vertex_shader(VERTEX)
        builder.fragment_shader(FRAGMENT)
        builder.add_descriptor_set(self.descriptors)
        builder.add_push_constants(16)
        builder.depth_test(False)
        builder.depth_write(False)
        builder.backface_cull(False)
        builder.color_blend()
        self.pipeline = builder.attach(subpass)

    def draw(self, frame, graph, positions):
        size = frame.render_target_size(self.render_pass)
        w, h = size.width, size.height
        if not w or not h:
            return
        chest = positions[self.shoulders].mean(axis=0)
        points = np.vstack((positions, chest))
        # Hotfish exposes both matrices as columns. Project row vectors
        # after prepare_projection so resizing and camera changes match.
        clip = np.column_stack((points, np.ones(len(points)))) @ graph.view() @ graph.projection()
        visible = (clip[:, 3] > 0) & (clip[:, 2] >= 0)
        pixels = (clip[:, :2] / np.where(visible, clip[:, 3], 1)[:, None] + 1) * (w/2, h/2)
        bones = pixels[self.edges[visible[self.edges].all(axis=1)]].reshape(-1, 4)
        dots = pixels[:-1][visible[:-1]]
        lines = np.vstack((bones, np.tile(dots, (1, 2)))).astype(np.float32)
        if not len(lines):
            return
        frame.set_per_frame_data(self.descriptors, self.binding, lines.tobytes())
        frame.pipeline(self.pipeline)
        frame.descriptor_set(0, self.descriptors)
        frame.push_constants(struct.pack("=3fi", w, h, max(.8, min(w/1024, h/768)), len(bones)))
        frame.draw_vertices(6 * len(lines))
