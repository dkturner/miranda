"""Gather Hotfish physics feedback for one Vulkan-to-CUDA handoff."""
from math import prod

import torch
from hotfish import tensor


def cuda_snapshot(storage, place):
    stream = torch.cuda.current_stream(place)
    with storage.external_access(stream=stream.cuda_stream) as shared:
        # The solver can overwrite this allocation after CUDA releases it.
        return torch.from_dlpack(shared).clone()


class PackedFeedback:
    def __init__(self, device, world, place):
        self.device, self.place = device, place
        self.resources = device.add_resource_group()
        self.sources = [world.pose_tensor.view, world.joint_tensor.view, world.contact_force_tensor.view]
        self.shapes = [tuple(view.shape) for view in self.sources]
        self.sizes = [prod(shape) for shape in self.shapes]

        names = ("poses", "joints", "contact_forces")
        inputs = [tensor.input(name, shape) for name, shape in zip(names, self.shapes, strict=True)]
        flat_inputs = [expr.reshape((size,)) for expr, size in zip(inputs, self.sizes, strict=True)]
        self.program = tensor.compile(self.resources, inputs, [tensor.concat(flat_inputs)])
        self.output = tensor.Tensor(self.resources, (sum(self.sizes),), cuda_shared=True)

    def read(self):
        self.program.submit(self.device, self.sources, [self.output.view])
        flat = cuda_snapshot(self.output, self.place)
        return tuple(part.view(shape) for part, shape in zip(flat.split(self.sizes), self.shapes, strict=True))
