"""Render and verify a fixed-tick replay from a posture cohort checkpoint."""
import argparse
from pathlib import Path

import numpy as np
import torch
from hotfish import direct, tensor
from PIL import Image

from .body import Body, DT, TARGETS, perturb_excitation
from .learn import EVALUATION_LEANS, EVALUATION_NOISE_SEED, training_device, validate_cohort
from .ppo import Policy
from .settings import PPOSettings
from .preview import posture_scene


@torch.no_grad()
def replay(path, task, output, ticks):
    device = direct.Device(graphics=True)
    size = 384
    target = device.allocate_image(size, size, format=direct.ImageFormat.RGBA_FLOAT32)
    subpass = device.add_render_pass(target).add_subpass()
    graph, lights, floor, avatar, rigs, skin = posture_scene(device, subpass)
    graph.camera((1.75, -4., 1.65), (0., 0., 1.07))
    pixels = tensor.Tensor(device, (size, size, 4), host_visible=True)
    place = training_device(device, "auto")
    state = torch.load(path, weights_only=True, map_location="cpu")
    # Reproduce archived trajectories with their original physical knee stops and solver rate.
    stage1 = "knee_joint_settings" not in state.get("layout", {})
    layout = state["layout"]
    body = Body(skin.bind, stage1_replay=stage1, spatial=layout.get("rig") == "balance-v2",
                legacy_spine="shared_spine_pivot" not in layout)
    env = TARGETS[task](device, body, 1, place)
    if layout["rewards"] == {"standing": 1, "crouch": 1}:
        env.reward_version = 1
    config = PPOSettings(**state["ppo_settings"]) if "ppo_settings" in state else None
    policy = Policy(env, config).to(place).eval()
    validate_cohort(state, policy, path)
    policy.actor.load_state_dict(state["best"])
    noise = state["champion_eval"]["noise_percent"]
    frames, traces, falls = [], [], []
    for take in range(2):
        env.reset(EVALUATION_LEANS[0])
        generator = torch.Generator(device=place).manual_seed(EVALUATION_NOISE_SEED)
        trace, first_fall = [], None
        for tick in range(ticks):
            if tick % policy.layout["policy_interval"] == 0:
                action = policy.actor(env.observe()).sigmoid()
            _, fell = env.step(perturb_excitation(action, noise, generator))
            if not env.valid.item():
                raise ArithmeticError(f"Invalid replay state at tick {tick+1}")
            if fell.item() and first_fall is None:
                first_fall = tick+1
            trace.append(torch.cat((env.poses.flatten(), env.joint.flatten(), env.activation.flatten())))
            if take == 0 and tick % 3 == 0:
                matrix = skin.drive(env.body, env.poses[0].cpu().numpy(), rigs)
                frame = device.draw_context()
                for rig in rigs:
                    rig.record(frame)
                graph.prepare_projection(frame)
                lights.draw(frame)
                floor.draw(frame)
                avatar.draw(frame, matrix)
                tensor.copy_from_image(frame, target, pixels.view)
                frame.submit().wait()
                rgba = np.frombuffer(pixels.view.buffer.get_data(), np.float32).reshape(size, size, 4)
                linear = np.clip(rgba[:, :, :3], 0., 1.)
                srgb = np.where(linear <= .0031308, 12.92*linear, 1.055*linear**(1/2.4)-.055)
                frames.append(Image.fromarray(np.uint8(255*srgb)))
        traces.append(torch.stack(trace))
        falls.append(first_fall)
    error = (traces[0]-traces[1]).abs().max().item()
    torch.testing.assert_close(traces[0], traces[1], atol=1e-5, rtol=0)
    if falls[0] != falls[1]:
        raise ValueError("Replay fall ticks differ")
    frames[0].save(output, save_all=True, append_images=frames[1:], duration=round(3000*DT), loop=0)
    print(f"{task}: seed {EVALUATION_NOISE_SEED}, champion #{state['champion_id']}, "
          f"{ticks} ticks, first fall {falls[0]}, maximum repeat error {error:g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--task", choices=TARGETS, default="crouch")
    parser.add_argument("--ticks", type=int, default=90)
    args = parser.parse_args()
    if args.ticks < 1:
        parser.error("--ticks must be positive")
    replay(args.checkpoint, args.task, args.output, args.ticks)
