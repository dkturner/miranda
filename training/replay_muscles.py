"""Render and verify a fixed-tick replay from a posture cohort checkpoint."""
import argparse
from pathlib import Path

import numpy as np
import torch
from hotfish import direct, tensor
from PIL import Image

from .control import decision_target, voluntary_command
from .body import Body, DT, TARGETS, perturb_excitation
from .learn import DEFAULT_NOISE_PERCENT, EVALUATION_LEANS, EVALUATION_NOISE_SEED, training_device, validate_cohort
from .ppo import Policy
from .settings import PPOSettings
from .preview import posture_scene
from .playback import interpolate_poses


@torch.no_grad()
def replay(path, task, output, ticks, *, zero=False, hard_case=False, learner=False, reference=None, compile_control=True):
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
                legacy_spine="shared_spine_pivot" not in layout, braced="impedance" in layout)
    if hard_case:
        if not body.braced:
            raise ValueError("The seed-713 hard-case replay requires an impedance checkpoint")
        archive = torch.load(reference,map_location="cpu",weights_only=True)
        starts = list(archive["selection_leans"]) + np.random.default_rng(713).uniform(-.035,.035,(4,2)).tolist()
        starts = starts*2
        place = torch.device("cpu")  # Frozen probe uses CPU Torch and Vulkan physics.
    else:
        starts = [EVALUATION_LEANS[0]]
    lane = 7 if hard_case else 0
    env = TARGETS[task](device, body, len(starts), place, compile_control=compile_control)
    if layout["rewards"] == {"standing": 1, "crouch": 1}:
        env.reward_version = 1
    config = PPOSettings(**state["ppo_settings"]) if "ppo_settings" in state else None
    policy = Policy(env, config).to(place).eval()
    validate_cohort(state, policy, path)
    if learner:
        policy.load_state_dict(state["members"][0]["policy"])
    else:
        policy.actor.load_state_dict(state["best"])
    noise = (state.get("champion_eval") or {}).get("noise_percent",state.get("noise_percent",DEFAULT_NOISE_PERCENT))
    frames, traces, falls = [], [], []
    # GIF timestamps use centiseconds. A 20 ms frame period is represented exactly.
    total_cs = round(ticks * DT * 100)
    frame_times = iter(range(0, total_cs, 2))
    next_cs = next(frame_times, None)
    durations = []
    for take in range(2):
        env.reset(starts)
        generator = torch.Generator(device=place).manual_seed(EVALUATION_NOISE_SEED)
        trace, first_fall = [], None
        previous_pose = env.poses[lane].cpu().numpy().copy()
        for tick in range(ticks):
            if tick % policy.layout["policy_interval"] == 0:
                raw = policy.actor(env.observe())
                action = decision_target(env,torch.zeros_like(raw) if zero else raw)
            u = voluntary_command(env,action)
            if hard_case:
                u = torch.cat((u[:8],perturb_excitation(u[8:],1.,generator)))
            else:
                u = perturb_excitation(u,noise,generator)
            _, fell = env.step(u)
            if not env.valid[lane].item():
                raise ArithmeticError(f"Invalid replay state at tick {tick+1}")
            if fell[lane].item() and first_fall is None:
                first_fall = tick+1
            trace.append(torch.cat((env.poses[lane].flatten(), env.joint[lane].flatten(), env.activation[lane].flatten())))
            if take != 0:
                continue
            current_pose = env.poses[lane].cpu().numpy().copy()
            while next_cs is not None and next_cs / 100 < (tick+1)*DT:
                fraction = next_cs / (100*DT) - tick
                matrix = skin.drive(body, interpolate_poses(previous_pose, current_pose, fraction), rigs)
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
                durations.append(min(2,total_cs-next_cs)*10)
                next_cs = next(frame_times, None)
            previous_pose = current_pose
        traces.append(torch.stack(trace))
        falls.append(first_fall)
    error = (traces[0]-traces[1]).abs().max().item()
    torch.testing.assert_close(traces[0], traces[1], atol=1e-5, rtol=0)
    if falls[0] != falls[1]:
        raise ValueError("Replay fall ticks differ")
    frames[0].save(output, save_all=True, append_images=frames[1:], duration=durations, loop=0)
    source = "zero modulation" if zero else (f"learner update {state['generation']}" if learner else f"champion #{state['champion_id']}")
    print(f"{task}: seed {EVALUATION_NOISE_SEED}, {source}, "
          f"{ticks} ticks, first fall {falls[0]}, maximum repeat error {error:g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--task", choices=TARGETS, default=None)
    parser.add_argument("--ticks", type=int, default=90)
    parser.add_argument("--zero-action",action="store_true",help="compare with all raw impedance commands zero")
    parser.add_argument("--learner",action="store_true",help="render the current learner, including an unpromoted candidate")
    parser.add_argument("--hard-case",action="store_true",help="render the fourth extra quiet start in the frozen 16-lane batch")
    parser.add_argument("--reference-checkpoint",type=Path,default=Path("training/runs/ppo-v3/cohort.pt"))
    parser.add_argument("--compile-control", action=argparse.BooleanOptionalAction, default=True,
                        help="compile CUDA control by default")
    args = parser.parse_args()
    if args.ticks < 1:
        parser.error("--ticks must be positive")
    layout = torch.load(args.checkpoint,weights_only=True,map_location="cpu")["layout"]
    if args.zero_action and "impedance" not in layout:
        parser.error("Zero modulation requires an impedance checkpoint")
    task = args.task or ("standing" if "impedance" in layout else "crouch")
    replay(args.checkpoint,task,args.output,args.ticks,zero=args.zero_action,hard_case=args.hard_case,
           learner=args.learner,reference=args.reference_checkpoint,compile_control=args.compile_control)
