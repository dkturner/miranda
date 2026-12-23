"""Compare the frozen 16-lane seed-713 probe against a zero-action standing run."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from hotfish import direct

from probe_stance import StanceTest, recover_bind
from .body import Body, Standing, DT, perturb_excitation, rotate
from .control import decision_target, voluntary_command


@torch.no_grad()
def verify(checkpoint, output):
    state = torch.load(checkpoint,map_location="cpu",weights_only=True)
    starts = list(state["selection_leans"]) + np.random.default_rng(713).uniform(-.035,.035,(4,2)).tolist()
    device = direct.Device()
    bind = recover_bind(state["layout"]["rig_geometry"])
    labs = [StanceTest(device,Body(bind),16,"brace"), Standing(device,Body(bind,braced=True),16)]
    results, short = [], []
    for env in labs:
        env.reset(starts*2)
        port = env.stance is not None
        zero = decision_target(env,torch.zeros(16,len(env.action_spec))) if port else env.base.expand_as(env.activation)
        rng = torch.Generator().manual_seed(713)
        tick = 0
        checks = [env.activation.clone(),env.tension.clone()]
        trace = []
        captured = []
        apply = env.apply_torque
        def capture(command,dt):
            if tick == 0:
                checks.extend((command.clone(), env.activation.clone(),env.tension.clone(),env.joint.clone(),
                               (env.stance.velocity if port else env.filtered).clone()))
            captured[:] = [command[7].clone()*env.max_torque]
            apply(command,dt)
        env.apply_torque = capture
        forces = env.forces
        def force_trace(u, dt):
            result = forces(u, dt)
            if tick == 0:
                checks.extend(x.clone() for x in result[3:])  # active pull, passive pull and raw torque
            return result
        env.forces = force_trace
        feedback = env.feedback_excitation
        def feedback_trace(u):
            value = feedback(u)
            if tick==0: checks.append(value.clone())
            return value
        env.feedback_excitation = feedback_trace
        alive = torch.ones(16,dtype=torch.bool)
        credits = torch.zeros(16,dtype=torch.long)
        heights,axes = [],[]
        for tick in range(480):
            u = voluntary_command(env,zero) if port else zero
            u = torch.cat((u[:8],perturb_excitation(u[8:],1.,rng)))
            _,fall = env.step(u)
            if tick==0: checks.append(env.joint.clone())
            alive &= env.valid & ~fall
            credits += alive
            if tick>=360:
                heights.append(env.poses[:4,0,2].clone())
                axes.append(rotate(env.poses[:4,env.body.torso,3:],env.z_axis))
            if alive[7] or not trace or trace[-1]["alive"]:
                feet = env.previous_feet[7,:,:2]
                loads = env.support_load[7].sum(1)
                com = env.previous_com[7,:2]
                ref = env.stance.station if port else env.constant([0.,env.ref_y])
                offset = com-ref
                root = env.up[7]
                trace.append(dict(tick=tick+1,alive=bool(alive[7]),lost_station=bool(offset.norm()>.20),
                    com_station_m=offset.tolist(),com_loaded_feet_m=(com-(feet*loads[:,None]).sum(0)/loads.sum()).tolist() if loads.sum()>0 else None,
                    feet_xy_m=feet.tolist(),foot_speed_m_s=env.foot_velocity[7,:,:2].norm(dim=1).tolist(),
                    loads_N=loads.tolist(),pitch_roll_rad=[float(torch.atan2(-root[0],root[2])),float(torch.atan2(root[1],root[2]))],
                    rate_rad_s=env.joint[7,:,1].tolist(),applied_Nm=captured[0].tolist()))
        short.append(checks)
        results.append(dict(credited_seconds=(credits.double()*DT).tolist(),regression=trace,
                            settled_height=float(torch.cat(heights).median()),settled_axis=torch.cat(axes).median(0).values.tolist()))
    diffs=[float((a-b).abs().max()) for a,b in zip(*short,strict=True)]
    output.write_text(json.dumps(dict(starts=starts,first_tick_max_errors=diffs,probe=results[0],port=results[1]),allow_nan=False))
    print("first-tick errors",diffs,"seconds",[r["credited_seconds"] for r in results],
          "settled",results[0]["settled_height"],results[0]["settled_axis"],flush=True)
    if max(diffs)>1e-5 or min(results[1]["credited_seconds"][:4])<8:
        raise AssertionError("Short tensor parity or saved-start regression failed")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--checkpoint",type=Path,default=Path("training/runs/ppo-v3/cohort.pt"))
    args=parser.parse_args()
    verify(args.checkpoint,args.output)
