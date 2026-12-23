"""Paired 30 s held-out tests for the brace, learner and action block ablations."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from hotfish import direct

from .body import Body, DT, Standing, perturb_excitation
from .control import BLOCKS, SIZES, Recovery, decision_target, voluntary_command
from .disturbance import push
from .learn import training_device, validate_cohort
from .ppo import Policy
from .rig import load_landmarks
from .settings import PPOSettings


@torch.no_grad()
def assess(output, checkpoint, seed, lanes, seconds, actor, backend, *, compile_control=True):
    device = direct.Device(graphics=True)
    place = training_device(device, backend)
    starts = np.random.default_rng(seed).uniform(-.035, .035, (lanes, 2))
    conditions = [("zero", mode) for mode in ("quiet","noise","push")]
    if checkpoint:
        conditions.extend(("learned", mode) for mode in ("quiet","noise","push"))
        conditions.extend((f"without_{name}", "push") for name in BLOCKS)
    groups = len(conditions)
    env = Standing(device, Body(load_landmarks(device),braced=True), groups*lanes, place, compile_control=compile_control)
    state = torch.load(checkpoint,map_location="cpu",weights_only=True) if checkpoint else None
    if state:
        cfg = PPOSettings(**state["ppo_settings"])
        policy = Policy(env,cfg).to(place).eval()
        validate_cohort(state,policy,checkpoint)
        if actor == "elite":
            policy.actor.load_state_dict(state["best"])
        else:
            policy.load_state_dict(state["members"][0]["policy"])
    env.reset(np.tile(starts,(groups,1)))
    rng = torch.Generator(device=place).manual_seed(seed+1)
    n = np.arange(lanes)
    impulse = np.zeros((lanes,2))
    impulse[n,n%2] = np.where(n%4<2,1.,-1.) * np.array([2.,4.,8.,12.])[(n//4)%4]
    times = 45 + 30*((n//16)%3)
    noise_on = env.constant(np.repeat([m!="quiet" for _,m in conditions],lanes)).bool()[:,None]
    limit = round(seconds/DT)
    schedule = np.concatenate([times if mode=="push" else np.full(lanes,limit+1) for _,mode in conditions])
    recovery = Recovery(env,schedule)
    live = torch.ones(env.batch,dtype=torch.bool,device=place)
    ticks = torch.zeros_like(live,dtype=torch.long)
    totals = {k:env.work_j.new_zeros(env.batch) for k in ("work_J","hold_J","foot_slip_m","tilt_rad_s","stop_s","peak_error_m")}
    loss_tick = torch.full_like(ticks,-1)
    for t in range(limit):
        due = np.flatnonzero(schedule==t)
        if len(due):
            due = due[live[due].cpu().numpy()]
            if len(due):
                push(env,due,impulse[due%lanes])
        if t%4==0:
            raw = env.activation.new_zeros(env.batch,len(env.action_spec))
            if state:
                raw[3*lanes:] = policy.actor(env.observe()[3*lanes:])
                begin = 0
                for i,width in enumerate(SIZES):
                    raw[(6+i)*lanes:(7+i)*lanes,begin:begin+width] = 0.
                    begin += width
            target = decision_target(env,raw)
        u = voluntary_command(env,target)
        noisy = perturb_excitation(u,1.,rng,groups=groups)
        _,fall = env.step(torch.where(noise_on,noisy,u))
        valid = live & env.valid
        totals["work_J"] += torch.where(valid,env.work_j,0.)
        totals["hold_J"] += torch.where(valid,env.hold_j,0.)
        live &= env.valid & ~fall
        ticks += live
        m = env.stance.last_measures
        for key,metric in (("foot_slip_m","slip"),("tilt_rad_s","tilt"),("stop_s","near_stop")):
            totals[key] += torch.where(live,m[metric]*DT,0.)
        totals["peak_error_m"] = torch.maximum(totals["peak_error_m"],torch.where(live,m["error"],0.))
        loss_tick = torch.where(valid & (loss_tick<0) & (m["error"]>.20),t+1,loss_tick)
        recovery.advance(t,live,m)
    result = dict(seed=seed,noise_seed=seed+1,starts=starts.tolist(),seconds=seconds,impulse_Ns=impulse.tolist(),
                  push_ticks=times.tolist(),adapter=device.adapter.name,torch=str(torch.__version__),
                  actor=actor if state else None,generation=state["generation"] if state else None,results={})
    for i,(branch,mode) in enumerate(conditions):
        group = slice(i*lanes,(i+1)*lanes)
        recovered = live[group] & (recovery.elapsed[group]>=0)
        rt = torch.where(recovered,recovery.elapsed[group]*DT,-1.)
        elapsed = ticks[group].double()*DT
        row = dict(survivors=int(live[group].sum()), failed_indices=n[~live[group].cpu().numpy()].tolist(),
                   credited_s=elapsed.tolist(), first_station_loss_tick=loss_tick[group].tolist(),
                   recovered=int(recovered.sum()), recovery_s=[x if x >= 0 else None for x in rt.tolist()])
        row.update({k:v[group].tolist() for k,v in totals.items()})
        result["results"][f"{branch}_{mode}"] = row
        print(branch,mode,row["survivors"],"/",lanes,"recovered",row["recovered"],flush=True)
    output.write_text(json.dumps(result,allow_nan=False)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--checkpoint",type=Path)
    parser.add_argument("--actor",choices=("learner","elite"),default="learner")
    parser.add_argument("--lanes",type=int,default=100)
    parser.add_argument("--seed",type=int,default=527091)
    parser.add_argument("--seconds",type=float,default=30.)
    parser.add_argument("--device",choices=("cuda","cpu","auto"),default="auto")
    parser.add_argument("--compile-control", action=argparse.BooleanOptionalAction, default=True,
                        help="compile CUDA control by default")
    args=parser.parse_args()
    if args.lanes<1 or not np.isfinite(args.seconds) or args.seconds<DT or args.seed<0:
        parser.error("Invalid trial length, lane count or seed")
    assess(args.output,args.checkpoint,args.seed,args.lanes,args.seconds,args.actor,args.device,compile_control=args.compile_control)
