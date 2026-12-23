"""Measure one fresh Stage 3 update, plus separate held-out balance trials."""
import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import subprocess
import threading
import time

import numpy as np
import torch
from hotfish import direct

from .control import decision_target, step_controlled
from .body import Body, DT, TARGETS
from .collection import Collector
from .learn import training_device
from .ppo import Policy, rollout, update
from .rig import load_landmarks
from .settings import PPOSettings


@torch.no_grad()
def held_out(device, body, policy, place):
    leans = ((-.04,-.02),(-.015,.03),(.03,-.025),(.045,.02))
    results = {}
    for name, task in TARGETS.items():
        env = task(device, body, len(leans), place)
        env.reset(leans)
        rng = torch.Generator(device=place).manual_seed(997)
        live = torch.ones(env.batch, dtype=torch.bool, device=place)
        invalid = torch.zeros_like(live)
        seconds = torch.zeros(env.batch, device=place)
        for t in range(1800):
            if t % policy.config.interval == 0:
                target = decision_target(env, policy.actor(env.observe()))
            _, fall = step_controlled(env, target, 1., rng)
            invalid |= live & ~env.valid
            live &= ~fall & env.valid
            seconds += live*DT
            if not live.any().item():
                break
        results[name] = dict(seconds=seconds.tolist(),success=int(live.sum()),invalid=int(invalid.sum()))
    return results


def profile_reads(device, body, policy, place):
    from unittest.mock import patch
    from torch.profiler import profile, record_function, ProfilerActivity
    env = TARGETS["standing"](device, body, 2, place)
    original = env.snapshot
    wall_us = []
    def measured(storage):
        with record_function("Hotfish snapshot"):
            start = time.perf_counter()
            value = original(storage)
            wall_us.append((time.perf_counter()-start)*1e6)
            return value
    with patch.object(env,"snapshot",measured), profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        rollout(env,None,[(.018,-.012),(-.024,.013)],.5,lambda:True,champion=policy.actor,
                duration_seconds=.12,interval=policy.config.interval)
    keys = {"Hotfish snapshot","aten::clone","aten::any","aten::item","aten::_local_scalar_dense"}
    result = {e.key:dict(calls=e.count,cpu_total_us=e.cpu_time_total,device_self_us=e.self_device_time_total)
              for e in prof.key_averages() if e.key in keys and e.device_type == torch.autograd.DeviceType.CPU}
    result["snapshot_wall"] = dict(calls=len(wall_us), total_us=sum(wall_us))
    return result


def measure(args):
    device = direct.Device(graphics=True)
    place = training_device(device, "cuda")
    peak_memory = []
    stop = threading.Event()

    def sample_memory():
        while not stop.is_set():
            query = subprocess.run(["nvidia-smi","--query-compute-apps=pid,used_memory",
                                    "--format=csv,noheader,nounits"],capture_output=True,text=True)
            for line in query.stdout.splitlines():
                pid, _, mib = line.partition(",")
                if pid.strip() == str(os.getpid()) and mib.strip().isdigit():
                    peak_memory.append(int(mib))
            stop.wait(.5)

    watcher = threading.Thread(target=sample_memory,daemon=True)
    watcher.start()
    try:
        torch.manual_seed(7)
        generator = torch.Generator(device=place).manual_seed(7)
        rng = np.random.default_rng(7)
        body = Body(load_landmarks(device))
        worlds = {key: task(device, body, args.envs//2, place) for key,task in TARGETS.items()}
        config = PPOSettings(1,args.architecture,args.hz,args.steps,args.minibatch)
        policy = Policy(worlds["standing"], config).to(place)
        optimizer = torch.optim.Adam(policy.parameters(),lr=3e-4,eps=1e-5)
        collectors = [Collector(w,rng.uniform(-.035,.035,(w.batch,2))) for w in worlds.values()]
        torch.cuda.synchronize()
        start = time.perf_counter()
        blocks = [c.collect(policy,generator,rng,.5,1.,lambda:True) for c in collectors]
        torch.cuda.synchronize()
        collection = time.perf_counter()-start
        start = time.perf_counter()
        batch = tuple(torch.cat(ts) for ts in zip(*(b for _,b in blocks)))
        loss = update(policy,optimizer,batch,generator,lambda:True)
        torch.cuda.synchronize()
        optimize = time.perf_counter()-start
        trials = held_out(device,body,policy,place)
        reports = {key:ep.muscle_report for key,(ep,_) in zip(worlds,blocks)}
        return dict(envs=args.envs,config=asdict(config),adapter=device.adapter.name,
                    samples=len(batch[0]),collection_seconds=collection,optimization_seconds=optimize,
                    decisions_per_second=len(batch[0])/collection,reset_seconds=sum(r["reset_seconds"] for r in reports.values()),
                    peak_process_mib=max(peak_memory,default=None),peak_torch_mib=torch.cuda.max_memory_allocated()/2**20,
                    metrics=policy.update_metrics,ppo_loss=loss,held_out=trials,by_action=reports,
                    profile=profile_reads(device,body,policy,place) if args.profile else None)
    finally:
        stop.set()
        watcher.join()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--envs",type=int,default=12)
    parser.add_argument("--steps",type=int,default=64)
    parser.add_argument("--hz",type=int,choices=(15,30),default=15)
    parser.add_argument("--architecture",choices=("small","wide"),default="small")
    parser.add_argument("--minibatch",type=int,default=1024)
    parser.add_argument("--profile",action="store_true",help="separate short profiler pass after timing")
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    if args.envs < 2 or args.envs%2:
        parser.error("The two-action benchmark needs an even lane count")
    result = measure(args)
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(f"{args.envs} lanes, {result['samples']} decisions, {result['decisions_per_second']:.1f} decisions/s",flush=True)
