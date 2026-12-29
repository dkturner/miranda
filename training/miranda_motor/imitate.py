"""Overfit the level-zero walk from a single reset, with AVBD selection."""
from itertools import count
from math import isfinite
from pathlib import Path

import torch
from filelock import FileLock
from hotfish import direct

from .gait import nominal_speed, stride_hz
from .hotfish_walk import HotfishWalk, snapshot
from .marker_clips import animation_pose
from .marker_policy import CONTACT_OFFSET, MARKER_OFFSET, MarkerAgent
from .marker_world import MarkerSimulator
from .muscle import HZ
from .runner import checkpoint_agent, portable, save, write_progress
from .tasks import WALK


# First toe-off at tick 17. Reach mid-swing before measuring the transfer,
# then give each landing (near 36 and 72) six ticks to settle.
STAGES = (("transfer", 24, 0), ("right_landing", 42, 1), ("left_landing", 78, 2),
          ("walk", 240, 6))
KIND = "hotfish_walk_imitation"
STEP_TICKS = HZ / (2 * stride_hz(nominal_speed(0., False)))


def tracking(positions, targets, sites):
    """Give the initial lateral transfer its own term at every horizon."""
    squared = (positions - targets).square().sum(-1)
    pose = .5 * (squared.mean() + squared[:, sites].mean())
    transfer = STAGES[0][1] - 1
    if len(positions) <= transfer:
        return pose
    left, right, pelvis = sites
    residual = positions[transfer] - targets[transfer]
    # A sideways lean with two planted feet can match the pelvis alone.
    # Relative height also cancels common sinking into penalty contacts.
    lift = residual[right, 2] - residual[left, 2]
    return (pose + residual[pelvis, 0].square() + lift.square()) / 3


@torch.no_grad()
def physical(walk, actor, stage, *, samples=None):
    env = walk.env
    walk.reset()
    _, ticks, required = STAGES[stage]
    path = []
    left_share = 0.
    shift = 0.
    first_strike = None
    for tick in range(1, ticks + 1):
        obs = env.observe()
        if samples is not None:
            samples.append(snapshot(env, obs))
        _, failed, _, passed = env.step(actor(obs))
        path.append(env.positions()[0])
        if failed.item():
            break
        if tick == STAGES[0][1]:
            load = env.load[0].sum(-1)
            # A nearly airborne character cannot pass by unloading both feet.
            if load.sum() >= .25 * env.mass.sum() * 9.81:
                left_share = float(load[0] / load.sum())
            shift = float(env.state["lateral"][0])
        if first_strike is None and env.task.step_count[0] > 0:
            first_strike = int(env.task._history["last_support"][0])
    goal = walk.targets[1:len(path)+1]
    path = torch.stack(path)
    error = tracking(path, goal, env.sites.lookahead_sites).sqrt()
    mean_error = (path - goal).norm(dim=-1).mean()
    lateral = float(walk.targets[STAGES[0][1], env.pelvis_site, 0] - walk.targets[0, env.pelvis_site, 0])
    transfer = left_share >= .65 and abs(shift - lateral) <= .02
    steps = int(env.task.step_count[0])
    landings = steps >= required and (not required or first_strike == -1)
    success = (not failed.item() and transfer and landings and float(error) < .08
               and (stage < len(STAGES)-1 or passed.item()))
    result = dict(ticks=len(path), fell=bool(failed.item()), steps=steps, mean_marker_m=float(mean_error),
                forward_m=float(env.state["forward"][0]), left_share=left_share,
                lateral_m=shift, rms_m=float(error), success=success,
                transfer=transfer, right_first=first_strike == -1)
    if stage == len(STAGES) - 1:
        # Score the area under the tracking curve on a common horizon.
        # A missing frame costs 60 cm of mean marker error. Quantize to
        # avoid selecting sub-micrometre changes as new best checkpoints.
        result["progress"] = round(len(path) * (.6 - result["mean_marker_m"]), 3)
    return result


def rank(result):
    # Only compare trials at the same horizon.
    steps = result["steps"] if result.get("right_first") else 0
    gates = (result["success"], not result["fell"], result.get("transfer", False), steps)
    if "progress" in result:
        return (*gates, result["progress"])
    return (*gates, result["ticks"], -result["rms_m"])


def initialise(args, latest):
    if args.resume:
        agent, saved = checkpoint_agent(latest)
        if saved.get("kind") != KIND or "optimizer" not in saved:
            raise ValueError("Expected a walk imitation checkpoint")
    else:
        if any((latest.parent / name).exists() for name in ("latest.pt", "best.pt", "train.jsonl")):
            raise FileExistsError("Choose an empty imitation run or use --resume")
        torch.manual_seed(args.seed)
        agent = checkpoint_agent(args.source)[0] if args.source else MarkerAgent()
        if (not isinstance(agent, MarkerAgent) or agent.actor.prior is not None
                or agent.actor.swing_offsets is not None):
            raise ValueError("Imitation requires a shared marker actor without a specialist prior")
        # Train plain marker feedback. Do not impose the shared ankle reflex
        # or any minimum leg excitation. Unavailable contact inputs have zero
        # weight and zero training gradient, also when saved for playback.
        agent.actor.balance = None
        with torch.no_grad():
            agent.actor.feedback[0].weight[:, CONTACT_OFFSET:MARKER_OFFSET].zero_()
        saved = dict(seed=args.seed, update=0, stage=0, best=None)
    return agent, saved


def train(args):
    from .dashboard import trainer_session

    run = Path(args.run)
    run.mkdir(exist_ok=True, parents=True)
    latest = run / "latest.pt"
    with FileLock(run / ".trainer.lock", timeout=0), trainer_session(run) as stop:
        agent, saved = initialise(args, latest)
        if saved["stage"] == len(STAGES):
            print("The full walk has passed AVBD validation.")
            return
        device = direct.Device()
        try:
            print(f"Building differentiable walk and AVBD check for seed {saved['seed']}.", flush=True)
            env = MarkerSimulator(device, 1, args.backend, saved["seed"], noise=0.)
            walk = HotfishWalk(env, saved["seed"])
            fit(agent, saved, walk, args, stop=stop.exists)
        finally:
            device.wait_idle()


def recover(agent, saved, walk, run, before, samples=None):
    """Re-evaluate old best weights on this backend before resuming Adam."""
    path = run / "best.pt"
    if not saved["best"] or not path.exists():
        return before, None
    data = torch.load(path, map_location="cpu", weights_only=True)
    if (data.get("kind") != KIND or data.get("seed") != saved["seed"]
            or data.get("stage") != saved["stage"] or data["update"] >= saved["update"]):
        return before, None
    agent.actor.load_state_dict(data["actor"])
    replay = [] if samples is not None else None
    best = physical(walk, agent.actor, saved["stage"], samples=replay)
    if rank(best) > rank(before):
        print(f"Restored AVBD best from update {data['update']}. Resetting Adam.", flush=True)
        if samples is not None:
            samples[:] = replay
        return best, data["update"]
    agent.actor.load_state_dict(saved["actor"])
    return before, None


def swing_window(before, stage):
    # Keep the previous toe-off and transfer fixed. Allow adjustments
    # around touchdown as well as the next swing.
    steps = before["steps"] if before["right_first"] else 0
    step = min(steps, STAGES[stage][2] - 1)
    return step, max(0, round(step * STEP_TICKS) - 9)


@torch.no_grad()
def swing_trial(walk, actor, stage, before, attempt, update):
    """Screen a coordinated flexion and local support adjustments in AVBD."""
    step, begin = swing_window(before, stage)
    side = ".L" if step % 2 else ".R"
    rig = walk.env.rig
    joints = [rig.index(name + side) for name in ("upperleg01", "lowerleg01")]
    legs = [rig.index(name + side) for side in (".L", ".R")
            for name in ("hip_abduction", "upperleg01", "lowerleg01", "foot", "ankle_roll")]
    mid = STAGES[0][1] + round(step * STEP_TICKS)
    q, _ = animation_pose(rig, WALK, 0.)
    offsets = actor.swing_offsets
    t = torch.arange(len(offsets), device=offsets.device)

    def pulse(start, width):
        return (((t-start)/3).clamp(0, 1) * ((start+width-t)/3).clamp(0, 1))[:, None]

    # Anticipate muscle lag. Vary timing and gain if the reference
    # excursion alone doesn't work against the actual ground contacts.
    start = mid - 9 + (0, 3, -3)[(attempt // 4) % 3]
    gains = ((1.25, .75), (1., .75), (1.5, .85), (1., 1.))[attempt % 4]
    swing = pulse(start, 10) * offsets.new_tensor(q[mid, joints]) * offsets.new_tensor(gains)
    previous = offsets.clone()
    rng = torch.Generator().manual_seed(walk.seed + update)
    scales = (0., .1, .2, .05)
    if attempt >= 2:
        # After repeated rejections, try more local changes, including
        # small ones for refining tracking once the foot already lands.
        scales += (.05, .1, .02, .05, .025, .01)
    for i, scale in enumerate(scales):
        if i in (0, 2) and (not before["right_first"] or before["steps"] < STAGES[stage][2]):
            offsets[:, joints] += swing
        elif not scale:
            continue
        if scale:
            onset = int(torch.randint(begin, mid - 5, (1,), generator=rng))
            change = torch.randn(len(legs), generator=rng).to(offsets) * scale
            offsets[:, legs] += pulse(onset, 15) * change
        offsets.clamp_(-1., 1.)
        after = physical(walk, actor, stage)
        if rank(after) > rank(before):
            return after
        offsets.copy_(previous)
    return None


def gradient_trial(walk, actor, stage, best, objective, opt):
    opt.zero_grad(set_to_none=True)
    loss = objective()
    if not torch.isfinite(loss):
        raise FloatingPointError("Non-finite differentiable walk")
    loss.backward()
    group = opt.param_groups[0]
    params = group["params"]
    norm = float(torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True))
    if not norm:
        raise FloatingPointError("Zero walk gradient. Stopped without changing the saved actor.")
    previous = [p.detach().clone() for p in params]
    opt.step()
    with torch.no_grad():
        if stage:
            actor.swing_offsets.clamp_(-1., 1.)
    trial = physical(walk, actor, stage)
    # Allow small variations during initial transfer while Adam builds
    # momentum. For landing stages, only keep physical improvements.
    reject = rank(trial) <= rank(best) and (
        stage > 0 or trial["fell"] or trial["rms_m"] > 1.1 * best["rms_m"])
    if reject:
        with torch.no_grad():
            for param, value in zip(params, previous, strict=True):
                param.copy_(value)
        opt.state.clear()
        if not stage and group["lr"] <= group["base_lr"] / 16:
            raise RuntimeError("Transfer still regressed at the minimum rate. Saved weights preserved.")
        group["lr"] = max(group["lr"] * .5, group["base_lr"] / 16)
    return loss.detach(), norm, trial, bool(reject)


WINDOW_TICKS = 8
WINDOW_BATCH = 8


def window_trial(walk, actor, stage, best, samples, attempts, opt, example=None):
    """Backpropagate through short parallel windows along the retained AVBD trial."""
    # Revisit the build-up to a fall, including the previous stance. The
    # transfer at tick 24 is already solved. Vary starts after a rejection.
    end = len(samples) - WINDOW_TICKS
    if end < 1:
        raise ValueError("Too few AVBD states for a walking update")
    first = max(STAGES[0][1] + 1, len(samples) - 2 * round(STEP_TICKS))
    begin = min(end, first + (attempts % 3) * WINDOW_TICKS)
    starts = torch.linspace(begin, end, WINDOW_BATCH, device=walk.targets.device).long()
    ticks = starts[:, None] + torch.arange(1, WINDOW_TICKS+1, device=starts.device)
    goal = walk.targets[ticks]

    def objective():
        positions = walk.windows(actor, samples, starts, WINDOW_TICKS)
        return (positions - goal).square().sum(-1).mean()

    group = opt.param_groups[0]
    group["lr"] = group["base_lr"] * .6 ** (attempts % 4)
    opt.zero_grad(set_to_none=True)
    loss = objective()
    loss.backward()
    offsets = actor.swing_offsets
    head = actor.feedback[-1]
    norm = float(torch.stack([p.grad.norm() for p in group["params"]]).norm())
    if not isfinite(norm) or not norm:
        raise FloatingPointError("Invalid window gradient. Saved weights preserved.")
    # Bound the change of each observed phase independently. A single
    # hard contact must not consume the whole step or move unobserved rows.
    with torch.no_grad():
        previous = [p.clone() for p in group["params"]]
        offsets.grad.div_(offsets.grad.norm(dim=1, keepdim=True).clamp_min(1.e-8))
        # Train the neural feedback readout too. Limit its shared effect
        # using the largest action change on the replay observations.
        obs = torch.stack([s[-1] for s in samples])
        delta = torch.nn.functional.linear(actor.features(obs), head.weight.grad, head.bias.grad)
        scale = .1 / delta.norm(dim=1).max().clamp_min(1.e-8)
        head.weight.grad.mul_(scale)
        head.bias.grad.mul_(scale)
        opt.step()
        offsets.clamp_(-1., 1.)
        replay = []
        trial = physical(walk, actor, stage, samples=replay)
        method = "window"
        if example is not None:
            # Validate each demonstration without the simultaneous feedback
            # update, which can change the contact sequence.
            chosen = [p.clone() for p in group["params"]]
            for param, value in zip(group["params"], previous, strict=True):
                param.copy_(value)
            for change in example:
                offsets.copy_((previous[0] + change).clamp(-1., 1.))
                alternative = []
                check = physical(walk, actor, stage, samples=alternative)
                if rank(check) > rank(trial):
                    trial, replay, method = check, alternative, "example"
                    chosen = [offsets.clone(), *previous[1:]]
                if trial["success"]:
                    break
            for param, value in zip(group["params"], chosen, strict=True):
                param.copy_(value)
        rejected = rank(trial) <= rank(best)
        if rejected:
            for param, value in zip(group["params"], previous, strict=True):
                param.copy_(value)
            predicted = loss.detach()
        else:
            predicted = objective()
            samples[:] = replay
    return loss.detach(), predicted, norm, trial, method, rejected


def fit(agent, saved, walk, args, *, stop=lambda: False):
    run = Path(args.run)
    actor = agent.actor.to(walk.env.place)
    stage, seed = saved["stage"], saved["seed"]
    examples = None
    searches = saved.get("searches", 0)
    since_search = saved.get("since_search", 0)
    sites = walk.env.sites.lookahead_sites
    if len(walk.targets) != STAGES[-1][1] + 1:
        raise ValueError("The walk length changed. Recheck the event horizons.")

    def checkpoint(update):
        save(portable(agent, KIND, seed=seed, update=update, stage=stage, best=best,
                      attempts=attempts, searches=searches, since_search=since_search,
                      optimizer=opt.state_dict()), run / "latest.pt")

    def select(update):
        save(portable(agent, KIND, seed=seed, update=update, stage=stage, avbd=best), run / "best.pt")

    before = None
    first = saved["update"] + 1
    updates = count(first) if getattr(args, "until_complete", False) else range(first, first + args.updates)
    for update in updates:
        if stop():
            return
        recovered = None
        if before is None:
            samples = [] if stage == len(STAGES)-1 else None
            before = physical(walk, actor, stage, samples=samples)
            if update == first:
                before, recovered = recover(agent, saved, walk, run, before, samples)
            while before["success"] and stage + 1 < len(STAGES):
                stage += 1
                samples = [] if stage == len(STAGES)-1 else None
                before = physical(walk, actor, stage, samples=samples)
            # Preserve the transfer network through the first two landings.
            # Full-walk replay also trains the neural feedback readout.
            if stage:
                actor.enable_swing(walk.motion)
            actor.feedback.requires_grad_(stage == 0)
            params = [actor.swing_offsets] if stage else list(actor.feedback.parameters())
            if samples is not None:
                actor.feedback[-1].requires_grad_(True)
                params.extend(actor.feedback[-1].parameters())
                opt = torch.optim.SGD(params, lr=.03)
            else:
                opt = torch.optim.Adam(params, lr=.01 if stage else .001)
            attempts = 0
            if (stage == saved["stage"] and saved["best"] and recovered is None
                    and (not stage or "swing_offsets" in saved["actor"])
                    and (samples is None or "searches" in saved)):
                opt.load_state_dict(saved["optimizer"])
                attempts = saved.get("attempts", 0)
            group = opt.param_groups[0]
            if args.lr is not None:
                group["lr"] = group["base_lr"] = args.lr
            group.setdefault("base_lr", group["lr"])
            best = before
            if not saved["best"] or stage != saved["stage"] or not (run / "best.pt").exists():
                select(update-1)
            if before["success"]:
                stage = len(STAGES)
                checkpoint(update-1)
                print("The full walk has passed AVBD validation.")
                return
            checkpoint(update-1)
            prediction = None
        if stop():
            return
        name, ticks, _ = STAGES[stage]
        print(f"Walk update {update} on {walk.env.place}, {name} through tick {ticks}.", flush=True)
        goal = walk.targets[1:ticks+1]

        if samples is not None:
            example = None
            if not searches or since_search >= 5 or (attempts >= 2 and since_search >= 2):
                from .walk_examples import WalkExamples
                if examples is None:
                    examples = WalkExamples(walk)
                begin = swing_window(before, stage)[1] - round(STEP_TICKS) + 4
                begin = max(25, begin) + 10 * (searches % 3)
                example = examples.propose(actor, begin, searches, stop)
                searches += 1
                since_search = 0
                if stop():
                    return
            if example is None:
                since_search += 1
            loss, prediction, norm, trial, method, rejected = window_trial(
                walk, actor, stage, best, samples, attempts, opt, example)
            after = before if rejected else trial
        else:
            begin = swing_window(before, stage)[1] if stage else 0

            def objective():
                path = walk.rollout(actor, ticks, train_from=begin)
                return tracking(path, goal, sites)

            trial = None
            if stage:
                if prediction is None:
                    with torch.no_grad():
                        prediction = objective()
                trial = swing_trial(walk, actor, stage, before, attempts, update)
            if trial is None:
                loss, norm, trial, rejected = gradient_trial(walk, actor, stage, best, objective, opt)
            else:
                loss = prediction
                norm, rejected = None, False
                opt.state.clear()
                group["lr"] = group["base_lr"]
            after = before if rejected else trial
            with torch.no_grad():
                prediction = loss if rejected else objective()
        predicted = float(prediction.sqrt())
        if not isfinite(predicted) or not torch.isfinite(loss):
            raise FloatingPointError("Non-finite walk prediction. The last checkpoint was preserved.")
        selected = rank(after) > rank(best)
        attempts = 0 if selected else attempts + 1
        if selected:
            if stage and after["steps"] != before["steps"]:
                # Old momentum would keep moving the now-frozen prefix.
                opt.state.clear()
            best = after
            select(update)
        row = dict(update=update, phase=name, horizon=ticks, gradient_norm=norm,
                   method="swing" if norm is None else "gradient", rejected=rejected,
                   recovered_from_update=recovered, predicted_before_m=float(loss.sqrt()),
                   predicted_after_m=predicted, avbd_before=before, avbd_after=after, selected=selected)
        if samples is not None:
            row.update(method=method,
                       window_ticks=WINDOW_TICKS, windows=WINDOW_BATCH, step_size=group["lr"])
        if rejected:
            row["avbd_rejected"] = trial
        before = after
        if after["success"]:
            stage += 1
            before = best = None
        checkpoint(update)
        write_progress(run, row)
        if stage == len(STAGES):
            break
