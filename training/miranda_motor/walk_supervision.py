"""Supervise the deployed gait controller on verified physical corrections."""
import copy

import numpy as np
import torch
from torch.nn import functional as F

from .course import LEVELS
from .muscle import excitation, recruitment_command
from .recruitment import walking_plan
from .tasks import WALK
from .walk_metrics import WalkingForm, contact_slip, effort_cost_rate, landing_tier, preserves_form
from .walk_prior import WalkPrior
from .walk_rehearsal import leg_joints


SCREEN_FRACTIONS = (.10, .55)


def _groups(env, seed):
    """Pair a from-rest roll-in with a later animation start at each phase."""
    lane = np.arange(env.n)
    group = lane // 2
    stride = lane % 2 == 1
    rng = np.random.default_rng(seed)
    start = np.where(stride, rng.integers(24, 190, env.n), 0)
    # Stagger the takeover along the actual policy's walk, including its catch.
    prefix = np.where(stride, 6, np.array([8, 32, 58, 86, 102, 117])[group % 6])
    return start, prefix


@torch.no_grad()
def _branch(actor, env, seed, start, prefix, widths, blend, energy, stop, *, keep_anchors=False,
            plan=None, settled_only=False):
    ids = np.arange(env.n)
    env.seed(seed)
    for stride in (False, True):
        selected = ids[(start > 0) == stride]
        if len(selected):
            env.reset(selected, np.full(len(selected), WALK), np.zeros(len(selected)),
                      stride_frames=start[selected] if stride else None)
    env.enable_walk_motion()
    leg = leg_joints(env.rig)
    channels = leg + [i + env.j for i in leg]
    if plan is not None:
        channels += [i + 2*env.j for i in leg]
    if blend:
        # These are the very same balanced joint angles and velocities used
        # to construct the scored feet/knee/pelvis animation and stride resets.
        angles = env.origin.new_tensor(env.stride_starts.angles)[:,leg]
        rates = env.origin.new_tensor(env.stride_starts.rates)[:,leg]
        span = env.pairs.span[leg]
    ref_sites = env.site_ids.new_tensor([env.sites.names.index(name) for name in
                                         ("foot.L","foot.R","knee.L","knee.R","pelvis")])
    prefix_gpu = env.task.age.new_tensor(prefix)
    width = env.task.age.new_tensor(widths)
    recovery = 12
    quality, travel = env.origin.new_zeros(2, env.n)
    minimum_up = torch.ones_like(quality)
    alive = torch.ones_like(quality, dtype=torch.bool)
    supported = torch.zeros_like(quality)
    form = WalkingForm(quality)
    landed = torch.zeros_like(quality)
    complete = torch.zeros_like(alive)
    windows = None
    anchor_obs, anchor_lanes = [], []
    if blend:
        windows = (env.origin.new_empty((int(widths.max()), env.n, env.inputs)),
                   env.origin.new_empty((int(widths.max()), env.n, env.actions)))
    for t in range(int((prefix + widths).max()) + recovery):
        if stop():
            raise InterruptedError
        elapsed = t - prefix_gpu
        active = (elapsed >= 0) & (elapsed < width + recovery)
        teaching = (elapsed >= 0) & (elapsed < width)
        x = env.observe()
        if keep_anchors and t % 4 == 0:
            # Retain successful parts of the baseline roll-in outside the
            # intervention. Keep lane identities for the whole-trajectory split.
            keep = (alive & ~teaching & (elapsed < width + recovery)
                    & (env.state["up"] > .88) & (env.state["pelvis_up"] > .88))
            anchor_obs.append(x[keep])
            anchor_lanes.append(keep.nonzero().flatten())
        raw = actor(x)
        if blend:
            # Lead by three ticks to allow for activation and reference filtering.
            phase = (env.task.age + 3).clamp_max(len(angles)-1)
            target = angles[phase]
            angle, rate = env.joint[:,leg].unbind(-1)
            correction = (1.6*(target-angle) + .10*(rates[phase]-rate)).clamp(-.8,.8)
            if plan is None:
                differential = raw[:, channels[len(leg):]] + correction
                expert = torch.cat((target/span, differential), 1)
                corrected = torch.lerp(raw[:, channels], expert, blend)
            else:
                # The inverse solver already accounts for the activation lag.
                # Blend in excitation space so unilateral targets don't saturate
                # a partially assisted trial. Add feedback for physical drift.
                index = env.task.age.clamp_max(len(plan)-1)
                reference, drive, tension = raw[:, channels].chunk(3, 1)
                goal, differential, common = plan[index][:, channels].chunk(3, 1)
                desired = excitation(differential, common)
                assisted = torch.lerp(excitation(drive, tension), desired, blend)
                corrected = recruitment_command(torch.lerp(reference, goal, blend), assisted)
                corrected[:, len(leg):2*len(leg)] += blend * correction
            raw[:, channels] = torch.where(teaching[:, None], corrected, raw[:, channels])
            # Slots outside this lane's interval must not overwrite a previous row.
            rows = teaching.nonzero().flatten()
            windows[0][elapsed[rows], rows] = x[rows]
            windows[1][elapsed[rows], rows] = raw[rows]
        # Count placements relative to the last observed pre-window stride.
        landed = torch.where(elapsed == 0, -form.planted, landed)
        _, fall, end, _ = env.step(raw)
        alive &= ~fall
        form.landing(env.state, env.task.step_count, env.task._history["last_support"],
                     t * env.dt, alive)
        good = active & alive
        target = env.targets(env.task.age)
        error = (env.positions()[:,ref_sites] - target[:,ref_sites]).norm(dim=-1)
        slip = contact_slip(env.state, env.load.sum(2))
        joules = env.last_settled_energy if settled_only else env.last_energy
        cost = effort_cost_rate(joules / env.dt, env.last_upper_body_excess, energy)
        # Mean marker errors and pelvis speed are compared over the same 0.6s
        # physical window. A surviving correction can also rescue a failed control.
        rate = (8. * error[:,:2].mean(1) + 4. * error[:,2:4].mean(1) + 8. * error[:,4]
                + .8 * (env.state["speed"] - .30).abs() + 2. * (1. - env.state["up"]).clamp_min(0.)
                + .6 * slip + .22 * cost)
        quality += torch.where(active, torch.where(alive, rate, 15.), 0.) / (width + recovery)
        up = torch.minimum(env.state["up"], env.state["pelvis_up"])
        minimum_up = torch.where(good, torch.minimum(minimum_up, up), minimum_up)
        at_start = elapsed == 0
        at_end = elapsed == width + recovery - 1
        travel = torch.where(at_start, -env.state["forward"], travel)
        travel += torch.where(at_end, env.state["forward"], 0.)
        landed += torch.where(at_end, form.planted, 0.)
        supported += ((elapsed >= width) & good & (env.load.sum((1,2)) > .25 * env.mass.sum()*9.81))
        complete |= at_end & alive & (env.state["height"] > .80 * env.rig.height)
        # Inactive lanes past the endpoint can safely resume at age zero.
        reset = ids[(end | fall).cpu().numpy()]
        if len(reset):
            alive[reset] = False
            env.reset(reset, np.full(len(reset), WALK), np.zeros(len(reset)))
    healthy = _healthy(complete, minimum_up, supported, recovery)
    anchors = (torch.cat(anchor_obs), torch.cat(anchor_lanes)) if anchor_obs else None
    return quality, healthy, travel, landed, windows, anchors


def _healthy(complete, minimum_up, loaded_ticks, recovery):
    # The torso and the pelvis must remain upright through the entire window.
    # Require a loaded foot for at least half of the unassisted recovery.
    return complete & (minimum_up > .80) & (2*loaded_ticks >= recovery)


def _select(baseline, alternatives):
    """Choose at most one verified contiguous correction per paired start."""
    ref_cost, survived, distance, strikes = baseline[:4]
    winner = torch.full_like(strikes, -1, dtype=torch.long)
    best_cost = ref_cost
    for i, alternative in enumerate(alternatives):
        cost, healthy, travel, landings = alternative[:4]
        win = (healthy & (cost < best_cost - .025)
               & (landings >= strikes) & (~survived | (travel >= distance - .04)))
        winner = torch.where(win, i, winner)
        best_cost = torch.where(win, cost, best_cost)
    return winner


@torch.no_grad()
def _gait_prior(actor, env):
    if actor.prior is not None:
        return actor.prior
    # A blank gait-only readout makes even an old unspecialised network
    # eligible for fitting, while keeping the exact original deployed function.
    frames = env.lookahead_clips[WALK*len(LEVELS)]
    count = int(env.lengths[WALK*len(LEVELS)])
    times = torch.arange(count, device=env.place)[:,None] + env.lookahead_ticks
    points = frames[times.clamp_max(count)]
    motion = (points[:,1:] - points[:,:1]).reshape(count,6,3)
    width = WalkPrior.readout_width(count, env.j)
    prior = WalkPrior.create(env, actor, motion, env.origin.new_zeros((width,env.actions)), env.origin.new_zeros(16))
    prior.anchor_weight.zero_()
    prior.anchor_bias.zero_()
    return prior


@torch.no_grad()
def _regression_inputs(actor, x):
    feats, gain, base = [], [], []
    prior = actor.prior
    for batch in x.split(256):
        hidden = actor.features(batch)
        _, active, idx, *_ = prior.features(batch)
        later = ((idx - 40.)/45.).clamp(0,1)
        coeff = prior.tuning
        blend = 1 + coeff[0] + coeff[1]*later[:,None] + coeff[2:8]
        feats.append(hidden)
        gain.append(active[:,None] * blend[:,prior.groups])
        base.append(actor.feedback[-1](hidden) + prior.correction(batch, hidden))
    return torch.cat(feats), torch.cat(gain), torch.cat(base)


def _fit_readout(actor, train, held, steps, stop, leg_channels=None, anchors=None):
    """Fit the neural gait readout through the exact deployed blend and gate."""
    train_x, train_y = train
    with torch.no_grad():
        features, gain, base = _regression_inputs(actor, train_x)
        val_features, val_gain, val_base = _regression_inputs(actor, held[0])
        mean = features.mean(0)
        scale = features.std(0, unbiased=False).clamp_min(.01)
        if anchors is not None:
            anchor_sets = []
            for raw in anchors:
                if len(raw):
                    ax, ag, _ = _regression_inputs(actor, raw)
                    anchor_sets.append(((ax-mean)/scale, ag))
                else:
                    anchor_sets.append(None)
        features = (features - mean)/scale
        val_features = (val_features-mean)/scale
        # Unchanged channels have no training target and get an exact zero update.
        channels = (train_y-base).abs().amax(0) > 1.e-4
        if leg_channels is not None:
            mask = torch.zeros_like(channels)
            mask[leg_channels] = True
            channels &= mask
    if not channels.any():
        return None, {}
    y = (train_y-base)[:,channels]
    vy = (held[1]-val_base)[:,channels]
    g, vg = gain[:,channels], val_gain[:,channels]
    w = torch.zeros((y.shape[1],features.shape[1]), device=y.device, requires_grad=True)
    b = torch.zeros(y.shape[1], device=y.device, requires_grad=True)
    opt = torch.optim.Adam((w,b), lr=.00025)
    initial = float(vy.square().mean())
    best = initial
    saved = None
    for step in range(steps):
        if stop():
            raise InterruptedError
        # Fit all lanes, so a long episode cannot dominate a short one.
        error = F.linear(features,w,b)*g-y
        loss = error.square().mean() + .0005 * w.square().sum(1).mean()
        if anchors is not None and anchor_sets[0] is not None:
            ax, ag = anchor_sets[0]
            movement = F.linear(ax,w,b) * ag[:,channels]
            loss = loss + 1.5 * movement.square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if (step+1) % 8 == 0 or step+1 == steps:
            with torch.no_grad():
                err = float((F.linear(val_features,w,b)*vg-vy).square().mean())
                if err < best:
                    best = err
                    saved = w.detach().clone(), b.detach().clone()
    report = dict(heldout_action_rmse_before=initial**.5, heldout_action_rmse_after=best**.5)
    if saved is None:
        return None, report
    normalized, bias = saved
    trust = 1.
    if anchors is not None and anchor_sets[1] is not None:
        ax, ag = anchor_sets[1]
        delta = F.linear(ax,normalized,bias) * ag[:,channels]
        drift = float(delta.square().mean(1).sqrt().quantile(.95))
        # Bound the 95th percentile action change at untouched held-out
        # walking states, even when the fitted correction extrapolates.
        trust = min(1., .025 / max(1.e-8, drift))
        report.update(heldout_anchor_drift_p95=drift, trust_scale=trust)
    normalized = trust * normalized
    bias = trust * bias
    with torch.no_grad():
        report["heldout_action_rmse_full_fit"] = best**.5
        residual = F.linear(val_features, normalized, bias) * vg
        report["heldout_action_rmse_after"] = float((residual-vy).square().mean().sqrt())
        report["heldout_action_rmse_by_fraction"] = {
            str(f): float((f*residual-vy).square().mean().sqrt()) for f in SCREEN_FRACTIONS}
    weight = normalized/scale
    return (channels, weight, bias-weight@mean), report


def _gait_examples(actor, env, seed, *, stop, energy, holdout=False, plan=None):
    """Collect verified corrections from the supplied actor and reference walk."""
    if env.n < 4:
        raise ValueError("Gait supervision needs at least four physical lanes")
    start, prefix = _groups(env, seed)
    if plan is not None:
        prefix[::12] = 0  # include the initial weight shift from rest
    # Alternate short step corrections and longer interventions at each type
    # of start, retaining a separate 0.20s of fully unassisted recovery.
    widths = np.where((np.arange(env.n)//2) % 2 == 0, 24, 48)
    horizon = int(env.lengths[WALK*len(LEVELS)])
    start = np.minimum(start, horizon - widths - 12 - prefix)
    baseline = _branch(actor, env, seed, start, prefix, widths, 0., energy, stop, keep_anchors=holdout,
                       settled_only=plan is not None)
    alternatives = [_branch(actor, env, seed, start, prefix, widths, blend, energy, stop, plan=plan,
                             settled_only=plan is not None)
                    for blend in (.25, .65)]
    winner = _select(baseline, alternatives)
    accepted = (winner >= 0).nonzero().flatten()
    lanes = accepted.cpu().numpy()
    report = dict(lanes=env.n, accepted_windows=len(lanes), from_rest_windows=int((start[lanes]==0).sum()),
                  stride_start_windows=int((start[lanes]>0).sum()), trained_frames=0, heldout_frames=0)
    report["windows_by_seconds"] = {str(ticks*env.dt): dict(tried=int((widths==ticks).sum()),
                                     accepted=int((widths[lanes]==ticks).sum())) for ticks in (24,48)}
    if not len(lanes) or (holdout and len(lanes) < 2):
        return None, None, None, report
    # Whole physical trajectories stay together, including the adjacent physics
    # frames of a given window. Rank splits separately within each start family.
    is_test = np.zeros(len(lanes),bool)
    if holdout:
        rng = np.random.default_rng(seed + 3)
        for stride in (False, True):
            for ticks in np.unique(widths):
                group = np.flatnonzero(((start[lanes]>0)==stride) & (widths[lanes]==ticks))
                if len(group)>1:
                    is_test[rng.permutation(group)[::4]] = True
        if not is_test.any():
            is_test[-1] = True
    samples = []
    for col in (0,1):
        options = torch.stack([row[4][col] for row in alternatives], 1)
        items = options[:,winner[accepted],accepted].transpose(0,1)
        valid = np.arange(items.shape[1])[None,:] < widths[lanes,None]
        samples.append((items[valid & ~is_test[:,None]], items[valid & is_test[:,None]]))
    train, held = tuple(item[0] for item in samples), tuple(item[1] for item in samples)
    report.update(trained_frames=len(train[0]), heldout_frames=len(held[0]),
                  accepted_clip_frame_range=[int((start[lanes]+prefix[lanes]).min()), int((start[lanes]+prefix[lanes]+widths[lanes]-1).max())])
    if not holdout:
        return train, None, None, report
    anchor_x, anchor_lane = baseline[5]
    reserved = anchor_lane.new_tensor(lanes[is_test])
    held_anchor = torch.isin(anchor_lane, reserved)
    anchors = (anchor_x[~held_anchor], anchor_x[held_anchor])
    report.update(anchor_frames=len(anchors[0]), heldout_anchor_frames=len(anchors[1]))
    return train, held, anchors, report


@torch.no_grad()
def reference_examples(env, stop):
    """Reconstruct the actor's ordinary inputs along the solved IK trajectory."""
    goal, active, desired, forces = (env.origin.new_tensor(a) for a in walking_plan())
    commands = recruitment_command(goal / env.pairs.span, desired)
    observations = []
    for first in range(0, len(commands), env.n):
        if stop():
            raise InterruptedError
        ticks = np.arange(first, min(len(commands), first + env.n))
        ids = np.arange(len(ticks))
        # The initial pose comes from a normal reset. Later states have the
        # previous command's activation, reference and contact observations.
        if first == 0:
            env.reset([0], [WALK], [0.])
        moving = ids[ticks > 0]
        frames = ticks[moving]
        if len(moving):
            env.reset(moving, [WALK]*len(moving), [0.]*len(moving), stride_frames=frames)
            pairs = env.pairs
            pairs.reference[moving] = env.origin.new_tensor(env.stride_starts.angles[frames-1])
            pairs.active[moving] = active[frames]
            _, _, pull = pairs.contraction(pairs.reference, pairs.active, *env.joint.unbind(-1))
            pairs.pull[moving] = pull[moving]
            env.force[moving, :env.rig.human] = forces[frames-1]
        observations.append(env.observe()[:len(ids)])
    return torch.cat(observations), commands


def collect_shared_gait(actor, rollout_env, args, seed, stop, *, standing, level):
    """Collect training examples independently of rollout and validation lanes."""
    from .marker_world import MarkerSimulator

    with torch.random.fork_rng(devices=[rollout_env.place] if rollout_env.shared else []):
        lanes = min(64, max(8, rollout_env.n))
        env = MarkerSimulator(rollout_env.device, lanes, args.backend, seed, args.noise)
        reference, commands = reference_examples(env, stop)
        examples, _, _, report = _gait_examples(actor, env, seed, stop=stop, energy=args.energy, plan=commands)
        env.walk_motion = None
        report["standing"] = standing.collect(actor, env, level, seed + 2**30, stop)
        report.update(recruitment_frames=len(reference), physical_replay_frames=0)
        if examples is None:
            return (reference, commands), report
        # Give exact inverse targets at least half the new replay slots.
        count = min(len(examples[0]), len(reference))
        rng = np.random.default_rng(seed)
        sample = rng.choice(len(examples[0]), count, replace=False)
        report["physical_replay_frames"] = count
        return (torch.cat((reference, examples[0][sample])),
                torch.cat((commands, examples[1][sample]))), report


def refine_gait(actor, env, seed, *, fit_steps, screen, stop, energy):
    """Return a physically screened student, evaluation report, and training replay."""
    if fit_steps < 1:
        raise ValueError("Gait supervision needs a positive fit budget")
    train, held, anchors, report = _gait_examples(actor, env, seed, stop=stop, energy=energy, holdout=True)
    if train is None:
        return None, report, None
    student = copy.deepcopy(actor)
    student.prior = _gait_prior(student, env)
    legs = leg_joints(env.rig)
    update, validation = _fit_readout(student, train, held, fit_steps, stop,
                                      legs + [env.j+i for i in legs], anchors)
    report.update(validation)
    if update is None:
        return None, report, train
    initial = screen(actor)
    channels, weight, bias = update
    best = None
    best_score = initial["score"]
    report["physical_screens"] = []
    for fraction in SCREEN_FRACTIONS:
        if stop():
            raise InterruptedError
        candidate = copy.deepcopy(student)
        # The deployed prior subtracts its neural anchor. Subtract the fitted
        # delta from this readout to add the correction only on walking targets.
        candidate.prior.anchor_weight[channels] -= fraction * weight
        candidate.prior.anchor_bias[channels] -= fraction * bias
        result = screen(candidate)
        report["physical_screens"].append(dict(fraction=fraction,
            heldout_action_rmse=report["heldout_action_rmse_by_fraction"][str(fraction)], validation=result))
        if (result["score"] > best_score and preserves_form(result["walk"], initial["walk"]) and
                landing_tier(result["walk"],result["standing_commands"]) >= landing_tier(initial["walk"],initial["standing_commands"])):
            best_score, best = result["score"], candidate
    return best, report, train
