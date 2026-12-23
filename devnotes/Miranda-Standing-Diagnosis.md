# Miranda | PPO control of equilibrium, muscle recruitment and stiffness

**Implementation brief for Codex · 23 December 2026**

Build a standing controller that can balance with the learned policy switched off. Give PPO three ways to change that behaviour. It can move the angle a joint tends to return to, recruit one muscle more strongly than its opponent, and increase or release co-contraction. Every applied joint torque must come from the simulated muscles.

Use `probe_stance.py` in `brace` mode as the reference implementation. It kept Miranda upright for eight seconds in 15 of 16 trials on both SwiftShader and the RTX 4090. The same start failed on both. That failure is the first useful recovery exercise.

**First deliverable.** Implement stages 0–3 in a fresh run directory. Demonstrate reference parity, a real PPO update and a matched recovery comparison. Stage 4 reduces effort. Stage 5 extends the same controller to a moving posture. Preserve the original checkpoint and the probe for comparison. This plan supersedes the earlier proposal to add 46 independent excitation residuals. The original actor remains available for replay.

## 0. Freeze the reference before changing the trainer

Run the following from the repository root. The default checkpoint is `training/runs/ppo-v3/cohort.pt`. Supply the original path as the optional positional argument if needed.

```bash
python probe_stance.py --mode champion
python probe_stance.py --mode brace --seconds 8 --paired --noise 1 --extra 4 --seed 713
python probe_stance.py --mode brace --seconds 30 --paired --noise 1 --extra 96 --seed 714
```

The last command is a proposed longer baseline with four saved and 96 extra starts, each tested twice. Keep the seed-713 batch order and size for regression. If the larger run needs splitting, pre-generate and index the same starts and noise streams across chunks. Keep the 100-start diagnostic separate from final held-out testing.

| Eight-second result | SwiftShader | RTX 4090 |
|---|---:|---:|
| Saved starts, zero noise | 4/4 | 4/4 |
| Saved starts, 1% noise | 4/4 | 4/4 |
| Extra starts, zero noise | 3/4 | 3/4 |
| Extra starts, 1% noise | 4/4 | 4/4 |
| Fourth extra start, zero noise, credited time | 6.667 s | 6.300 s |
| Largest horizontal COM offset on saved starts | 0.045 m | 0.045 m |
| Mean holding energy on saved starts, zero noise | 5,836.2 J | 5,836.3 J |

On the 4090 the knee sample fraction near or past the extension stop was 0% in the first second in all four groups. The full eight-second holding cost on the saved starts corresponds to about 730 W in this simulator's cost model, plus mechanical work. Neither an eight-second pass nor one successful noisy replay establishes long-term stability.

Regenerate the failing case with `np.random.default_rng(713).uniform(-.035, .035, (4, 2))[3]`. Its rounded reset input is `(0.02438738, -0.03257239)`. The first value is pitch in radians. The reset code multiplies the second by three to obtain angular velocity in rad/s. Log centre of mass (COM) relative to the initial station and the loaded feet, foot motion, left and right loads, pitch, roll, joint rates and applied torques. The 4090 reported a 1.093 m peak COM displacement in the failed group before termination. Record loss of stance separately from the existing fall flag.

## 1. Port the working muscle controller

Begin with a fixed heading and two feet on the ground. Use the probe's `static_bias`, `StanceTest.reset`, `feedback_excitation` and `forces` as the executable specification. Keep a separate legacy path so the original probe can still instantiate layout 6.

| Cadence | Operation |
|---|---|
| 15 Hz | Sample the raw PPO vector once. Hold its decoded targets for four environment ticks. |
| 60 Hz | Advance the modulation filters once. Construct the 46 voluntary excitations and draw one muscle-noise vector per lane. |
| 180 Hz | For each of three feedback intervals, update the COM filter, add reflexes to the same noisy voluntary command, update activation and forces, step the world, then read sensors. |
| 8 physics substeps per feedback interval | Retain the current Hotfish settings, equivalent to 1,440 integration substeps per simulated second. |

### Reset and preload

Keep `q0` as the physical neutral angle from `Geometry`. Use `q_nom = 0` for the standing bind pose in joint coordinates, including the shoulders. The moving equilibrium reference `q_ref` starts at `q_nom`. Changing it must leave physical muscle strain, length, passive tension, hinge limits and collider geometry intact.

Compute `tau0` once from the bind-pose masses, centres of mass and axes using `static_bias`. The estimate places half the vertical support load on each midfoot at the fore–aft COM coordinate. It supplies an excitation bias only. Hotfish supplies all actual ground forces.

```python
x_nom = -(q_nom - q0) @ S
L_nom = torch.exp(-(x_nom[..., ::2] / 0.60).square())
d0 = tau0 / cap / L_nom
u0 = 0.5 + 0.5 * torch.stack((d0, -d0), dim=-1).flatten(-2)
```

Check feasibility before training. Set activation to `u0` on reset, zero the policy offsets and filtered COM velocity, read the reset pose and compute consistent tension at `dt=0`. Reset only selected lanes. Preserve all controller state in surviving lanes. A tilted start must retain the tilt and lateral disturbance.

### Intrinsic force and stiffness

Move the calculation into one production implementation of `muscle_step`. Retain the activation time constant, passive curve, caps, torque mapping and speed sign convention. Use `q_ref` only in the active stretch term. The per-muscle factors use the same order as the muscle columns of `S` and `C`.

```python
a = a + (-math.expm1(-dt / 0.0607304264)) * (u.clamp(0, 1) - a)
x = -(q - q0) @ S
v = -qd @ S
x_ref = -(q_ref - q0) @ S
length = torch.exp(-(x / 0.60).square())
speed = 1 + 0.35 * speed_scale * torch.tanh(v / 2)
stretch = 1 + gain * torch.tanh((x - x_ref) / 0.02)
active = a * length * speed * stretch
passive = 1.6 * torch.relu(x - 0.25).square()
raw_torque = (active + passive) @ C.T
motor_command = (raw_torque / cap).clamp(-1, 1)
```

| Hinge family | Stretch gain, final value | Speed scale |
|---|---:|---:|
| Spine pitch, spine roll, hip abduction, hip pitch, knee | 0.55 | 1.00 |
| Spine twist | 0.22 | 1.00 |
| Hip rotation | 0.1375 | 0.35 |
| Ankle pitch (`foot`) | 0 | 0.12 |
| Ankle roll | 0.055 | 0.12 |
| Toe | 0.0825 | 0.12 |
| Shoulder, upper arm, forearm | 0.275 | 0.25 |

Use the probe's multiplication order for regression. Its `0.55` factor is already included in the table. Never apply the stretch term twice. Never add a direct spring, joint-position motor, corrective torque, pinned pelvis or artificial support.

### Balance feedback

For the initial parity test preserve the exact probe coordinates. Use `x = com_x`, `y = com_y - bind_com_y` and the existing heading-frame COM velocity filtered with `lerp_(velocity, 0.18)` at 180 Hz. Keep the same sign in both ankle pitch pairs and mirror the other two corrections. In the table `sat(z, r)` clips to `[-r, r]`.

| Pair | Left difference | Right difference | Reserved range R |
|---|---|---|---:|
| Ankle pitch | `-sat(7*y + 2.5*vy, .45)` | Same | 0.45 |
| Ankle roll | `sat(6*x + 3.5*vx, .32)` | Opposite | 0.32 |
| Hip abduction | `sat(3*x + 1.5*vx, .32)` | Opposite | 0.32 |
| All other pairs | 0 | 0 | 0 |

For each reflex difference `r`, add `r/2` to the positive muscle and subtract `r/2` from the negative one. Clamp final excitation to [0, 1]. Replace the legacy spine and ankle corrections in this mode. Rebuild from the tick's voluntary command at each feedback interval so corrections cannot accumulate across substeps.

**Pass condition.** Compare the port with the probe at equal batch size, device, initial state and noise. Check preload, first-tick excitations, filtered velocity, forces, torque and joint state before comparing long trajectories. Start with 1e−5 absolute tolerance on short tensor checks. Report the first divergence and compare with repeat-run variability. Expect the same four saved starts to reach eight seconds. Retain the hard case even if the exact fall time changes.

## 2. Teach PPO three controls

Use a shared actor trunk with three output blocks. Keep the 23 hinge axes, 46 muscle states and 23 motor commands. For standing, expose **32 learned values**. This is a proposed first experiment. Every output should have a measurable effect.

| Raw slice | Meaning | Count | Initial range around baseline | Filter time constant | Maximum change per second |
|---|---|---:|---:|---:|---:|
| `0:10` | Equilibrium offset Δq | 10 | ±0.020 rad | 120 ms | 0.20 rad/s |
| `10:22` | Differential recruitment Δd | 12 | ±0.040 | 40 ms | 1.00/s |
| `22:32` | Co-contraction Δc | 10 | ±0.15 | 100 ms | 0.75/s |

Construct two ordered index arrays from the current hinge names. Preserve their explicit order in the checkpoint.

- `I` contains `spine05`, `spine_roll`, then `hip_abduction`, `upperleg01`, `lowerleg01`, `ankle_roll` for .L followed by the same four for .R.
- `D` contains all of `I` followed by `foot.L` and `foot.R`. All other joints retain their braced reference, recruitment bias and common drive.

Ankle pitch has zero stretch gain in the working probe. Moving its equilibrium would have no effect. Give it differential recruitment and balance feedback. Add pitch stiffness and equilibrium outputs only after a separate low-gain stability sweep. Keeping the arms and remaining axes at their baseline still allows them to move physically.

### How the three controls interact

Let `d = u_positive - u_negative` and `c = (u_positive + u_negative)/2`. The activation filter makes the realised values lag these commands. For a symmetric pair at rest after settling, with no passive load, the active torque is

```text
tau = cap * L(q) * [d - 2*c*gain*tanh(s*(q - q_ref)/0.02)]
```

Here `s` is the positive strain slope per radian. At `q = q_ref`, changing `d` changes torque directly. Raising `c` increases resistance to displacement in either direction. Moving `q_ref` shifts the centre of that restoring response. Under gravity or unequal drive, the loaded equilibrium can differ from `q_ref`.

Stiffness must come from co-contraction. Fix the muscle gain curve and charge both pulls to the effort model. Do not give PPO a free multiplier on spring strength. At the knee near bind, local stiffness is about `1540*c` N·m/rad. At 50% tone, a 0.01 rad reference shift produces about +7.7 N·m at the original angle. Raising `d` by 0.04 gives +5.6 N·m at the reference. These controls can partially substitute for each other. Keep the reference slower than recruitment, record both and run the ablations in stage 3.

### Reference decoder

The code below assumes PyTorch tensors on the simulation device. The raw action `z` and previous filtered offsets `f` have shape `[B, 32]`. Inputs `q_nom`, `d0`, `R`, `lo` and `hi` broadcast to `[B, 23]`. Supply `I` and `D` as long index tensors. Build the per-channel `alpha` and `step_limit` once from the table using `1 - exp(-DT / time_constant)` and `DT * maximum_rate` at `DT = 1/60`. The three scale factors are proposed tuning values. In production, allocate the index arrays, constants and scatter buffers once on the correct device.

```python
def target_offsets(z):
    q, d, c = torch.tanh(z).split((10, 12, 10), dim=-1)
    return torch.cat((0.020*q, 0.040*d, 0.15*c), dim=-1)


def tick(target, f, alpha, step_limit, I, D, q_nom, d0, R, lo, hi):
    # Absolute targets. Holding a constant action cannot integrate without bound.
    f = f + ((target - f) * alpha).clamp(-step_limit, step_limit)
    dq, dd, dc = f.split((10, 12, 10), dim=-1)
    zeros = f.new_zeros((f.shape[0], 23))
    q_ref = (q_nom + zeros.index_copy(1, I, dq)).clamp(lo + 0.02, hi - 0.02)
    d = (d0 + zeros.index_copy(1, D, dd)).clamp(-1 + R, 1 - R)
    lower = 0.5 * (d.abs() + R)
    c = (0.5 + zeros.index_copy(1, I, dc)).clamp(lower, 1 - lower)
    u = torch.stack((c + 0.5*d, c - 0.5*d), dim=-1).flatten(1)
    return f, q_ref, u
```

The bound on `c` reserves room for the largest reflex in either direction before external noise. Log projections, post-noise clipping and motor saturation separately. Keep the paired order positive then negative. Require `q_nom` to be inside the stop margin and `abs(d0) + R <= 1`. Fail the fixture visibly if a new rig violates those assumptions. Avoid silently changing the resting pose.

At every decision compute `target_offsets(z)` once. Run `tick` four times, once per 60 Hz tick, and hold the resulting `q_ref` during the three feedback intervals of each tick. Run `perturb_excitation` on the 46 entries of `u` once per tick, before adding the reflex. Preserve the original noise generator and grouping. Keep activation dynamics at 180 Hz. The reference can change without any instantaneous change in physical strain. Limit its slew and track commanded reference motion because fast shifts could inject energy.

**Zero-action contract.** From reset, `z = 0` at every decision must reproduce the braced controller, including its static support bias, feedback and the matched noise stream. After a previous nonzero action, zero means return smoothly to baseline. A comparison run must reset the filters before it starts.

### Acceptance tests before PPO

1. With reflexes and noise off, set zero joint speed and equal settled activations. Measure `K = -(tau(+ε) - tau(-ε))/(2ε)` at the knee with `ε = 0.001` rad. With equal activation and no passive load, check the sign at both displacements and verify that changing the centre moves the zero crossing.
2. Sweep `d` at fixed `c` and `q = q_ref`. Check torque sign, the +5.6 N·m example, and the sum of the voluntary pair. Sweep `c` at fixed `d`. Check rising stiffness without a torque change at the reference. Verify that commanding common activation costs holding energy.
3. Test one nonzero action channel at a time and confirm joint, side, sign, rate cap, and decay. Test extreme inputs and maximum positive and negative reflexes on all hinges. All pre-noise excitations must stay in range.
4. Reset a subset of lanes after nonzero modulation. Verify that selected lanes recover the reference preload and surviving lanes match an uninterrupted control run. Observation reads and critic evaluation must never advance filters.

| Equal knee activation | Original stiffness | Braced stiffness | Braced torque at +0.05 rad |
|---:|---:|---:|---:|
| 0.00 | 0 | 0 | 0 N·m |
| 0.25 | ≈0 | 385 N·m/rad | −17.8 N·m |
| 0.50 | ≈0 | 770 N·m/rad | −35.6 N·m |
| 0.75 | ≈0 | 1,155 N·m/rad | −53.4 N·m |

**Reference calculation checked.** On the checkpoint geometry, the decoder above reproduced the probe preload exactly at zero input. Single-channel checks covered all 32 indices. A CPU tensor test applied 8,192 extreme action vectors over 90 filter ticks with both reflex signs and stayed within the deterministic excitation bounds. The knee calculation returned +7.674 N·m for the reference shift and +5.600 N·m for the recruitment change. These tests cover the equations. Full trainer integration, the 30 s benchmark and training results remain to be demonstrated.

## 3. Integrate PPO and learn recovery

### Code changes

Use one shared interface for training, assessment and rendering. For example, `env.set_action(raw)` stores the target for the current decision and `env.step_control(...)` advances one 60 Hz tick, including the filter and noise. Keep `Standing.step(excitation)` available for the probe and legacy callers. The environment owns the controller state for each lane. The actor and critic remain stateless.

| File or function | Implementation requirement |
|---|---|
| `training/muscles.py` | Add the versioned stretch law and speed scales. Retain old behaviour when the old layout is loaded. Test torque, stiffness, velocity signs and saturation outside the renderer. |
| `training/body.py` and a new `training/control.py` | Keep `Body.actions == 46` for muscle state. Add a separate ordered `action_spec`. Own the 32 filtered offsets, held targets, preload, reference, COM filter and diagnostics. Integrate with `Standing.reset`, `observe`, `forces` and `feedback_excitation`. Account for the base constructor calling `reset`. |
| `training/ppo.py` | Derive actor width, action names and `log_std` from the policy spec. Keep physical muscle names separate. Add controller features to the observation layout. Fail on an inconsistent observation width instead of silently normalising all inputs. |
| `training/collection.py` and `ppo.rollout` | Replace the direct sigmoid on the new path with the shared interface. Sample one Gaussian vector at each decision in collection. Evaluate the raw mean in assessment. Preserve grouping for matched 46-muscle noise. |
| `training/learn.py`, `cohort.py` and settings | Start with one trainable member, standing only, no protected slot, no evolution. Bypass `recruitment_offsets` and `run_ppo.propose`, which assume paired muscle logits. Prevent legacy configuration files from re-enabling crouch or changing the trial silently. |
| `training/preview.py` and `replay_muscles.py` | Load the controller from the checkpoint layout before loading `state["best"]`. Route preview and replay through the same decoder and tick function. Add a switch to compare a reset zero-action run and the learned mean on identical starts. |

**Observations.** Keep the existing proprioception and contact channels. Append the 32 current filtered offsets in action order, the two filtered velocity components and two COM position errors used by the reflex. That gives 280 inputs for the current 244-input standing rig before adding task commands. Rescale offsets by their per-channel ranges before normalisation so small values survive the existing variance floor. Freeze normalisation during collection and assessment. Keep binary selectors unnormalised. If a target varies within a decision or an extra state variable affects future control, expose that state as well.

**PPO probability.** Zero the final actor weights and bias on the new path. Skip the legacy −1 bias and crouch `initial_excitation` override. Start each raw log standard deviation at −2.5, about 0.082 before `tanh`. The mean policy then reproduces the reference. Training samples still explore. Store the sampled Gaussian vector, its old log probability and the observation that generated it. Compute the PPO ratio on that same raw vector, before the bounded decoder, independent noise and reflexes. Exclude inactive dimensions from sampling, log probabilities and entropy. Log dispersion by block. Check ratio 1 before the first optimiser step on a frozen batch.

**Checkpoint compatibility.** Use a fresh run directory such as `training/runs/impedance-v1`. Give this controller its own dynamics and action schema, for example layout 7. Save joint order, ordered policy channels, muscle order, observation spec, all gains, ranges, filter constants, reference pose, bias rule, controller rates, reward settings and normalisation. Reject incompatible resumes in `validate_cohort`. Preserve the layout 6 actor's 46-logit sigmoid replay. Continue the current fresh-episode resume convention unless all simulator and per-lane controller state are restored together.

### Training objective

Use the existing 64-decision collector, 15 Hz policy, one learner and one standing task. Retain terminal handling, timeout bootstrapping from final observations and selective resets. Start with the existing network and compare capacity only after measuring learning. At 15 Hz a 64-decision block lasts 4.27 s. Let continuing lanes cross block boundaries so the learner encounters the late failure.

1. **Verify the pipeline.** Run the zero-action controller, deterministic initial actor and an exploratory rollout. Confirm zero-action parity before the first update. Verify a finite update and replay the saved actor from a fresh reset. Confirm that matched disturbances remain identical after loading.
2. **Learn recovery.** Use random starts, mirrored lateral disturbances and fore–aft disturbances. Mix easy trials with recoverable failures. Start with reset disturbances already supported by the simulation. Then add timed external test impulses to the pelvis, with the same application point, direction, impulse and time for every compared policy. Record physical impulse in N·s. Keep disturbance injection separate from actuation. Never reveal a future random push to the policy.
3. **Compare against the hand-built controller.** Use the same stage-1 controller with zero modulation, the trained mean, and three runs with one learned block set to zero from reset. Compare the original champion separately on its original dynamics. Report the number of unique starts and replicate seeds. Keep regression, model selection and final test seeds disjoint.

Retain the existing fall/timeout distinction in GAE. A real fall has no bootstrap. A live artificial time limit bootstraps from the final pre-reset observation and ends the trace. Ordinary live collection boundaries preserve the world state and bootstrap the value.

Setting `energy_weight=0` alone leaves the activation penalty and neutral-angle reward in `Standing.task_reward`. Replace those terms in this task. Use an externally commanded pelvis height and torso orientation. A policy must never improve tracking reward simply by moving its own `q_ref`. The following is a proposed starting objective for quiet stance. Angles use radians, distances metres and speeds m/s.

```python
def score(e, scale):
    return torch.exp(-(e / scale).square())

quality = (0.25 * score(torso_tilt, 0.18)
           + 0.20 * score(height_error, 0.06)
           + 0.20 * score(horizontal_com_error, 0.08)
           + 0.15 * score(horizontal_com_speed, 0.25)
           + 0.10 * supported.float() * score(loaded_foot_slip_speed, 0.08)
           + 0.10 * (1 - near_stop_fraction))
task_rate = 0.5 + 0.5 * quality
```

Anchor horizontal tracking to the original station so the target cannot slide with the feet. Use the norm of horizontal errors, load-weighted sole speed and the fraction of controlled joints within 0.02 rad of a stop or beyond it. Give the slip term zero credit when unsupported. Use a calibrated settled height and torso orientation. Integrate `DT * task_rate` once per surviving tick. Keep the existing standing fall criteria and apply the −2 terminal event exactly once in the collector. Mask the remaining ticks of that held action. Use zero effort weight during initial recovery. Log the actual return separately from evaluation metrics. Update `series_assessment` and champion selection to use the new task measures.

**Initial success criteria to validate.** For a timed push, measure the first time after the impulse at which COM error is below 5 cm, horizontal speed below 0.10 m/s and torso tilt error below 0.12 rad for a continuous 0.5 s. Count falls and failures to recover by the time limit. Report median recovery time among successes alongside the failure rate. Compare standing success, loaded-foot slip, time at joint stops and energy per second. Promote a learner only if it improves recovery on independent disturbances without worsening quiet stance. As a first release target, aim for 95 of 100 previously unused 30 s quiet stands per noise condition. This target still needs testing.

## 4. Learn when to relax

Once recovery improves, archive that policy and introduce effort pressure gradually. Measure the existing `work_j` and `hold_j` separately. For example, ramp `energy_weight` from 0 to 0.05 and then 0.10 points/kJ, retaining the current per-tick cap and logging its activation rate. Check that the trainer, preview and selection all use the intended settings. Compare power over matched successful holds to prevent early falls from appearing economical.

Look for a reduction in common drive during quiet standing, a transient increase under load and release after recovery. Plot or log requested versus realised pair averages, drive differences and reference motion by joint. If the actor substitutes rapid shifts of `q_ref` for recruitment, tighten its rate cap or penalise reference motion. If directional drive permanently replaces posture shifts, test a small penalty on sustained offsets. Keep a change only when a matched ablation supports it.

## 5. Extend standing to purposeful movement

Keep the working double-support fixture available. Introduce each change behind a separately tested configuration.

- **Crouch and rise.** Add a continuous target pelvis height and target rate. Start with a slow 5 cm descent, hold, then rise. Supply a feasible nominal pose and matching support bias as functions of target height. Compute the bias from the new pose and support geometry. Reusing the bind-pose calculation unchanged at depth is inadequate. PPO still modulates all three controls about that moving baseline. Score actual height, steadiness and return to standing. Increase toward 25 cm when controlled. Revisit height-based termination before deep squats.
- **Stepping and walking.** Express COM error and velocity in the same heading frame. Move the reference with commanded travel, allocate stance feedback to loaded feet and suppress unsupported ankle corrections in flight. Verify yaw invariance, lateral load transfer, one-foot support, a step and a stop. Preserve valid flight for running.
- **Manipulation.** Expand the indexed controller to the remaining joints when the task needs them. Train load-dependent bracing while reaching, lifting and carrying. Evaluate object motion and balance together. Keep the physical muscle route and test new axes before adding policy outputs.

## Handoff checklist

Return the code changes, test commands, software revision, configuration, seed lists, benchmark table and one replay of the difficult seed with and without modulation. Track actual elapsed collection and evaluation time, sample counts, policy KL and clipping, action dispersion, episode termination reasons and controller saturation. Append results to a run log independent of the checkpoint's rolling loss window. Mark tests skipped or blocked and distinguish measured results from proposed settings.

## Appendix | Evidence from the original run

The saved cohort is at generation 845. Champion 11's saved actor is from generation 840. With 1% excitation noise and a 30 s limit, the checkpoint reports **1.321 s standing** and **1.454 s crouching**. The two environments use different fall conditions. Crouch survival alone says nothing about depth held or ability to rise.

| Observation | Implication |
|---|---|
| Four learners, six standing and six crouching lanes, 64 decisions per lane | One member receives 768 decisions per global update, 384 per task. The champion has 101 direct updates since it was spawned and inherited its parent's parameters. |
| Latest block has 22 standing falls, 20 crouching falls, zero invalid simulation states and zero reported torque saturation | The observed failures are physical falls. The latest block belongs to a learner and is separate from champion evaluation. |
| The last update has approximate KL 0.00583, clip fraction 0.0703 and critic explained variance 0.770 | The optimizer is making updates. These metrics cannot establish improved balance. |
| Collection took 30.39 s and optimization took 0.090 s for that block | Profile simulation, data transfer and assessment separately. These numbers exclude the evaluation overhead. |
| Only one loss entry survives in a window of 100 | The checkpoint cannot reconstruct the overnight learning curve. `validate_cohort` can clear history during physics or reward migration while preserving the generation counter. |

These results come from the supplied checkpoint. The comparisons below use the standalone probe. To repeat the other modes, replace `--mode champion` in the first command with the desired mode name.

For a local comparison with exact hand observations, add `--asset` to use `app/assets/miranda.blend`. By default the probe reconstructs bind landmarks from the saved geometry and checks the rebuilt rigid bodies, masses, inertias, axes and limits against the checkpoint. It estimates the wrist 75% of the way from the elbow to the base of the middle finger. This affects the policy's hand observations. The hand-built controller ignores them.

The SwiftShader experiment used Hotfish 1.3.2 on SwiftShader Vulkan, with PyTorch 2.10 on the CPU. The training checkpoint records CUDA. Allow for numerical differences with different batch sizes, hardware or wrist observations. A fall on tick `n` earns `(n - 1) / 60` seconds, as in `ppo.rollout`. An episode reaching the time limit gives a lower bound on survival.

### Controller comparison on SwiftShader

These trials use the same four saved starts, no added noise and the original standing fall test. Only the two actor modes use the learned weights. The first three rows retain the existing spinal and load-weighted ankle reflexes. The last three use the experimental reset and controller.

| Probe mode | Change | Mean credited time |
|---|---|---:|
| `constant` | Hold all voluntary excitations at 0.25 | 0.379 s |
| `champion` | Replay the best saved actor | 1.325 s |
| `quiet-feet` | Replay the same actor with 10% of the original velocity gain at ankle pitch, ankle roll and toe hinges | 1.292 s |
| `no-stiffness` | Remove the stretch term from the experimental controller | 0.779 s |
| `no-lateral` | Remove the lateral ankle and hip correction from the experimental controller | 3.292 s |
| `brace` | Use the full experimental standing controller | 8.000 s, all four reached the cap |

The velocity-gain change reduced RMS ankle rate from 6.38 to 0.91 rad/s and mean absolute joint work from 180 to 83 J during the first second. This addresses high-frequency motion and energy cost. Survival stayed close to 1.3 s. The RMS combines both ankles and both axes, sampled once per 60 Hz tick.

With fore–aft feedback alone, the first start reached 46 cm of lateral centre-of-mass displacement at 2.5 s while fore–aft error was still about 2 cm. The additional hip and ankle correction specifically addresses that sideways fall.

### What the champion learned

In the first second of the four-start replay, 92.5% of knee samples were within 0.02 rad of the extension stop or beyond it. Both knees reached that band by tick four on all starts in a separate trace. In the first start the spine approached its twist stop at about 0.25 s and the left hip approached its rotation and abduction stops around 0.4 s. These are compliant stops. An angle can overshoot its limit even when the motor command never saturates.

The goal sensitivity test toggled only the two goal bits in each live standing observation, leaving every physical input unchanged. Across 82 decision states, the champion's mean absolute change in excitation was **0.00206** on a 0–1 scale. This measures the immediate goal response on those states. It does not exclude larger differences elsewhere or differences amplified over time.

`collection.py` samples a Gaussian in each of 46 logits every 1/15 s. The latest reported mean standard deviation was 0.405, close to the initial 0.407. Around the upright reset, sampling the champion mean using its member's saved exploration scale gave about **0.075** mean per-muscle excitation standard deviation. This is separate from the 0.01 noise added at 60 Hz. Evaluation uses the actor mean, so turning off exploration alone cannot repair the saved controller.
