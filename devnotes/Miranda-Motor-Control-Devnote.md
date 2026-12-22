# Miranda | Musculoskeletal control and motor learning

**Development note for Codex · 22 December 2026**

Miranda should be able to lower herself, reach for an object, stand up carrying it and walk away in one continuous simulation. Every motion must come from the same muscles, joint constraints, contacts and gravity. The command can change at any time.

## First implementation pass

**Start with Stage 1 on the existing 13 hinges and 26 muscles.** Deliver a tested muscle model, integrate it into both posture tasks, and demonstrate the change in available torque. Keep the skeleton, PPO architecture, policy rate and task reward formulas fixed for this comparison. Treat changes to effort accounting as a separate measurement.

Work from the Miranda checkout. Read `training/README.md` and inspect the current branch before editing. This note describes the reviewed snapshot. Use the named functions to locate equivalent code if they have moved. Preserve Hotfish, PyTorch, GPU sharing, CPU tensor support, the Blender preview and existing saved runs.

| Stage | Deliverable | Evidence to collect |
|---|---|---|
| 1 | One muscle model for every task | Signed torque curves, activation timing and load tests |
| 2 | Three-dimensional balance and contact sensing | Lateral foot placement, heading invariance and single support |
| 3 | Reliable PPO collection and evaluation | Equal sample budgets, correct returns and reproducible comparisons |
| 4 | Continuous posture control | Stand, lower, hold and rise under changing commands |
| 5 | Muscle coordination and reference motion | Feasible torque tracking and a comparison with direct excitation |
| 6 | Walking and running | Foot placement, speed, turns, braking and recovery |
| 7 | Manipulation and combined actions | Reach, push, grasp, carry and release under load |

The proposed parameters and performance targets are engineering starting points. Record changes and their measured effects. Keep each stage independently testable.

## Stage 1 — Build the musculoskeletal model

### 1.1 Reproduce the limitation

In `training/body.py`, `Standing.step` combines a small voluntary drive with a strong spring towards a reference angle. `Crouching.reflex_target` moves that reference for the legs. At zero angular velocity, the fixed-reference joints lose the ability to command torque farther from neutral beyond approximately `drive / (1.1 × stiffness)` radians. The standing hip and knee reach that point at 5.2°, the elbow at 14.9°.

The two existing-model columns come from the current command calculation. At each fixed joint angle and zero speed, vary both settled activations independently from 0 to 1 in steps of 0.01, giving 10,201 pairs. Positive torque increases the rig's signed angle.

| Joint and angle | Existing standing, N·m | Existing crouch, N·m | Proposed model, N·m |
|---|---:|---:|---:|
| Knee 0° | −28.00 to +28.00 | −140.00 to +140.00 | −140.00 to +140.00 |
| Knee +30° | −140.00 to −112.00 | −140.00 to +140.00 | −135.80 to +135.80 |
| Knee +90° | −140.00 to −112.00 | −140.00 to +140.00 | −107.35 to +105.51 |
| Elbow −30° | +4.47 to +13.27 | +4.47 to +13.27 | −21.34 to +21.34 |
| Elbow −90° | +17.60 to +22.00 | +17.60 to +22.00 | −16.58 to +16.87 |

The proposed column was computed separately using the PyTorch function below, testing the two opposite extreme activation pairs. For these independent pairs and fixed joint state, torque is affine in settled activation. Those two corners give the extrema. All columns exclude gravity, inertial coupling and contact reactions. **Bidirectional torque is necessary for this test. Holding a real load is a separate test.**

A second regression case uses a straight knee and settled activations `(0.30, 0.20)`. Standing currently commands +2.8 N·m and crouching +72.8 N·m. The proposed model gives +14.0 N·m in either task, with reflexes disabled.

If the companion `probe_actuators.py` is available, place it beside `training/` and capture the baseline before changing `Standing.step`.

```bash
conda run --no-capture-output -n 3.14 python probe_actuators.py --sweep > torque-before.csv
```

The companion uses synthetic landmarks and intercepts the first motor command. It depends on the old class internals. Build a new test against the pure function below so the repository remains self-contained. Without the companion, the table and activation grid above are sufficient to reproduce the comparison.

### 1.2 Define muscle geometry and strength

Create `training/muscles.py` with a tensor-only model that can be imported without Hotfish, the Blender asset or a graphics device. Separate immutable muscle parameters from per-environment state. Keep the existing interleaved action order. Label each muscle by the sign of its joint torque, since elbow flexion and knee flexion have different signs in this rig.

For batch size `B`, joint count `J` and muscle count `M`, use row-major batches.

| Quantity | Shape | Meaning |
|---|---|---|
| `q, qd` | `[B,J]` | Angle in rad and angular speed in rad/s |
| `q0, cap` | `[J]` | Neutral angle and positive motor limit in N·m |
| `u, a` | `[B,M]` | Excitation and activation in [0, 1] |
| `S` | `[J,M]` | Signed moment arm divided by optimal length, per radian |
| `C` | `[J,M]` | Signed moment arm times maximum isometric force, in N·m |
| `e, v` | `[B,M]` | Relative length change and its rate in s⁻¹ |

For muscle length `L_m`, define `R[j,m] = −∂L_m / ∂q_j`. A positive entry means positive joint motion shortens that muscle. The physical relations are `S = R / Lopt`, `C = R × Fmax`, with per-muscle scaling, and `tau = force @ R.T`. The current rig supplies ratios and torque capacities, so start with normalized forces. Physical lengths and forces cannot be identified separately from those two inputs.

Initially `M = 2J`. Set all off-pair entries to zero. For each joint `j`, initialize the two columns `2j, 2j+1` as follows.

```text
S[j, pair] = (+strain_per_rad[j], −strain_per_rad[j])
C[j, pair] = (+cap[j],            −cap[j])
q0[j]      = neutral[j]
```

Build these tensors once per device and dtype. Derive action counts from the muscle table. A later muscle crossing two joints uses one column with multiple nonzero entries. For that column, ensure `C[j,m] / S[j,m] = Fmax[m] × Lopt[m]` across every spanned joint. This preserves the relationship between joint work and muscle shortening.

### 1.3 Implement the reference calculation

This function is a differentiable starting model with a rigid tendon approximation. The curve widths, velocity gain and passive threshold are tunable. They have no claim to anatomical calibration. Positive `v` means lengthening. The passive term begins at 25% extension. Keep its contribution separate from active force.

```python
import math
import torch

def muscle_step(q, qd, a, u, q0, S, C, dt, T=0.0607304264):
    alpha = -math.expm1(-dt / T)
    a1 = a + alpha * (u.clamp(0, 1) - a)
    e = -(q - q0) @ S
    v = -qd @ S
    fL = torch.exp(-(e / 0.60).square())
    fV = 1.0 + 0.35 * torch.tanh(v / 2.0)
    passive = 1.6 * torch.relu(e - 0.25).square()
    active = a1 * fL * fV
    tau_raw = (active + passive) @ C.T
    return a1, e, v, active, passive, tau_raw
```

Use a scalar `dt` in seconds. The initial `T` reproduces the old `lerp(..., 0.24)` after 1/60 s at constant excitation. At 180 Hz the increment fraction is approximately 0.08742. Applying 0.24 three times per tick would substantially speed up activation. Test asymmetric rise and decay constants later.

For a minimal CPU test use the knee and elbow in that order, with both neutral angles zero. This fixture exercises the first and last pairs of columns without importing any of the trainer.

```python
q = torch.deg2rad(torch.tensor([[90., -90.], [90., -90.]]))
a = torch.tensor([[0., 1., 0., 1.], [1., 0., 1., 0.]])
S = torch.tensor([[.2, -.2, 0., 0.], [0., 0., .2, -.2]])
C = torch.tensor([[140., -140., 0., 0.], [0., 0., 22., -22.]])
tau = muscle_step(q, torch.zeros_like(q), a, a, torch.zeros(2), S, C, 1/180)[-1]
expected = torch.tensor([[-107.35, -16.58], [105.51, 16.87]])
torch.testing.assert_close(tau, expected, atol=0.01, rtol=0)
```

### 1.4 Integrate the same model into both tasks

1. **Move actuation into a shared step.** Replace the `drive`, fixed-angle spring and per-task setpoint calculation in `Standing.step`. Remove the crouch override. Keep task selection in command generation, rewards and termination. With the same complete state, excitation and feedback inputs, a task label change alone must leave motor output unchanged.
2. **Keep the clocks explicit.** Initially hold PPO targets for four 60 Hz ticks. Sample configured excitation noise once per 60 Hz tick. Run activation and muscle forces at 180 Hz with current `q, qd`. Retain four Hotfish integration substeps per feedback interval. Training and preview must use the same order.
3. **Keep feedback separable.** Provide an isolated mode with reflexes off. Route any retained spinal, stretch or balance feedback through bounded excitation before activation. Log its contribution. Remove any second route that commands torque directly. Equal coactivation increases damping in this model. The symmetric curves give zero first-order elastic stiffness at neutral. If stiffness control is needed, add a separately tested, bounded stretch response with an adjustable reference and gain.
4. **Apply motor limits once.** Compute `cmd = (tau_raw / cap).clamp(-1, 1)` for the current normalized Hotfish motor interface. Send `cmd` through `apply_torque`. Use `cmd * cap` for the existing joint-work estimate. Verify signs and scale with a single free hinge. Record raw demand and saturation frequency.
5. **Update observations and effort accounting.** Expose `e` and normalized total pull `active + passive` through the existing strain and tension channels. Pull can exceed one. Revise the old bounded-tension assertion accordingly. Log active and passive contributions separately. Retain absolute joint work as a diagnostic. For initial comparisons, report the old `HoldingCost` alongside an active-only effort measure and run a zero-energy-weight control. The old unsupported-arm gravity estimate will be unreliable once a hand rests on a surface.
6. **Protect old experiments.** In `ppo.py` and `learn.py` include dynamics, muscle parameters, channel names and order, policy rate, reward version and observation schema in checkpoint compatibility checks. A matching tensor width alone is insufficient. Check both `load` and `initialize_cohort`, including automatic imports from `controller.pt` and `.npz`. Start in a fresh run directory. Leave older files intact. Explicit weight transfer may copy matching channels, but reset optimizer state, evaluations and ranking history when semantics change.

### 1.5 Verify before tuning PPO

Add `training/test_muscles.py` and a CPU sweep entry point such as `python -m training.probe_muscles --sweep`. Generate a CSV containing joint, angle, minimum and maximum torque, capacity and saturation. Test both sides. The original diagnostic sampled only the left side.

| Check | Proposed acceptance criterion |
|---|---|
| Signs and scaling | At neutral, one fully active muscle and its silent antagonist yield the expected signed capacity. Equal activation produces zero net torque for a symmetric pair. |
| Useful motion | Both signs available with at least 20% of capacity each way at knee +90°, hip −60° and elbow −90°. Confirm the table to 0.05 N·m for the supplied parameters. Sweep the full configured limits and report weak regions. |
| Time and state | One 60 Hz update and three 180 Hz updates agree on final activation within 1e−6 for fixed input. Resetting one lane leaves all other lanes unchanged. |
| Physical consistency | Before clipping, verify `sum(tau_raw * qd) = −sum(force * Ldot)` per lane. For normalized pulls use `force * Ldot = pull * v * (Fmax × Lopt)`. Exercise a synthetic two-joint muscle. |
| Numerical behaviour | Finite outputs and gradients for valid states. Check the velocity sign, passive threshold, positive lengths and CPU/CUDA agreement. Avoid batch-wide host synchronization inside the feedback loop. |
| Task invariance | Run identical frozen inputs through both task wrappers, including the straight-knee regression. Confirm the same motor commands and next activation. |
| Loaded hinge | On an isolated elbow at −90° apply known external loads of ±5 N·m in separate trials. Use a bounded feedback controller to hold within 5° for 2 s after settling. Log errors and saturation. Include gravity in the required torque or disable it explicitly for this fixture. |

Run from the project root. The first two commands target the new entry points. Use a unique run directory for each smoke test.

```bash
conda run --no-capture-output -n 3.14 python -m unittest training.test_muscles
conda run --no-capture-output -n 3.14 python -m training.probe_muscles --sweep > torque-after.csv
conda run --no-capture-output -n 3.14 python -m unittest training.test_standing
conda run --no-capture-output -n 3.14 python -m training --headless --device auto \
  --target standing --target crouch --num-envs 12 --generations 2 \
  --run-dir training/runs/muscles-v1-smoke
```

**First-pass handoff.** Report files changed, test results, the before/after torque ranges, saturation, load-hold errors and any unavailable integration checks. Include one deterministic replay. A failed standing policy after a change of actuator semantics needs a fresh baseline. Do not restore the old spring to rescue an old checkpoint.

## Stage 2 — Give Miranda three-dimensional balance

Prioritize lateral control before increasing policy capacity. All the original leg hinges rotate about parallel axes, so the swing foot cannot move sideways relative to a fixed pelvis through those hinges alone.

| Joint group | Current axes | Target axes | Addition |
|---|---:|---:|---|
| Spine, total | 1 | 3 | Lateral bend and twist |
| Hip, per side | 1 | 3 | Abduction/adduction and axial rotation |
| Knee, per side | 1 | 1 | Keep flexion |
| Ankle, per side | 1 | 2 | Roll |
| Toe, per side | 0 | 1 | Forefoot flexion |
| Shoulder complex, per side | 2 | 3 | Axial rotation |
| Elbow, per side | 1 | 1 | Keep flexion |
| Forearm, per side | 0 | 1 | Pronation/supination |
| Wrist, per side | 0 | 2 | Flexion and deviation |
| **Total internal axes** | **13** | **31** | Excludes floating base and fingers |

Add hip abduction and ankle roll first. Add hip rotation, trunk axes and forefoot control as their tests come online. Defer arm and wrist changes until reaching demands them. Preserve mass and inertia when splitting rigid bodies. The current proxy totals 67.3 kg. In `rig.py`, `Skeleton.drive` currently writes a bone pose for each joint. Compose multiple axes driving the same bone before writing it once. Check bind pose, left/right mirroring, skin and sole alignment.

Replace `support_state` and the world-Y ankle correction. In the old controller, at +1 m/s along Y, COM centred over the soles and both ankle activations at 0.25, each ankle commands −99.75 N·m. A locomotion controller would fight this reflex.

- Use a pelvis-heading frame projected onto the ground. Compute COM velocity in world space before rotating it into that frame. Compare it with commanded velocity in the same frame.
- Weight support by filtered measured normal loads. Exclude swing feet and suppress stance correction in flight. Use separate heel and forefoot contact data if the solver supplies it. A single resultant force per foot cannot identify the centre of pressure.
- Expose support loads, foot velocity, foot height and contact duration. Check the actual contact tensor and update cadence. Currently `read` refreshes contacts only on the last feedback iteration of a 60 Hz tick.

**Exit test.** Rotate the entire state and command through 90° of yaw and recover equivalent local feedback. Confirm zero stance response in flight, no contribution from an unloaded foot, and independently controllable lateral swing-foot placement on both sides with a supported pelvis.

## Stage 3 — Fix collection, credit assignment and model selection

### Collect decisions continuously

In `learn.run_ppo`, equal numbers of complete episodes are concatenated after dead transitions are removed in `ppo.rollout`. Six 30 s standing episodes yield 2,700 decisions at 15 Hz. Six episodes that fall on tick 60 yield 90 decisions. The harder task gets 3.2% of the combined samples even with separate advantage normalization.

Collect fixed blocks of `T` decisions across `N` lanes with explicit per-command sampling quotas. Start with `T = 64`. On a fall partway through a held action, record terminal work and the fall penalty once, then mask remaining ticks for that lane. Reset it before its next decision. Preserve surviving lanes across blocks. Keep the duration slider for evaluation and preview.

`Standing.reset` currently calls `world.reset()` for the whole batch. Verify Hotfish's per-instance reset support, including solver caches and contact history. If selective reset is unavailable, use independently resettable smaller worlds and accumulate stratified on-policy batches while keeping the policy frozen. Check root history, filtered COM speed, activations, tensions, contacts, commands, counters and random streams on reset.

### Separate the two masks in GAE

```text
delta[t] = reward[t] + gamma * bootstrap[t] * V(final_obs[t]) - V(obs[t])
adv[t]   = delta[t] + gamma * lambda * trace[t] * adv[t+1]
```

| Boundary | Bootstrap | Continue trace |
|---|---:|---:|
| Ordinary transition inside the block | 1 | 1 |
| Fall or invalid physics state | 0 | 0 |
| Artificial timeout with reset | 1 | 0 |
| Last live transition of a collection block | 1 | 0 |

Use the final observation **before** any reset. At a true finite-horizon task ending, include remaining time in the observation and use terminal semantics. Avoid evaluating the critic on invalid states. Preserve the current pre-sigmoid Gaussian action and log-probability convention for PPO ratios.

**Regression tests.** With reward 1, discount 0.9 and final value 5, a one-step fall returns 1 and a truncated step returns 5.5. Assign the reset observation value 100 to detect leakage. In a second test, one lane survives and another falls on tick two of every decision. After eight decisions each lane must contribute eight samples.

### Establish a training baseline

- Add a single-learner mode with evolution disabled. Keep the four-member path and test legacy loading separately. Update the evaluation buffers and preview selection to follow actual member count.
- Benchmark the current 24-unit hidden layer against `256 → 256 → 128` for actor and critic. Try 30 Hz decisions with `POLICY_INTERVAL = 2`. Preserve the discount and GAE decay in seconds initially by moving from `0.99, 0.95` to `sqrt(0.99), sqrt(0.95)`. Keep rewards integrated over physical time and fall penalties event-based.
- Benchmark 12, 64, 256, 512 and 1,024 environments on the RTX 4090 as memory permits. Try minibatches of 1,024–2,048 on larger blocks. Measure useful decisions/s, reset time, device memory, training time and held-out success. Profile snapshot clones and `alive.any().item()` before optimizing.
- Normalize continuous observations using saved running statistics frozen for evaluation. Log approximate KL, clip fraction, critic explained variance, action dispersion, effort penalty clipping and saturation by joint. The HUD objective and PPO optimizer loss measure different quantities.

**Exit test.** Verify constant sample counts under unequal survival, pause/resume, a save/load cycle and a matched-seed update from a reproducible reset boundary. Test at least 41 updates with evolution disabled. Record whether resuming preserves simulator state or starts fresh episodes.

## Stage 4 — Learn continuous posture and recovery

Use a shared command tensor for all lanes. Start with pelvis height and torso pitch. Add planar velocity, yaw rate, hand targets and grip as the relevant stages become available. Keep explicit validity masks for optional targets. A zero hand position and an inactive hand request mean different things.

Define height above the support surface in metres, angles in radians and motion in the heading frame. Convert world-fixed hand or object targets into that frame every tick. Let the existing Standing and Crouch controls choose command schedules in the same environment.

Replace maximum head lowering with height tracking, for example `r_h = exp(−((h − h_target) / 0.08 m)²)`. Reward upright control relative to the requested pitch, low slip of loaded feet, and smooth economical movement. Penalize displacement from the origin only when station keeping is commanded. Replace the old fixed 67% standing-height fall threshold with criteria compatible with a valid deep squat. Separate allowed contacts by activity, including deliberate hand support and running flight.

| Time | First continuous test |
|---|---|
| 0–3 s | Stand at nominal height |
| 3–5 s | Ramp down 0.25 m |
| 5–8 s | Hold and absorb a reproducible horizontal push |
| 8–10 s | Return to nominal height |
| 10–15 s | Stabilize, then repeat with different timing and depth |

Randomize depth, transition duration, initial poses and push direction within feasible ranges. Include starts in a bent posture so the policy gets practice rising. Compare fixed equal excitation, reflexes alone, policy alone and policy plus reflexes under the same disturbances.

**Exit test.** As an initial target, complete at least 90 of 100 held-out stand–lower–rise sequences without falling, with pelvis-height RMSE below 5 cm during settled holds. Report the success distribution by depth, recovery time and slip. Test pushes separately at stated impulses in N·s.

## Stage 5 — Separate movement planning from muscle recruitment

Keep direct-excitation PPO as the comparison. Test a two-level controller once the actuator and training baselines are reliable.

| Component | Initial rate | Output |
|---|---:|---|
| Executive | 1–5 Hz or on demand | Goal, target and constraints |
| Motor policy | 30 Hz, then test 60 Hz | Desired joint torques, optionally impedance |
| Muscle coordinator and reflexes | 180 Hz | Bounded muscle excitations |
| Hotfish | 720 Hz initially | Integrated state and contacts |

Train a coordinator on `(q, qd, a, desired_torque)`. Sample feasible targets by running randomized excitations through the muscle model. Include trajectories with nonzero initial activation. Predict excitation and unroll the differentiable muscle function over a short sequence of recorded joint states. Use prospective activation throughout the unroll. A useful initial loss is

```text
mean(((tau_applied - tau_target) / cap)^2)
  + w_effort * mean(a^2)
  + w_change * mean((u[t] - u[t-1])^2)
```

For unreachable requests, report residual error and saturation. Once muscles span joints, independently clipping desired torques cannot guarantee a feasible combined request. Test one biarticular hamstring or gastrocnemius group first. Verify the signs against the actual joint conventions and recheck the work identity. Keep the coordinator fixed during each PPO collection and update cycle. The physical rollout always uses realized muscle torque.

Build a reference-motion importer for a small set of licensed or original Blender clips. Retarget to the physics joints, verify angular velocities and foot contacts, and sample starting states from different phases. Use joint pose, velocity, end-effector and COM tracking alongside the command objective. Initialize velocities and muscle history consistently. Never overwrite simulated transforms to improve the score.

**Exit test.** Compare direct excitation and hierarchical control twice, once at equal environment steps and once at equal wall time. Report held-out normalized torque error, task success, effort and latency. Retain the hierarchy if it improves control or transfer enough to justify the cost.

## Stage 6 — Locomotion

1. Shift load onto either leg. Hold the opposite foot clear, then place it at commanded fore/aft and lateral offsets.
2. Chain single steps into a walk. Train starts, stops, speed changes, reverse motion and turns. Use reference clips to seed natural contact timing.
3. Add running with legitimate flight phases. Evaluate landing stability, braking and transitions between walking and running. Try a compliant forefoot before increasing policy complexity.
4. Vary friction, slope, mass and disturbances gradually. Keep easy commands in the mix to measure regression.

**Exit test.** Run unseen speed and yaw sequences on both sides. Measure velocity and yaw error, falls per simulated minute, loaded-foot slip, toe clearance and work per metre. Include a stop after running and a lateral push during single support. Inspect contact traces for sliding and artificial hopping.

## Stage 7 — Manipulation and whole-body tasks

Add shoulder axial rotation, forearm rotation, wrist axes and a distinct palm collision body. Start by moving a physical block with a palm push. Add surface-relative hand orientation, object pose and velocity, contact loads and target pose to observations. Introduce a thumb and coupled finger groups for power grips before attempting independent finger control.

Train reaching, pushing, grasping, lifting, carrying, placing and releasing as measurable object outcomes. Vary mass, friction and centre of mass. Validate through contacts and object motion. Avoid attaching an object to the hand to simulate success.

**End-to-end demonstration.** Walk to a low shelf, crouch, lift an unfamiliar object, stand, turn, carry it to a second surface and release it. Use one uninterrupted simulated body. Count drops, placement error, falls and recovery time. Replay failures from recorded commands, seeds and initial conditions.

## Evaluation and reporting across stages

Keep the two original leans and seed 713 for deterministic regression. Use a rotating set of matched disturbances for selection and a separate held-out suite for reporting. Recompute cached comparisons whenever a scenario set changes. Rank by task completion and tracking with explicit fall criteria, then compare effort among successful controllers. A controller that stands still for the entire trial must fail a walking command.

Save the configuration, seed, software revision, actuator parameters, checkpoint schema and evaluation scenarios with each benchmark. Report each command separately. Record model failures, numerical failures and tests blocked by missing dependencies as distinct outcomes.

### Evidence available from the review

The previous review ran 21 of 25 existing tests successfully with unused preview imports stubbed. Four asset-dependent tests could not run because the reviewed environment lacked `app/assets/miranda.blend` and a working Vulkan device. Even the current headless trainer uses a graphics device for bind-pose extraction.

The Stage 1 reference function was checked separately on CPU with the existing joint parameters. It preserved both torque directions over 472 sampled left-side joint/angle combinations, reproduced the activation time constant and produced finite gradients in a random tensor test. No new controller has been trained or validated in a full-body simulation. The numerical examples are reference calculations for implementation.

### Technical references

- [Lee et al., *Scalable Muscle-actuated Human Simulation and Control* (2019)](https://mrl.snu.ac.kr/research/ProjectScalable/Page.htm) describes two-level control of a muscle-actuated body.
- [Peng et al., *DeepMimic* (2018)](https://xbpeng.github.io/projects/DeepMimic/DeepMimic_2018.pdf) covers reference-state initialization and task-conditioned motion imitation.
- [Pardo et al., *Time Limits in Reinforcement Learning* (2018)](https://proceedings.mlr.press/v80/pardo18a.html) explains finite-horizon tasks and bootstrapping at artificial evaluation or training boundaries.
