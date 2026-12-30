# Simple walker

Run `python -m training --simple` from the repository root to generate examples and train while watching the latest policy. Middle-drag to orbit and scroll to zoom. Use `python -m training --simple --ik` to watch the original IK teacher without training.

## Online training

A new run trains a single policy in three phases. All phases minimize unweighted mean squared error (MSE) over all 16 muscle targets, 25 ticks and every window in the batch. The transition times count optimizer updates.

| Phase | Default updates | Training data and feedback |
| --- | --- | --- |
| 1. Overfit | 1–1,500 | Record one deterministic IK walk and repeatedly fit its sensor sequences. The policy supplies its own previous pulls and memory after the first tick. |
| 2. Closed-loop walk | 1,501–1,750 | Walk from randomized starting poses. The policy drives differentiable Hotfish physics to produce all subsequent observations. |
| 3. Recovery + walk | 1,751 onward | Continue closed-loop training on a mix of walks and recoveries. Half of a typical batch is reserved for each command. |

The first phase starts at gait tick zero. It records a full stride followed by 24 more ticks without a reset. This gives one complete 25-tick window for each of the 168 gait phases, including those that cross the stride boundary. The trainer samples these windows with replacement. Adam uses the configured rate for the first 80% of updates and a tenth of that rate for the remainder. At the transition, the trainer evaluates all 168 windows, keeps the fitted weights and starts SGD with fresh momentum. SGD continues across the last two phases.

The gold chart shows the current phase’s MSE. The step counter restarts at each transition and the chart’s horizontal axis counts updates since the beginning of training. **Fit MSE** is the final error on the fixed recording. A low value demonstrates that the policy can imitate the recorded gait with those sensors. Use the live preview to judge whether the walker can sustain the gait with its own sensor feedback.

The preview always runs the latest policy in a separate Hotfish world. It uses the fixed start during overfitting, then random starts during closed-loop walking. In phase three it alternates recovery and walking commands. Each preview resets after six simulated seconds, a fall, a track exit or a phase change. Under heavy GPU load, it runs up to three control ticks per redraw, so simulated time can advance more slowly than wall time.

One simulation worker generates walks during phase two. With one worker in phase three, walking and recovery alternate. With multiple workers, one continues walking and the rest share a second process and one batched Hotfish recovery optimizer. For example, `--workers 12` solves 11 recoveries together. Some stops continue from a walk with its measured momentum and previous activations. The others start from randomized poses with cleared sensor history.

For both closed-loop phases the workers pair observations and rigid states **before** each control tick with the teacher pulls applied on that tick. Episodes that leave the track, fall or yield nonfinite examples are discarded. A separate thread shuffles the starting points of overlapping windows in a bounded pool with half its space reserved for each command. Windows preserve tick order within one episode. The last phase waits for both sources before training. Each incoming frame adds a budget of 64 training ticks. A default batch uses 1,600 ticks. The pool and frame counters start empty on each launch.

For a short run through all transitions using a separate checkpoint, run

```sh
python -m training --simple --workers 4 --overfit-steps 100 --walk-steps 10 --checkpoint training/runs/simple/short.pt
```

| Option | Default | Meaning |
| --- | ---: | --- |
| `--overfit-steps` | 1500 | Fixed recording updates for a new run |
| `--walk-steps` | 250 | Closed-loop walk-only updates for a new run |
| `--physics-grad-ticks` | 2 | Ticks per physics gradient block, from 1 to 25 |
| `--overfit-learning-rate` | 0.001 | Initial Adam step size |
| `--learning-rate` | 0.002 | Closed-loop SGD step size with 0.9 momentum |
| `--workers` | 2 | Maximum concurrent simulation workers |
| `--batch-size` | 64 | Windows per update |
| `--pool-size` | 16384 | Maximum retained frames in the online pool |
| `--recovery-iterations` | 6 | Gradient steps per recovery |
| `--seed` | 1 | Initialization, start sampling and shuffling seed. Worker arrival order can vary. |
| `--checkpoint` | `training/runs/simple/phases.pt` | Policy, optimizer, phase lengths, update count, fixed-gait sampling state, fit score and last 256 loss values |

The trainer uses CUDA when available and otherwise runs on CPU. It saves at phase changes, about once a minute and on normal exit. Relaunch to resume with the saved phase lengths. Use a new checkpoint path to change the schedule or start from scratch. Setting either update count to zero skips that phase. Only checkpoints saved by the staged trainer can be resumed.

The eight activation plots show the inputs actually applied over the last stride. The energy plot shows estimated joules per control tick and the total over the displayed window. It uses simulated joint speeds and muscle tensions at each physics substep. The estimate combines gross muscle work and a squared activation cost for maintaining tension.

## Neural policy

`training.simple.nn.WalkerPolicy` is a recurrent PyTorch policy with shared weights across ticks. Its hidden layers are 1024 Swish, 1024 Swish, 1024 SwiGLU, 1024 residual Swish and 256 Swish. A sigmoid produces 16 muscle activations in the order accepted by `SimpleWalker.step`. Twelve more outputs update a bounded memory. Each neuron learns how much of its previous value to retain and how much of its new tanh output to use. Online training currently supplies walk and rest examples only.

The layer after SwiGLU computes `x + W · Swish(x) + b`. The identity path carries the original features. The correction starts with zero bias and Gaussian weights of standard deviation `0.001 / √1024`. All layers remain trainable.

**Layer 4 activation change** shows how much the residual layer changes the 16 muscle commands in the live preview. Each tick, the preview evaluates the output head with and without this layer on the same features. The display gives the RMS difference over the last stride. This measures immediate influence. A larger value alone does not establish better imitation.

When resuming a four-layer gait-clock checkpoint, the trainer keeps the learned weights, optimizer history, sampling state and training progress. Only the residual layer starts with fresh parameters and optimizer state. The next save writes the five-layer model to the selected checkpoint path.

| Input slice | Signal | Units |
| --- | --- | --- |
| `0` | Command | Rest 0, walk 0.5, run 1 |
| `1:17` | Last measured tension of each opposing muscle | N |
| `17:25` | Hip and knee angles relative to rest | rad |
| `25:41` | Activations applied on the preceding tick | 0 to 1 |
| `41:53` | Four world-space pad force vectors, XYZ per pad | N |
| `53:56` | Apparent gravity in the torso frame | m/s² |
| `56` | Gait tick for the current command | Control ticks |

The gait clock keeps walking synchronized across windows. At reset the teacher and preview use the sampled gait tick, or choose the nearest gait pose by joint angle for synthetic starts. The clock advances once per control tick, including across stride boundaries. The policy encodes it as sine and cosine pairs at 1, 2, 4, 8, 16 and 32 cycles per stride, plus 3, 5, 7 and 9 cycles per stride. The extra odd harmonics reverse sign when the diagonal pairs exchange roles. These inputs provide timing only. The network learns all 16 activation values. For a rest command all clock inputs are zero.

The first layer receives the 56 original readings, 20 timing values and 12 learned memory values passed separately. When the trainer loads a six-frequency checkpoint, it inserts eight zero columns before the memory weights and does the same for the optimizer buffers. The new connections then learn during training. The trainer requires a checkpoint with a gait clock.

Training unrolls the same policy over 25 consecutive ticks (about 208 ms). The first tick gets the recorded observation, rigid state and zero learned memory. Every window has one command. During overfitting the remaining physical readings come from the same recording. During closed-loop training the remaining 24 observations come from the policy’s own actions. Only the activation targets come from the rest of the recording.

In closed loop, each predicted action used to produce another observation drives four differentiable Hotfish substeps. The next tick gets the last joint angles and spring tensions, mean pad forces and apparent gravity, the predicted action and the updated memory. The physical state advances continuously, and the loss compares all 25 predictions with the teacher.

Repeated foot contacts can amplify gradients. By default, the trainer groups predictions into two-tick blocks. At each boundary it carries the physical state, sensor values and previous action forward but stops their gradients. The 12 learned memory outputs remain connected across all 25 ticks. Use `--physics-grad-ticks 25` to backpropagate through the whole simulation, or 1 to stop gradients through every physical transition.

The differentiable solver uses smooth penalty contacts. The live preview and recorded examples use Hotfish’s AVBD solver. Their contact forces can differ, especially on landing. The loss measures imitation over the simulated window. Check the live preview for sustained walking.

The network scales tensions by muscle capacity, pad forces by body weight and apparent gravity by standard gravity. On reset, the walker clears previous activations and the preview clears memory. Between resets, carry memory forward for the whole simulation, including across 25-tick boundaries. With a loaded CPU policy, use

```python
import torch
from training.simple.nn import WALK, live_observation

memory = None
with torch.inference_mode():
    for tick in range(168):
        pulls, memory = policy(live_observation(walker, WALK, tick), memory)
        walker.step(pulls.tolist())
```

For differentiable training, pass the Hotfish input tensor and returned readings to `rollout_observations(command, activations, readings, start_tick=phase)`. Supply the first action’s tick for each lane. The result has shape `(ticks, batch, 57)`. A row describes the state **after** its action was applied and includes the next gait tick. Pair it with the next action for imitation. Keep the first observation of each episode separate so the previous action cannot leak across resets.

## Recovery to standing

`solve_rest()` places all four pads under a level torso at the gait's nominal height of 1.39 m. It centres the support rectangle under the whole-body centre of mass and solves for low-effort muscle pulls that sustain the load. Joint angles are relative to the hinge rest angles, so a balanced stance can have nonzero joint coordinates.

```python
from hotfish import direct
from training.simple.ik import solve_rest
from training.simple.recovery import RecoveryOptimizer

device = direct.Device()
try:
    target = solve_rest()
    solver = RecoveryOptimizer(device, target=target)
    initial = target.initial_state(height=1.22, lifts=(0.15, 0., 0., 0.))
    plan = solver.solve(initial)
    print(plan.baseline_loss, plan.loss, plan.speed_rms, plan.pad_loads)
finally:
    device.wait_idle()
```

The solver accepts the four rigid state arrays in Hotfish rollout order, including the floor. For a moving start, use `solve_gait().initial_state(tick=52)` or the state from a previous physics rollout. Pass the last applied muscle pulls as `previous` with shape `(batch, 16)` to penalize a jump in the first command. For multiple starts, concatenate each state array along axis 1 and set `batch_size` when creating the solver.

The default plan contains 72 recovery ticks followed by 36 ticks at fixed standing pulls. The optimizer differentiates through all four physics substeps per tick. It adjusts the recovery pulls to reduce posture error, motion, uneven loading, energy and abrupt changes in activation. Horizontal position and heading are free. Each batch member keeps the best plan seen, including the baseline of immediately applying the standing pulls.

`plan.activations` has shape `(ticks, batch, 16)`. The RMS joint error (rad), torso speed (m/s), spin (rad/s), tilt and mean pad loads (N) cover the entire fixed hold. Energy (J) covers the whole plan. Inspect these diagnostics before using a recovery. A low loss alone cannot guarantee that an arbitrary initial state is recoverable.

Run the five starting conditions with `MIRANDA_TEST_HOTFISH=1 python -m unittest -v tests.test_simple_recovery` from the `training` directory. This exercises the differentiable Hotfish solver. The live preview uses a different contact solver, so the same pulls can produce different settling times.

## Randomized recovery starts

`sample_starts` returns a batch of initial rigid states ready for the recovery optimizer. Use an integer seed to reproduce a batch, or pass the same `numpy.random.Generator` across calls for successive batches.

```python
from hotfish import direct
from training.simple.recovery import RecoveryOptimizer
from training.simple.starts import sample_starts

batch = sample_starts(6, seed=81)
device = direct.Device()
try:
    solver = RecoveryOptimizer(device, batch_size=len(batch.kind))
    plan = solver.solve(batch.state, iterations=6)
    print(batch.kind, plan.speed_rms, plan.pad_loads)
finally:
    device.wait_idle()
```

The default mix gives equal weight to six conditions. Each count is within one sample of its requested share. This is a starting distribution for coverage. Adjust it to the situations the walker encounters.

| Kind | Default variation |
| --- | --- |
| `near_rest` | All pads down, torso lowered by 0–4 cm |
| `crouch` | All pads down, torso lowered by 8–19 cm |
| `single` | One pad lifted 5–30 cm, balanced across legs |
| `diagonal` | Two opposing pads lifted independently 5–30 cm, balanced across diagonals |
| `moving` | All pads down, sliding forward or backward at 0.10–0.55 m/s |
| `gait` | Phases spread across the reference trot with limb velocities and spins preserved |

Synthetic poses vary fore–aft pad placement by up to 7 cm per foot and torso pitch and roll by up to 2° each. They use the shallow torso drop except in `crouch`. The solver accounts for pad width when the torso rolls. Infeasible ranges can raise an IK error. The gait samples use the original gait geometry and motion.

To focus on raised feet and crouches, supply relative weights and bounds in metres, m/s and radians. Omitted kinds then have zero weight.

```python
from training.simple.starts import StartRanges, sample_starts

batch = sample_starts(
    48, seed=42,
    mix={"crouch": 2, "single": 1, "diagonal": 1},
    ranges=StartRanges(crouch=(.10, .16), lift=(.05, .20), tilt=.025),
)
```

`batch.lifts` records pad clearances in leg order. `batch.gait_tick` gives the source phase or −1 for synthetic starts. These are initial conditions only. A pad on the floor has zero clearance, and its actual load comes from simulation. Synthetic starts have no preceding muscle command or sensor history.

## Training data

Use `from training.simple.ik import solve_gait` and call `gait = solve_gait()`. To export the default cycle to a new NumPy archive, run `python -m training.simple.ik trot.npz`.

The default trot takes 168 samples at 120 Hz. Each foot spends 62.5% of the cycle planted and 37.5% in swing. The reference advances 70 cm per cycle and lifts the pad edge about 65 cm, bending the knee from about 68° to 140° measured from straight.

Leg order is front left, front right, back left, back right. Each diagonal shares one trajectory. The second diagonal is shifted by 84 samples. The archive contains the periodic reference. Replay adds state-dependent corrections that can differ on each stride.

| Field | Per sample | Units |
| --- | --- | --- |
| `feet` | Four hip-relative (Y, Z) pad edge targets | m |
| `angles`, `speeds`, `torques` | Hip then knee per leg | rad from rest, rad/s, N m |
| `activations` | Hip +/− then knee +/− per leg | 0 to 1 |
| `support` | Share of half the total ground reaction assigned to each pad | 0 to 1 per pad, sums to 2 |
| `power` | Total estimated power along the reference | W |

For `compile_rollout(...).as_torch()`, convert the four arrays in `gait.initial_state()` to float32 tensors. The archive stores them as `origin`, `orientation`, `linear_velocity` and `angular_velocity`. Repeat each activation row for `SUBSTEPS` and add a trailing batch dimension. The state at the end of each tick corresponds to the next reference sample, wrapping at the cycle boundary.

The planner assumes a level torso moving at constant speed. It sums gravity and the forces needed to accelerate all eight leg segments. The planted diagonal supplies both the vertical and fore–aft ground reaction while the other pair swings. During handover the diagonals share those forces smoothly. Both force components contribute to hip and knee torques.

The planner minimizes estimated energy over sampled activation sums subject to the inverse dynamics torque and a stiffness floor that rises with load. During swing, the knee can fold more deeply because the planner caps this floor at 90% of the stiffness the muscles can produce at the required torque. The normal stiffness requirement applies again at touchdown. Compliance and slip can change the simulated motion and energy cost.
