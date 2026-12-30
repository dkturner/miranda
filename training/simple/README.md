# Simple walker

Run `python -m training --simple` from the repository root to generate examples and train while watching the latest policy. Middle-drag to orbit and scroll to zoom. Use `python -m training --simple --ik` to watch the original IK teacher without training.

## Online training

For example, to use four simulation threads, 128 windows per SGD update and a separate checkpoint, run

```sh
python -m training --simple --workers 4 --batch-size 128 --checkpoint training/runs/simple/four.pt
```

The preview gives the policy a walk command and runs its predicted muscle pulls in a separate Hotfish world. Under heavy GPU load, the preview runs up to three control ticks per redraw, so simulated time can advance more slowly than wall time. A new random start is sampled every six simulated seconds and after a fall or track exit. The first preview uses the initial network until the workers finish their first examples. The loss chart shows one point per SGD update. The gold curve is the total, and the three other curves are its weighted contributions. Watch the simulation to assess balance and forward travel.

With one worker, walking and recovery alternate. With two or more, one worker generates walks continuously in its own process. The remaining workers share a second process and one compiled Hotfish recovery optimizer. For example, `--workers 12` runs one continuous walker and solves 11 recoveries together. This lets the first walk reach SGD while the optimizer compiles. Recovery frames arrive in groups. Increasing the worker count increases the batch size for recovery and the number of live worlds, so throughput depends on the device.

Each worker records its episodes in its own Hotfish world. The recovery group starts with randomized poses, then alternates walks and stops. Some stops continue from a walk with its measured momentum and previous activations. Other episodes start from randomized poses with cleared sensor history.

Each row pairs the observation and rigid state **before** a control tick with the teacher pulls applied on that tick. Every tick can start a training window. Episodes that leave the track, fall or yield nonfinite examples are discarded. A separate thread maintains a rolling pool with half the space reserved for each command. It shuffles the starting points of overlapping 25-tick windows, drawing equal numbers of walk and rest windows when available. Each window stays within one episode and preserves tick order.

Each incoming frame adds a budget of 64 training ticks drawn from the pool. The default batch uses 64 × 25 = 1,600 ticks. Once the budget is spent, SGD waits for more frames. The walk and recovery counters show frames generated this session. The pool is in memory and starts empty on each launch.

| Option | Default | Meaning |
| --- | ---: | --- |
| `--workers` | 2 | Concurrent simulation workers |
| `--batch-size` | 64 | Windows per SGD update |
| `--pool-size` | 16384 | Maximum retained frames |
| `--recovery-iterations` | 6 | Gradient steps per recovery |
| `--learning-rate` | 0.02 | SGD learning rate with 0.9 momentum |
| `--seed` | 1 | Initialization, start sampling and shuffling seed. Worker arrival order can vary. |
| `--checkpoint` | `training/runs/simple/impulse.pt` | Policy, SGD state and the last 256 loss values |

The trainer uses CUDA when available and otherwise runs on CPU. It saves during training about once a minute and on normal exit, then resumes from that file on launch. If the checkpoint is absent, training starts with fresh weights, optimizer and history. Use a new path to start another run.

The eight activation plots show the inputs actually applied over the last stride. The energy plot shows estimated joules per control tick and the total over the displayed window. It uses simulated joint speeds and muscle tensions at each physics substep. The estimate combines gross muscle work and a squared activation cost for maintaining tension.

## Training objective

The loss in `training/simple/loss.py` adds three terms for both walking and recovery. The weights are initial choices and can be tuned there.

| Chart | Weight | Error before weighting |
| --- | ---: | --- |
| Activation | 1 | Mean squared error of 16 muscle pulls over 25 ticks |
| Change | 2 | Mean squared error of signed activation changes over the 24 adjacent tick pairs |
| Impulse | 0.05 | Mean squared error of normalized forward impulse in 21 overlapping five-tick intervals |

Change measures the activation derivative in units per control tick. It penalizes missing a rapid change in the teacher and adding one where the teacher holds steady. Differences stay within each individual window.

For impulse, the trainer replays each teacher sequence without gradients from the same initial rigid state using the same differentiable solver as the policy. It sums the four foot-pad forces along forward (negative world Y) and integrates them over all 20 physics substeps of each five-tick interval (about 42 ms). Braking has negative sign. Each impulse is divided by the impulse of one body weight over the interval. Overlapping intervals penalize pushing too early or too late, even if the total impulse over 25 ticks is correct.

## Neural policy

`training.simple.nn.WalkerPolicy` is a recurrent PyTorch policy with shared weights across ticks. Its hidden layers are 1024 Swish, 1024 Swish, 1024 SwiGLU and 256 Swish. A sigmoid produces 16 muscle activations in the order accepted by `SimpleWalker.step`. Twelve more outputs update a bounded memory. Each neuron learns how much of its previous value to retain and how much of its new tanh output to use. Online training currently supplies walk and rest examples only.

| Input slice | Signal | Units |
| --- | --- | --- |
| `0` | Command | Rest 0, walk 0.5, run 1 |
| `1:17` | Last measured tension of each opposing muscle | N |
| `17:25` | Hip and knee angles relative to rest | rad |
| `25:41` | Activations applied on the preceding tick | 0 to 1 |
| `41:53` | Four world-space pad force vectors, XYZ per pad | N |
| `53:56` | Apparent gravity in the torso frame | m/s² |
| `56:68` | Learned memory passed separately to the policy | −1 to 1 |

Training unrolls the same policy over 25 consecutive ticks (about 208 ms). The first tick gets the recorded observation, rigid state and zero learned memory. Every window has one command. The remaining 24 observations come from the policy’s own actions. Only the activation targets come from the rest of the recording.

Each predicted action drives four differentiable Hotfish substeps. The next tick gets the last joint angles and spring tensions, mean pad forces and apparent gravity, the predicted action and the updated memory. The final rigid state carries into the following interval. Gradients propagate through physics, actions and memory. The last action is simulated too, so its ground reaction contributes to the last impulse interval.

The differentiable solver uses smooth penalty contacts. The live preview and recorded examples use Hotfish’s AVBD solver. Their contact forces can differ, especially on landing. The loss measures imitation over the simulated window. Check the live preview for sustained walking.

The network scales tensions by muscle capacity, pad forces by body weight and apparent gravity by standard gravity. On reset, the walker clears previous activations and the preview clears memory. Between resets, carry memory forward for the whole simulation, including across 25-tick boundaries. With a loaded CPU policy, use

```python
import torch
from training.simple.nn import WALK, live_observation

memory = None
with torch.inference_mode():
    for _ in range(168):
        pulls, memory = policy(live_observation(walker, WALK), memory)
        walker.step(pulls.tolist())
```

For differentiable training, pass the Hotfish input tensor and returned readings to `rollout_observations(command, activations, readings)`. The result has shape `(ticks, batch, 56)`. A row describes the state **after** its action was applied. Pair it with the next action for imitation. Keep the first observation of each episode separate so the previous action cannot leak across resets.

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
