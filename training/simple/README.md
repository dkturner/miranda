# Simple walker

Run `python -m training --simple` from the repository root. The walker starts at the first gait sample. At each tick, `gait.controlled_activations(tick, walker.world)` adjusts the reference pulls using torso speed, lateral position, heading and roll rate. The speed correction goes to the supporting legs. The steering correction fades as the pads lift. Hotfish advances the bodies under gravity and contact. The camera follows the torso. Middle-drag to orbit and scroll to zoom.

The eight activation plots show the inputs actually applied over the last stride. The energy plot shows estimated joules per control tick and the total over the displayed window. It uses simulated joint speeds and muscle tensions at each physics substep. The estimate combines gross muscle work and a squared activation cost for maintaining tension.

## Neural policy

`training.simple.nn.WalkerPolicy` is a feed-forward PyTorch policy. Its hidden layers are 1024 Swish, 1024 Swish, 1024 SwiGLU and 256 Swish. A sigmoid produces 16 muscle activations in the order accepted by `SimpleWalker.step`. The policy starts untrained. The preview still runs the IK controller.

| Input slice | Signal | Units |
| --- | --- | --- |
| `0` | Command | Rest 0, walk 0.5, run 1 |
| `1:17` | Last measured tension of each opposing muscle | N |
| `17:25` | Hip and knee angles relative to rest | rad |
| `25:41` | Activations applied on the preceding tick | 0 to 1 |
| `41:53` | Four world-space pad force vectors, XYZ per pad | N |
| `53:56` | Apparent gravity in the torso frame | m/s² |

The network scales tensions by muscle capacity, pad forces by body weight and apparent gravity by standard gravity. The walker clears previous activations on reset. For a live control tick with a loaded CPU policy, use

```python
from training.simple.nn import WALK, live_observation

inputs = live_observation(walker, WALK)
walker.step(policy(inputs).tolist())
```

For differentiable training, pass the Hotfish input tensor and returned readings to `rollout_observations(command, activations, readings)`. The result has shape `(ticks, batch, 56)`. A row describes the state **after** its action was applied. Pair it with the next action for imitation. Keep the first observation of each episode separate so the previous action cannot leak across resets.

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
