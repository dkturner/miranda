# Simple walker

Run `python -m training --simple` from the repository root. The walker starts at the first gait sample and repeats the solved muscle inputs. Hotfish advances the bodies under gravity and contact. The camera follows the torso. Middle-drag to orbit and scroll to zoom.

The eight activation plots show the last stride. The energy plot shows estimated joules per control tick and the total over the displayed window. It uses simulated joint speeds and muscle tensions at each physics substep. The estimate combines gross muscle work and a squared activation cost for maintaining tension.

## Training data

Use `from training.simple.ik import solve_gait` and call `gait = solve_gait()`. To export the default cycle to a new NumPy archive, run `python -m training.simple.ik trot.npz`.

The default trot takes 120 samples at 120 Hz. Each foot spends 60% of the cycle planted and 40% in swing. The reference advances 70 cm per cycle and lifts the pad edge 65 cm, bending the knee from about 66° to 140° measured from straight.

Leg order is front left, front right, back left, back right. Each diagonal shares one trajectory. The second diagonal is shifted by 60 samples.

| Field | Per sample | Units |
| --- | --- | --- |
| `feet` | Four hip-relative (Y, Z) pad edge targets | m |
| `angles`, `speeds`, `torques` | Hip then knee per leg | rad from rest, rad/s, N m |
| `activations` | Hip +/− then knee +/− per leg | 0 to 1 |
| `power` | Total estimated power along the reference | W |

For `compile_rollout(...).as_torch()`, convert the four arrays in `gait.initial_state()` to float32 tensors. The archive stores them as `origin`, `orientation`, `linear_velocity` and `angular_velocity`. Repeat each activation row for `SUBSTEPS` and add a trailing batch dimension. The state at the end of each tick corresponds to the next reference sample, wrapping at the cycle boundary.

The planner assumes a level torso moving at constant speed and shares vertical support between the diagonals during handover. It minimizes estimated energy over sampled activation sums subject to the inverse dynamics torque and a stiffness floor that rises with load. During swing, the knee can fold more deeply because the planner caps this floor at 90% of the stiffness the muscles can produce at the required torque. The normal stiffness requirement applies again at touchdown. Compliance and slip can change the simulated motion and energy cost.
