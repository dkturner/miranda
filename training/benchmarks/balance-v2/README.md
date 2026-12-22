# Stage 2 balance measurements

The rig has 23 independently driven axes, 46 muscles and 244 policy inputs. Its bind-pose mass is 67.3 kg. The mass, centre of mass and inertia tensor of every subdivided segment match the previous rig. The mesh tests check compound hip rotations on both sides and sole alignment on the actual Blender asset.

## Physical exit tests

The swing-foot fixture anchors the pelvis, lowers the floor and applies one muscle command at a time for 0.2 s. Displacements are measured in pelvis-heading coordinates against a neutral lane. The pelvis moved at most 9.1 mm and neither foot registered a ground load.

| Command | Left foot lateral displacement | Right foot lateral displacement |
|---|---:|---:|
| Left hip abduction | +16.5 cm | +0.1 cm |
| Right hip abduction | −0.2 cm | −16.9 cm |

Each new axis moved in its commanded direction in the supported fixture. Hotfish hinges are compliant under load. The supported test measures actuator authority and limb independence.

The contact fixture tips Miranda 15° onto each foot in separate lanes, drops her from 0.6 m in a third lane and places both soles level in a fourth. Over 0.1 s, only the loaded ankle received stance excitation in single support. Both ankles received zero in flight. Both hindfoot and forefoot channels registered load in double support. The actual solver tensor had shape (4, 25, 3), including the floor. A separate regression rotates body orientation, COM, contact locations and world commands through 90° and checks identical heading-relative feedback. It also checks that matching the commanded speed with centred support produces zero correction.

## Fresh PPO baseline

Two GPU generations used six episodes per action, a 30 s limit, seed 7 and 1% actuation noise. Champion #1 averaged **0.38 s standing** and **0.72 s crouching** across the two standard starts. All four additional held-out starts for each task ended in falls, with zero invalid physics states before termination. These short runs verify collection and evaluation. Stable free-standing control remains unachieved.

The crouch replay ran for 90 ticks, fell on tick 40 and reproduced every pose, joint state and activation on a second run. [Replay](crouch.gif) · [Checkpoint](champion-cohort.pt) · [Measurements, scenarios and software versions](results.json)

Run the following in the 3.14 environment from the Miranda checkout.

```sh
python -m training.probe_balance
python -m unittest training.test_balance training.test_muscles training.test_standing
python -m training.replay_muscles training/benchmarks/balance-v2/champion-cohort.pt crouch.gif
```
