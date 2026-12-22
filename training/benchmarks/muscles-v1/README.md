# Stage 1 actuator measurements

Standing and crouch now share one actuator across the existing 13 hinges. Changing the task label with identical state and excitation gives identical motor commands and next activations. With reflexes disabled, the straight knee at settled excitations (0.30, 0.20) produces +14.0 N·m in each task. The legacy standing and crouch wrappers produced +2.8 and +72.8 N·m respectively.

## Signed torque at zero speed

The legacy probe sampled 10,201 activation pairs at each angle. The new sweep evaluates the two opposing corners, which give the exact extrema because torque is affine in settled activation at fixed joint state. Values below are applied torque in N·m.

| Joint | Angle | Legacy standing | Legacy crouch | Shared muscles |
|---|---:|---:|---:|---:|
| Knee | 0° | −28.00 to +28.00 | −140.00 to +140.00 | −140.00 to +140.00 |
| Knee | +30° | −140.00 to −112.00 | −140.00 to +140.00 | −135.80 to +135.80 |
| Knee | +90° | −140.00 to −112.00 | −140.00 to +140.00 | −107.35 to +105.51 |
| Elbow | −30° | +4.47 to +13.27 | +4.47 to +13.27 | −21.34 to +21.34 |
| Elbow | −90° | +17.60 to +22.00 | +17.60 to +22.00 | −16.58 to +16.87 |

The updated sweep covers both sides and exact joint limits. Both signs were available at all 1,693 joint-angle samples. The weakest direction was positive torque at maximum knee flexion (+143.24°), which retained 55.91 of 140 N·m (39.9%). No raw demand exceeded capacity at zero speed. Saturation counts raw demands strictly beyond the motor limit. [Legacy sweep](torque-before.csv) · [Updated sweep](torque-after.csv)

![Signed torque envelopes for the left knee and elbow](torque-curves.png)

## Timing and loaded hinge

A constant excitation closes 24% of the remaining activation gap in one 60 Hz tick. Three 180 Hz updates agree with a single equivalent update to within 1e−6. Tests cover lane-local activation reset, positive lengths, passive pull, damping, differentiability, two-joint power consistency, task invariance and CPU/CUDA agreement.

The isolated Hotfish elbow held −90° against a separate constant motor load with gravity disabled. A free-hinge acceleration check verified the command sign and torque scale. After three seconds to settle, the peak errors during a two-second hold were 0.55° at −5 N·m and 0.76° at +5 N·m. RMS errors were 0.26° and 0.39°. Neither trial clipped the muscle motor command. [Load measurements](load.csv)

## Fresh GPU training and replay

Two fresh runs used seed 7, six parallel episodes per action per generation, two generations, a 30 s limit and 1% excitation noise. Evaluation used the same two starting leans and noise seed 713. Both runs retained initial champion #4. It averaged 0.425 s standing and 0.767 s crouching before falling. The mixed score was 0.305 at the default energy weight (0.50 points/kJ) and 0.387 at zero weight. These runs establish an initial baseline. They do not demonstrate learned balance or an effect of energy weight on posture.

| Generation 2 learner rollout | Mean absolute joint work | Mean holding estimate | Mean active-only effort |
|---|---:|---:|---:|
| Standing | 72.20 J | 124.83 J | 119.34 J |
| Crouch | 154.03 J | 183.81 J | 173.29 J |

Both weights produced these measurements. The training rollouts recorded zero clipped motor commands in generation 2. Active-only effort excludes passive pull and is diagnostic. The original work and holding estimates still determine the energy penalty. Per-joint pull, raw demand, clipping, spinal feedback and active effort are available with the software versions and configuration. [Run results](results.json)

The crouch replay starts from the first evaluation lean and continues for 90 ticks, including the fall on tick 40. Repeating the run on the same GPU gave identical poses, joint states and muscle activations at all recorded ticks. The animation uses one frame per three ticks. [Animated replay](crouch.gif) · [Cohort checkpoint](champion-cohort.pt)

To reproduce the replay from the checkout in the 3.14 environment, run:

```sh
python -m training.replay_muscles training/benchmarks/muscles-v1/champion-cohort.pt crouch.gif
```
