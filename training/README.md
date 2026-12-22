# Standing trainer

From the Miranda checkout, launch the trainer in the 3.14 environment.

```sh
conda run --no-capture-output -n 3.14 python -m training
```

The window shows the best evaluated controller driving Miranda's skinned Blender mesh. The readout shows its generation, mean standing time on the evaluation starts, and elapsed time in the current preview episode. A fall or the selected time limit starts a fresh episode with a small random lean. Each reset picks up the latest champion. A separate process keeps training until you close the window or press Ctrl+C.

Drag the **Test run duration** slider below the noise controls to choose 1–120 simulated seconds in whole-second increments (default 30). Releasing the slider saves the choice in the run directory’s `duration-seconds.json`, which headless training also reads. Changing the duration restarts the live preview and any unfinished collection of training episodes. The worker evaluates the champion and challengers at the new limit. Shorter runs collect fewer samples before each PPO update.

**Pause training** freezes the preview and suspends the worker between physics steps. **Replay** starts the saved champion from the same evaluation lean each time. During replay the physics keeps running past a fall and past the selected time limit. Click Replay again to start over, or **Resume training** to continue the interrupted generation.

The chart below the HUD shows training loss for the last 100 completed generations. Loss is the configured duration in seconds minus the parallel episodes’ mean accumulated standing reward, plus the energy penalty. Lower is better. The line breaks when the duration, energy weight, or actuation noise changes. The mean standing time just below the chart measures seconds upright across the latest training episodes. The chart history is saved with the checkpoint. Older checkpoints start collecting loss samples on their next completed generation.

Use **−** and **+** under **Energy penalty** to adjust the cost in points per kilojoule, from 0 to 10 in steps of 0.25. The default is 0.50. Changing the weight immediately rescores the saved champion using the reward and energy recorded on its two evaluation leans. Changing the noise reruns those leans with the fixed evaluation seed. The HUD shows reassessment status, then the champion’s mean standing time and updated score. Edits work during training, pause and replay. A reassessment preserves training progress and loss history. The HUD shows the last generation’s mean movement and holding energy in joules, and their combined contribution to loss. The selected weight is saved immediately in `energy-weight.json` beside the checkpoint and also applies in headless training.

Use **−** and **+** under **Muscle actuation noise** to set the standard deviation from 0% to 10% of the full excitation range, in steps of 0.5 percentage points. The default is 1%. At each control step independent Gaussian noise is added to each muscle command after PPO samples the action. Excitations are bounded to [0, 1] before activation builds up. Set the noise to 0% to disable the disturbance. PPO still samples actions for exploration.

Each training rollout and preview episode keeps its starting settings. The next champion comparison uses the latest controls, and both candidates receive identical disturbances on each evaluation lean, and restarting replay repeats the same noise sequence. The selection persists in `actuation-noise.json` in the run directory. For headless runs, that file accepts a single number such as `1.5` for 1.5%.

The work estimate multiplies the applied hinge torque in newton-metres by the measured angular travel in radians at each 180 Hz feedback step, and sums the magnitudes across joints. Driving and braking both count. Holding still contributes zero mechanical work. Holding a pose also costs energy. The trainer sums the flexor and extensor pulls at each joint, weighted by torque capacity, and integrates that effort over time. At the shoulders and spine it estimates gravitational torque from the mass and horizontal lever arm of the supported body segments. It counts the larger of the hinge-axis load and applied net torque. The two shoulder axes each carry their projected share, and the single-axis spine also supports its perpendicular load. This charges each shoulder for supporting its arm even when the arms balance each other at the spine. The holding coefficient of 0.4 W per N·m is a simulation tuning assumption. This estimate assumes unsupported arms and torso during standing.

The energy weight applies to the sum of movement and holding energy. A zero weight disables both contributions to the energy penalty. For existing PPO runs the loss chart starts a new line segment at the first score that includes holding energy.

On the first launch with an older PPO checkpoint, the trainer saves the original beside it as `controller-v1.pt` or `controller-v2.pt`. It maps the original observations and muscle outputs to the larger rig, including both fore/aft shoulder channels. Each new inward/outward muscle pair starts with equal excitation. The champion is reassessed in the revised physics, using fresh Adam moments and a new loss chart for subsequent training. Generation numbers and selected controls carry forward.

The trainer saves the actor, critic, exploration parameters, Adam optimizer, champion, generation, chart history and random generator states to `training/runs/standing/controller.pt` after every completed update. Run the same command to resume. In a run directory with an older `controller.npz`, the first launch imports the champion and starts a new optimizer and chart. Use a separate `--run-dir` for a fresh experiment. Only one trainer can write a run directory at a time.

The default `--device auto` selects the CUDA device shared by Hotfish and PyTorch when available. The trainer reports the selected devices at startup. Hotfish runs the batched physics, with Torch reading pose, joint and contact tensors and writing motor commands through GPU-shared DLPack buffers. Observations, rewards, trajectories, policy inference and PPO optimization stay on that GPU. Scene setup, episode reset, checkpointing and preview mesh updates use the host. The CPU path also works on systems without CUDA sharing.

For a bounded GPU run without the preview, use the following command. Omit `--generations` to train indefinitely. `--num-envs` controls how many independent episodes feed each PPO update and defaults to 12.

```sh
conda run --no-capture-output -n 3.14 python -m training --headless --device cuda --num-envs 12 --generations 2 --run-dir training/runs/test
```

The trainer uses Hotfish, PyTorch, NumPy, SciPy, Pillow and filelock. Headless mode uses an offscreen graphics device to read the asset's bind pose. The trainer can run independently of Miranda's conversation service.

## Body and policy

The physics model derives its dimensions and attachment points from `app/assets/miranda.blend`. A free pelvis carries a rigid torso/head, thighs, shins, feet, shoulder girdles, upper arms and forearms/hands. Thirteen hinges have 26 opposing muscle activations. Excitation takes time to build, and simultaneous activation increases joint stiffness. Muscle torques, gravity, compliant joint constraints and contact with the ground determine the pose. A fall ends the episode when pelvis height drops below 67% of standing height, the torso tilts past 60 degrees, or the pelvis tilts past roughly 63 degrees.

The standing controller has two time scales. PPO chooses 26 excitation targets at 15 Hz. At 180 Hz, joint feedback resists stretch and angular velocity, a spinal reflex applies muscle torque to reduce forward or backward torso pitch, and an ankle reflex responds to the fore/aft motion of the centre of mass relative to the soles. These corrections act through the same bounded muscle torques. Each shoulder has its original fore/aft motion plus a mirrored inward/outward hinge at the shoulder girdle. Its relaxed angle is derived from the upper arm’s bind direction so gravity can bring the arm toward the side. PPO can actively lift it away again. The feet can lift or slip and the pelvis is free to fall.

The actor and critic both see body orientation and motion, joint angles and rates, foot loads, limb positions, activations, and two signals for each of the 26 muscles. **Strain** estimates the signed change in length divided by resting length from joint angle and a constant moment arm. **Tension** is the last applied pull as a fraction of that muscle’s capacity. It includes activation, stretch feedback, damping and the ankle response. Opposing muscles can both report tension while producing little net joint torque.

The network has 24 hidden units. Its goal inputs reserve task selectors, requested planar velocity and turn rate, a seat position, and bilateral reach positions and grip amounts. Positions and velocities are relative to the pelvis. Standing supplies the stand selector and zeros for the remaining commands. Training walking, sitting or grasping will require the corresponding scenes, rewards and examples. Finger actuation will also be needed for grasping.

During rollouts the actor samples Gaussian muscle commands and applies a sigmoid to produce bounded excitations. A separate critic estimates the remaining reward. The trainer collects complete episodes from randomized starts, estimates advantages with GAE and updates both networks with clipped PPO. PyTorch backpropagates through the networks. PPO treats the sampled physics trajectories as experience.

Surviving longer earns reward, with additional credit for upright posture, staying near the start and economical activation. The updated actor and the saved champion are evaluated without exploration on the same two starting leans. The actor with the longest mean stand becomes the preview champion. When standing times tie, the energy-weighted task score decides. PPO also receives a one-time penalty for falling. Its energy cost per tick is capped at 0.5 points per simulated second so a costly recovery can still pay off. The HUD and evaluation scores continue to charge the full movement and holding estimate. The console reports the PPO optimization loss and champion standing time separately. The HUD chart tracks the standing objective across updates. Training continues after a controller reaches the selected test duration.
