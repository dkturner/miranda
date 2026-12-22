# Posture trainer

From the Miranda checkout, launch the trainer in the 3.14 environment.

```sh
conda run --no-capture-output -n 3.14 python -m training
```

Use the **Actions to train** checkboxes to select Standing, Crouch, or both. Both are checked by default. The trainer saves checkbox changes in `training-actions.json` in the run directory. Keep at least one action checked; use **Pause training** to suspend updates. In windowed or headless mode, `--target crouch` selects crouch for that launch. Repeat the option to specify multiple actions.

Each PPO update trains one cohort member on an equal number of complete episodes per checked action. Each episode gets its own command and reward. The optimizer shuffles the transitions together. The cohort ranks models by mean time balanced across the checked actions, then by the average energy-adjusted score. For mixed training it divides each action’s score by that action’s maximum reward per second before averaging. Changing a checkbox keeps completed generations and starts a new collection for the selected mix.

The live preview cycles through the checked actions in order. A fall or timeout advances it to the next action and loads the latest champion. **Gen** counts completed PPO updates across the pool. **Champion #** identifies the actor loaded for the preview episode. The displayed time and score belong to the action on screen. Replay stays on that action until you resume or deselect it.

Members take turns collecting experience and updating their own actor, critic and Adam optimizer. Each retains its best tested actor. Removing an action reserves the departing champion while the other members adapt. Adding actions releases the reserved slot. Every 40 completed updates the trainer may replace one mature, unprotected member with a lightly mutated child of the current champion. The child gets a new ID and optimizer. Selection requires a lead of at least 0.05 seconds of balance or 0.01 score points per simulated second. Close results keep both members in the pool.

**Crouch** rewards keeping the head low for the duration of the episode. The HUD shows the live height of the head joint above the floor in metres. The reward limits credit for bowing without also lowering the hips. Losing foot support, touching down with another body part, or tipping too far ends the trial. Both tasks use the same muscle geometry and torque calculation. Fresh policies initialized in crouch start with a shallow knee bend.

The window shows the best evaluated controller driving Miranda's skinned Blender mesh. The readout shows the pool generation, champion ID, mean standing time on the evaluation starts, and elapsed time in the current preview episode. A fall or the selected time limit starts a fresh episode with a small random lean. Each reset picks up the latest champion. A separate process keeps training until you close the window or press Ctrl+C.

Drag the **Test run duration** slider below the noise controls to choose 1–120 simulated seconds in whole-second increments (default 30). Releasing the slider saves the choice in the run directory’s `duration-seconds.json`, which headless training also reads. Changing the duration restarts the live preview and any unfinished collection of training episodes. The worker evaluates the champion and challengers at the new limit. Shorter runs collect fewer samples before each PPO update.

**Pause training** freezes the preview and suspends the worker between physics steps. **Replay** starts the saved champion from the same evaluation lean each time. During replay the physics keeps running past a fall and past the selected time limit. Click Replay again to start over, or **Resume training** to continue the interrupted generation.

The chart below the HUD shows training loss for the last 100 completed generations. Loss is the maximum reward for the configured duration minus the parallel episodes’ mean accumulated task reward, plus the energy penalty. Standing has a ceiling of 1 point per second. Crouch earns 0.5 points per balanced second plus up to 2 points per second for depth. In mixed training the chart averages each action’s loss divided by its maximum reward per second. Lower is better. The line breaks when the selected actions, duration, energy weight, or actuation noise changes. For Standing, the mean standing time just below the chart measures seconds upright across the latest training episodes. The chart history is saved with the checkpoint. Older checkpoints start collecting loss samples on their next completed generation.

Use **−** and **+** under **Energy penalty** to adjust the cost in points per kilojoule, from 0 to 10 in steps of 0.25. The default is 0.50. Changing the weight rescores all retained actors using their recorded reward and energy. Changing the noise reruns those leans with the fixed evaluation seed. The HUD shows reassessment status, then the champion’s mean standing time and updated score. Edits work during training, pause and replay. A reassessment preserves training progress and loss history. The HUD shows the last generation’s mean movement and holding energy in joules, and their combined contribution to loss. The selected weight is saved immediately in `energy-weight.json` beside the checkpoint and also applies in headless training.

Use **−** and **+** under **Muscle actuation noise** to set the standard deviation from 0% to 10% of the full excitation range, in steps of 0.5 percentage points. The default is 1%. At each 60 Hz tick independent Gaussian noise is added to each muscle command after PPO samples the action. Excitations are bounded to [0, 1] before activation builds up. Set the noise to 0% to disable the disturbance. PPO still samples actions for exploration.

Each training rollout and preview episode keeps its starting settings. The next champion comparison uses the latest controls, and both candidates receive identical disturbances on each evaluation lean, and restarting replay repeats the same noise sequence. The selection persists in `actuation-noise.json` in the run directory. For headless runs, that file accepts a single number such as `1.5` for 1.5%.

The work estimate multiplies the applied hinge torque in newton-metres by the measured angular travel in radians at each 180 Hz feedback step, and sums the magnitudes across joints. Driving and braking both count. Holding still contributes zero mechanical work. Holding a pose also costs energy. The trainer sums the flexor and extensor pulls at each joint, weighted by torque capacity, and integrates that effort over time. At the shoulders and spine it estimates gravitational torque from the mass and horizontal lever arm of the supported body segments. It counts the larger of the hinge-axis load and applied net torque. The shoulder and trunk axes each carry their projected share. This charges each shoulder for supporting its arm even when the arms balance each other at the spine. The holding coefficient of 0.4 W per N·m is a simulation tuning assumption. This estimate assumes unsupported arms and torso during standing.

The energy weight applies to the sum of movement and holding energy. A zero weight disables both contributions to the energy penalty. Each checkpoint also records an independent active-only effort estimate in joules, integrating normalized active pull times joint capacity times 0.4 W/(N·m). The per-action reports include absolute joint work, holding energy, active and passive pull, raw torque, clipping frequency and bounded reflex contribution for the most recent training rollout.

The shared checkpoint is `training/runs/balance-v2/cohort.pt`, or `cohort.pt` directly inside a custom `--run-dir`. It saves every member's weights, optimizer, ID and parent ID, the protected member, selection schedule, chart history, and the training RNG states. Reopening the trainer resumes the pool. The energy, noise and duration controls apply across targets.

Use a fresh directory for the first run with these muscles. Resuming requires the same dynamics, muscle parameters, channel order, observation schema, reward version and control rates. Loading an older cohort or starting in a directory containing a legacy controller produces an error and preserves the files.

The default `--device auto` selects the CUDA device shared by Hotfish and PyTorch when available. The trainer reports the selected devices at startup. Hotfish runs the batched physics, with Torch reading pose, joint and contact tensors and writing motor commands through GPU-shared DLPack buffers. Observations, rewards, trajectories, policy inference and PPO optimization stay on that GPU. Scene setup, episode reset, checkpointing and preview mesh updates use the host. The CPU path also works on systems without CUDA sharing.

For a bounded GPU run without the preview, use the following command. Omit `--generations` to train indefinitely. `--num-envs` defaults to 12 episodes per update. The trainer rounds this up to evenly divide the episodes among the checked actions, with at least one per action.

```sh
conda run --no-capture-output -n 3.14 python -m training --headless --device cuda --num-envs 12 --generations 2 --run-dir training/runs/test
```

The trainer uses Hotfish, PyTorch, NumPy, SciPy, Pillow and filelock. Headless mode uses an offscreen graphics device to read the asset's bind pose. The trainer can run independently of Miranda's conversation service.

## Body and policy

The physics model derives its dimensions and attachment points from `app/assets/miranda.blend`. A free pelvis carries a rigid torso/head, thighs, shins, feet, shoulder girdles, upper arms and forearms/hands. The rig has 23 independently actuated axes and 46 opposing muscles. Each hip has flexion, abduction and axial rotation. Each ankle has pitch and roll, each forefoot flexes, and the trunk can pitch, bend sideways and twist. The wrist and forearm axes belong to the later reaching stage. Activation builds with a 60.73 ms time constant. Coactivation increases damping. At neutral, the symmetric muscle curves have zero first-order elastic stiffness. Muscle torques, gravity, compliant joint constraints and contact with the ground determine the pose. Each knee has a physical flexion stop calibrated from its bind pose to leave about 15° between thigh and shin in a deep crouch. The stop engages eight degrees early in the hinge plane to allow for compliance during impact. The loaded knee regression measures the visible hip–knee–ankle angle on both sides of the current rig. The replay tool uses the original physics when opening an archived Stage 1 checkpoint. Both shoe soles start flat on the ground. The reset varies forward pitch about the ankles and applies a small sideways balance disturbance. Existing standing champions are reassessed on these starts. During Standing, a fall ends the episode when pelvis height drops below 67% of standing height, the torso tilts past 60 degrees, or the pelvis tilts past roughly 63 degrees.

PPO chooses 46 excitation targets at 15 Hz. Each of the four 60 Hz ticks draws independent excitation noise. Within each tick, three 180 Hz updates read joint angle and velocity, add bounded spinal and stance excitation, update activation, and calculate force from length, lengthening speed and passive extension. Each update sends one clipped, signed torque command per joint to Hotfish for eight integration substeps. The training and preview paths share this sequence. For isolated measurements, construct either task with `reflexes=False`. Each shoulder has its original fore/aft motion plus a mirrored inward/outward hinge at the shoulder girdle. Its relaxed angle is derived from the upper arm’s bind direction so gravity can bring the arm toward the side. PPO can actively lift it away again. The feet can lift or slip and the pelvis is free to fall.

The actor and critic both see body orientation and motion, joint angles and rates, foot loads, limb positions, activations, and two signals for each of the 46 muscles. **Strain** estimates the signed change in length divided by resting length from joint angle and a constant moment arm. **Tension** is normalized active plus passive pull. It can exceed one. Opposing muscles can both report tension while producing little net joint torque.

The network has 24 hidden units. Its goal inputs reserve task selectors, requested planar velocity and turn rate, a seat position, and bilateral reach positions and grip amounts. Positions are relative to the pelvis. Planar velocity commands use its horizontal heading. Standing supplies the stand selector and zeros for the remaining commands. Crouching activates the crouch selector in the same observation layout. Training walking, sitting or grasping will require the corresponding scenes, rewards and examples. Finger actuation will also be needed for grasping.

During rollouts the actor samples Gaussian muscle commands and applies a sigmoid to produce bounded excitations. A separate critic estimates the remaining reward. The trainer collects complete episodes from randomized starts, estimates advantages with GAE and updates both networks with clipped PPO. PyTorch backpropagates through the networks. PPO treats the sampled physics trajectories as experience.

Standing rewards survival, with additional credit for upright posture, staying near the start and economical activation. The updated actor and its member’s retained actor are evaluated without exploration on the same two starting leans. The actor with the longest mean time balanced becomes the preview champion. When standing times tie, the energy-weighted task score decides. PPO also receives a one-time penalty for falling. Its energy cost per tick is capped at 0.5 points per simulated second so a costly recovery can still pay off. The HUD and evaluation scores continue to charge the full movement and holding estimate. The console reports the PPO optimization loss and champion standing time separately. The HUD chart tracks the active objective across updates. Training continues after a controller reaches the selected test duration.

## Checking the actuator

Run the muscle and posture tests from the project root. The sweep needs only PyTorch. The loaded-hinge fixture and animated replay use Hotfish.

```sh
python -m unittest training.test_balance training.test_muscles training.test_standing
python -m training.probe_balance
python -m training.probe_muscles --sweep > torque-after.csv
python -m training.probe_muscles --load > load.csv
python -m training.replay_muscles training/benchmarks/muscles-v1/champion-cohort.pt crouch.gif
```

The first-pass measurements include torque curves, a two-generation GPU baseline, a zero-energy-weight control and a deterministic replay. [Benchmark report](benchmarks/muscles-v1/README.md)

## Three-dimensional balance

The solver supplies a world-space net contact force for each rigid body after every 180 Hz feedback step. Each foot has separate hindfoot and forefoot colliders. The two hindfoot pieces contribute to the same observed load. The trainer filters upward loads over 35 ms and drops a patch immediately when its load falls below 3 N or its lowest point rises above 3.5 cm. The support location is a load-weighted estimate from the collider centres. Hotfish supplies no per-contact pressure distribution through this tensor.

The policy observes filtered hindfoot and forefoot loads, sole clearance, foot velocity, contact duration, and centre-of-mass velocity. Velocities are differenced in world space before conversion to the pelvis heading frame. Standing and crouch request zero planar velocity. The stance response compares measured with requested velocity and distributes bounded ankle excitation over loaded feet. An airborne foot contributes zero, including on its first unloaded sample.

The serial joint frames share the original segment's mass, bind-space centre of mass and inertia. Their collision boxes tile the previous volume. The skinned mesh uses the relative rotation between the first parent and final child of each chain and writes each bone once. The [Stage 2 measurements](benchmarks/balance-v2/README.md) include single support, flight, and independent swing-foot placement with the pelvis supported.
