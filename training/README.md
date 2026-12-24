# Posture trainer

From the Miranda checkout, launch the trainer in the 3.14 environment.

```sh
conda run --no-capture-output -n 3.14 python -m training
```

In the training preview, drag with the middle mouse button to orbit Miranda, scroll to zoom, or Shift–middle-drag to pan. These controls also work while paused and during replay.

## Full-musculature standing

Open the training window with `python -m training full --ui`. It attaches to the trainer for the chosen `--run` directory, or resumes its saved learner and starts a worker if idle. Closing an attached window leaves its trainer running. Closing a window that started the worker saves it at an update boundary.

Select **Walking** in the full-control HUD to train Miranda to follow a pelvis target travelling forward at 1.2 m/s. The target starts at each lane’s initial horizontal pelvis position and advances toward her toes. Walking uses the usual upright pelvis height, fall checks and muscle energy cost. The walk command and requested velocity go to the existing policy inputs. Enable both **Standing** and **Walking** for mixed training. The preview cycles through the selected tasks. Selection changes take effect between PPO updates, including a fresh champion assessment for each selected task.

To start a separate walking run from an existing policy:

```sh
python -m training full training/runs/relaxed-ppo/best.pt --action walking --ui --run training/runs/walking --energy 0.5
```

Repeat `--action standing --action walking` for a mixed run. Preview and evaluate read the saved objectives. Use `--action walking` to isolate a walk. Walking assessments report pelvis tracking error, time-averaged tracking credit (lost after a fall), and how many lanes finished upright within 20% of the commanded distance from the target.

Use **Relax preview arms** above the pause button to release both shoulders and elbows during a live preview or replay. The switch starts off. Turning it on silences the arm muscles, including their actuation noise, and lets existing tension decay. Turning it off restores policy control in the same episode. Replay shows the change after its buffered frames play. The switch applies only to the preview.

Full-control PPO occasionally samples a shared ceiling on the common drive of both shoulders and elbows. Each idle training lane starts a trial after four simulated seconds on average and holds the ceiling for 0.75 s, or until the episode ends. The ceiling is sampled around the actor’s average arm drive minus 0.30, with a standard deviation of 0.18. PPO credits the sampled decision with subsequent rewards. The history records the number of starts and the fraction of lane ticks spent in these trials. Champion assessments and ordinary previews use the actor directly.

To fit a lower resting arm drive directly, run `python -m training.relax_arms training/runs/full-v1/best.pt --output training/runs/relaxed-arms/student.pt`. The default `--retain 0.10` targets 10% of the original common and differential drives on standing samples. Gradient descent adjusts the twelve shoulder and elbow output biases. The command evaluates both policies on matched fresh starts and saves the candidate for `python -m training preview training/runs/relaxed-arms/student.pt` or as the starting checkpoint of a new PPO run.

The HUD charts the shortfall from one reward point per simulated second. The energy, muscle noise and test duration controls take effect between PPO updates. A settings change re-evaluates the retained best policy before the next promotion. Pause takes effect after the current update. Replay uses the best policy with a half-second interpolated buffer and continues past falls and the test duration. The plain `full` command still runs headless.

Run these commands from the repository root in the 3.14 environment. Bootstrap distils the saved layout-8 champion into a standalone actor with 269 inputs and 67 absolute commands at 60 Hz. The teacher is used only for cloning and explicit teacher comparisons.

```sh
python -m training bootstrap --lanes 16 --ticks 145 --cold-ticks 180 --validation-ticks 100 --minibatch 512
python -m training evaluate training/runs/clone-v1/student.pt --lanes 6 --ticks 480 --noise 0.5 --seed 7713
python -m training full training/runs/clone-v1/student.pt --backend cuda --updates 1000
python -m training preview training/runs/full-v1/best.pt
```

Bootstrap writes to a fresh checkpoint and uses exact Blender landmarks by default. Use `--output` for additional fits. The full trainer defaults to the local clone when present, then to the shipped reference student. Each checkpoint records its landmark source. The trainer saves the best assessment, the resumable learner and JSONL history in `training/runs/full-v1/`. Run `python -m training full --resume --backend cuda --updates 1000` to continue a default run. Repeat any nondefault training settings when resuming. Use the preview command in another terminal to watch new best checkpoints during training. [Full-control protocol and assessment criteria](../devnotes/Miranda-Full-Control.md)

## Layout-8 baseline

The default run trains one 15 Hz PPO actor on standing in `training/runs/impedance-v1`. The actor has 284 inputs and 36 outputs. Ten outputs shift the resting angle of a muscle pair, twelve change its directional recruitment, and ten adjust co-contraction. Four more outputs set independent shoulder angles for raising or lowering each arm sideways and swinging it forward or back. Each shoulder target can move up to 0.8 radians from the bind pose at up to 2 rad/s. Its filtered value feeds back into the policy. Existing 32-output standing checkpoints resume with neutral shoulder commands and retain the learner, champion and optimizer history. The 60 Hz controller filters these requests. The 180 Hz feedback loop supplies all joint torque through the 46 muscles. Zero modulation reproduces the fixed-heading, double-support brace.

The standing target uses the original station and a calibrated pelvis height and torso orientation. Falls, tracking, loaded-foot slip and approach to joint stops affect the objective. Recovery training starts at zero effort weight. The **Energy penalty** buttons adjust it in steps of 0.05 points/kJ and rescore the incumbent using recorded movement and holding energy. Candidate promotion requires better recovery on paired independent pushes and maintenance of quiet stance. Run history is saved by generation in `history/`, including selection starts, actual optimized returns, clipping, failure causes and timing.

```sh
python -m training --impedance --headless --run-dir training/runs/my-standing-run
python -m training --zero-action
python -m training --preview-learner
python -m training.assess_stance held-out.json --checkpoint training/runs/impedance-v1/cohort.pt
python -m training.verify_impedance parity.json
```

The zero-action and learner switches change only the preview. Paused replay uses the same start and noise seed in both modes. The assessment compares zero modulation, the latest learner and each of four action-block ablations. Use `--actor elite` for the promoted policy. The diagnostic fixture and the held-out results are documented in the [standing benchmark](benchmarks/impedance-v1/README.md).

## Earlier mixed-action trainer

Open the original layout-6 cohort with `python -m training --run-dir training/runs/ppo-v3`. A custom directory starts the legacy trainer unless it already contains an impedance checkpoint or you pass `--impedance`. The following controls and mixed-action settings describe that legacy run.

Use the **Actions to train** checkboxes to select Standing, Crouch, or both. Both are checked by default. The trainer saves checkbox changes in `training-actions.json` in the run directory. Keep at least one action checked; use **Pause training** to suspend updates. In windowed or headless mode, `--target crouch` selects crouch for that launch. Repeat the option to specify multiple actions.

Each PPO update trains one cohort member on a fixed block of decisions from each assigned lane (64 by default). Each action gets its own lane quota, command and reward. Falls reset just the affected lanes before their next decision. Surviving lanes continue into the same member’s next block. The optimizer shuffles the transitions together. For each action, selection adds the time balanced to the energy-adjusted task score divided by the maximum reward per second. The score deduction is capped at half the time balanced. Mixed selection uses the harmonic mean across checked actions so a strong action cannot compensate for an immediate fall on another. Changing a checkbox keeps completed generations and starts a new collection for the selected mix.

The live preview cycles through the checked actions in order. A fall or timeout advances it to the next action and loads the latest champion. **Gen** counts completed PPO updates across the pool. **Champion #** identifies the actor loaded for the preview episode. The displayed time and score belong to the action on screen. Replay stays on that action until you resume or deselect it.

Members take turns collecting experience and updating their own actor, critic and Adam optimizer. Each retains its best tested actor. Removing an action reserves the departing champion while the other members adapt. Adding actions releases the reserved slot. Every 40 updates the four-member trainer screens 16 changes to the champion’s muscle recruitment on two fresh starts per action. Each trial holds one set of neural output biases for the entire episode. Left and right limbs explore matching changes, with opposite offsets for antagonists. A child must improve on the parent by at least 0.05 in the screening trials and beat the outgoing member by more than 0.05 on the regular selection suite. Only a mature, unprotected member can be replaced. The child starts with a new ID and optimizer.

**Crouch** rewards keeping the head low for the duration of the episode. The HUD shows the live height of the head joint above the floor in metres. The reward limits credit for bowing without also lowering the hips. Losing foot support, touching down with another body part, or tipping too far ends the trial. Both tasks use the same muscle geometry and torque calculation. Fresh policies initialized in crouch start with a shallow knee bend.

The window shows the best evaluated controller driving Miranda's skinned Blender mesh. The readout shows the pool generation, champion ID, mean standing time on the evaluation starts, and elapsed time in the current preview episode. A fall or the selected time limit starts a fresh episode with a small random lean. Each reset picks up the latest champion. A separate process keeps training until you close the window or press Ctrl+C.

Drag the **Test run duration** slider below the noise controls to choose 1–120 simulated seconds in whole-second increments (default 30). Releasing the slider saves the choice in the run directory’s `duration-seconds.json`, which headless training also reads. Changing the duration restarts the live preview and reassesses champions and challengers at the new limit. Training continues at the configured decision budget.

**Pause training** freezes the preview and suspends the worker between physics steps. **Replay** starts the saved champion from the same evaluation lean each time. Replay buffers fixed 60 Hz physics poses in a background worker and plays them at 1× wall-clock speed. The window interpolates positions and rotations between ticks. Playback starts with 0.5 seconds of poses ready (30 physics ticks). If the buffer runs dry, the HUD displays progress while the same half-second buffer refills. Pressing Replay again reuses the recorded prefix when available. Replay continues past falls and the selected time limit. Click Replay again to start over, or **Resume training** to continue the interrupted generation.

The HUD chart shows task loss per scheduled simulated second for the latest 100 updates. It subtracts earned task reward from the action’s reward ceiling and adds the full measured energy penalty. Mixed training divides each action’s result by its reward ceiling before averaging. Lower is better. The console reports the PPO optimizer loss separately. The training time below the chart averages completed episodes in the block and is shown when an episode has ended.

Use **−** and **+** under **Energy penalty** to adjust the cost in points per kilojoule, from 0 to 10 in steps of 0.25. The default is 0.50. Changing the weight rescores all retained actors using their recorded reward and energy. Changing the noise reruns those leans with the fixed evaluation seed. The HUD shows reassessment status, then the champion’s mean standing time and updated score. Edits work during training, pause and replay. A reassessment preserves training progress and loss history. The HUD shows the last generation’s mean movement and holding energy in joules, and their combined contribution to loss. The selected weight is saved immediately in `energy-weight.json` beside the checkpoint and also applies in headless training.

Use **−** and **+** under **Muscle actuation noise** to set the standard deviation from 0% to 10% of the full excitation range, in steps of 0.5 percentage points. The default is 1%. At each 60 Hz tick independent Gaussian noise is added to each muscle command after PPO samples the action. Excitations are bounded to [0, 1] before activation builds up. Set the noise to 0% to disable the disturbance. PPO still samples actions for exploration.

Each training rollout and preview episode keeps its starting settings. The next champion comparison uses the latest controls, and both candidates receive identical disturbances on each evaluation lean, and restarting replay repeats the same noise sequence. The selection persists in `actuation-noise.json` in the run directory. For headless runs, that file accepts a single number such as `1.5` for 1.5%.

The work estimate multiplies the applied hinge torque in newton-metres by the measured angular travel in radians at each 180 Hz feedback step, and sums the magnitudes across joints. Driving and braking both count. Holding still contributes zero mechanical work. Holding a pose also costs energy. The trainer sums the flexor and extensor pulls at each joint, weighted by torque capacity, and integrates that effort over time. At the shoulders and spine it estimates gravitational torque from the mass and horizontal lever arm of the supported body segments. It counts the larger of the hinge-axis load and applied net torque. The shoulder and trunk axes each carry their projected share. This charges each shoulder for supporting its arm even when the arms balance each other at the spine. The holding coefficient of 0.4 W per N·m is a simulation tuning assumption. This estimate assumes unsupported arms and torso during standing.

The energy weight applies to the sum of movement and holding energy. A zero weight disables both contributions to the energy penalty. Each checkpoint also records an independent active-only effort estimate in joules, integrating normalized active pull times joint capacity times 0.4 W/(N·m). The per-action reports include absolute joint work, holding energy, active and passive pull, raw torque, clipping frequency and bounded reflex contribution for the most recent training rollout.

The shared checkpoint is `training/runs/ppo-v3/cohort.pt`, or `cohort.pt` directly inside a custom `--run-dir`. It saves every member's weights, optimizer, ID and parent ID, the protected member, selection schedule, chart history, and the training RNG states. Reopening the trainer resumes the pool. The energy, noise and duration controls apply across targets.

Use a fresh directory for the first run with these muscles. Resuming requires the same dynamics, muscle parameters, channel order, observation schema, reward version and control rates. Loading an older cohort or starting in a directory containing a legacy controller produces an error and preserves the files.

The default `--device auto` selects the CUDA device shared by Hotfish and PyTorch when available. The trainer reports the selected devices at startup. Hotfish runs the batched physics, with Torch reading pose, joint and contact tensors and writing motor commands through GPU-shared DLPack buffers. For CUDA control, each world reserves its maximum contact capacity at setup (2,400 slots per environment for the current rig and floor). Physics and feedback packing run in order on the Vulkan queue, and the CUDA stream waits for the packed feedback before calculating the next torque. Observations, rewards, trajectories, policy inference and PPO optimization stay on that GPU. Scene setup, episode reset, checkpointing and preview mesh updates use the host. The CPU path also works on systems without CUDA sharing.

CUDA control compiles the muscle, reflex, feedback, observation and reward calculations with PyTorch Inductor by default in training, evaluation, preview and replay. Pass `--no-compile-control` for eager CUDA execution. The first use of a new graph or shape incurs compilation time and requires a working PyTorch CUDA/Triton compiler. CPU control uses eager Torch. Fused floating-point arithmetic can change a simulated trajectory over time, so keep the execution mode consistent when comparing runs.

For a bounded GPU run without the preview, use the following command. Omit `--generations` to train indefinitely. `--num-envs` defaults to 12 training lanes. Lanes are divided as evenly as possible in checkbox order, with at least one lane per action. For example, 12 lanes with both actions enabled collect 384 decisions each at the default block size.

```sh
conda run --no-capture-output -n 3.14 python -m training --headless --device cuda --num-envs 12 --generations 2 --run-dir training/runs/test
```

The trainer uses Hotfish, PyTorch, NumPy, SciPy, Pillow and filelock. Headless mode uses an offscreen graphics device to read the asset's bind pose. The trainer can run independently of Miranda's conversation service.

## Body and policy

The physics model derives its dimensions and attachment points from `app/assets/miranda.blend`. A free pelvis carries a rigid torso/head, thighs, shins, feet, shoulder girdles, upper arms and forearms/hands. The rig has 23 independently actuated axes and 46 opposing muscles. Each hip has flexion, abduction and axial rotation. Each ankle has pitch and roll, each forefoot flexes, and the trunk can pitch, bend sideways and twist. The wrist and forearm axes belong to the later reaching stage. Activation builds with a 60.73 ms time constant. Coactivation increases damping. At neutral, the symmetric muscle curves have zero first-order elastic stiffness. Muscle torques, gravity, compliant joint constraints and contact with the ground determine the pose. Each knee has a physical flexion stop calibrated from its bind pose to leave about 15° between thigh and shin in a deep crouch. The stop engages eight degrees early in the hinge plane to allow for compliance during impact. The loaded knee regression measures the visible hip–knee–ankle angle on both sides of the current rig. The replay tool uses the original physics when opening an archived Stage 1 checkpoint. Both shoe soles start flat on the ground. The reset varies forward pitch about the ankles and applies a small sideways balance disturbance. Existing standing champions are reassessed on these starts. During Standing, a fall ends the episode when pelvis height drops below 67% of standing height, the torso tilts past 60 degrees, or the pelvis tilts past roughly 63 degrees.

PPO chooses 46 excitation targets at 15 Hz by default. Each 60 Hz tick draws independent excitation noise. At 30 Hz the policy holds each target for two ticks. Within each tick, three 180 Hz updates read joint angle and velocity, add bounded spinal and stance excitation, update activation, and calculate force from length, lengthening speed and passive extension. Each update sends one clipped, signed torque command per joint to Hotfish for eight integration substeps. The training and preview paths share this sequence. For isolated measurements, construct either task with `reflexes=False`. Each shoulder has its original fore/aft motion plus a mirrored inward/outward hinge at the shoulder girdle. Its relaxed angle is derived from the upper arm’s bind direction so gravity can bring the arm toward the side. PPO can actively lift it away again. The feet can lift or slip and the pelvis is free to fall.

The actor and critic both see body orientation and motion, joint angles and rates, foot loads, limb positions, activations, and two signals for each of the 46 muscles. **Strain** estimates the signed change in length divided by resting length from joint angle and a constant moment arm. **Tension** is normalized active plus passive pull. It can exceed one. Opposing muscles can both report tension while producing little net joint torque.

The default actor and critic each have 24 hidden units. The wide option uses three hidden layers of 256, 256 and 128 units. Its goal inputs reserve task selectors, requested planar velocity and turn rate, a seat position, and bilateral reach positions and grip amounts. Positions are relative to the pelvis. Planar velocity commands use its horizontal heading. Standing supplies the stand selector and zeros for the remaining commands. Crouching activates the crouch selector in the same observation layout. Training walking, sitting or grasping will require the corresponding scenes, rewards and examples. Finger actuation will also be needed for grasping.

During rollouts the actor samples Gaussian muscle commands and applies a sigmoid to produce bounded excitations. A separate critic estimates the remaining reward. The trainer collects fixed blocks from randomized starts, estimates advantages with separate bootstrap and trace masks, and updates both networks with clipped PPO. The last live decision in a block bootstraps from its final observation. Falls and invalid physics terminate the return. An optional `--episode-decisions` training timeout bootstraps from the last live observation and starts a new trace after reset. PyTorch backpropagates through the networks. PPO treats the sampled physics trajectories as experience.

Standing rewards survival, with additional credit for upright posture, staying near the start and economical activation. The updated actor and its member’s retained actor are evaluated without exploration on the same four starting leans. Two fixed regression leans are accompanied by two seeded disturbances that rotate every ten updates. A suite change triggers reassessment of all retained actors. The preview shows the highest-ranked retained actor across the selected actions. PPO also receives a one-time penalty for falling. Its energy cost per tick is capped at 0.5 points per simulated second so a costly recovery can still pay off. The HUD and evaluation scores continue to charge the full movement and holding estimate. The console reports the PPO optimization loss and champion standing time separately. The HUD chart tracks the active objective across updates. Training continues after a controller reaches the selected test duration.

Both tasks give full movement reward within 8° of the bind-pose alignment between chest and pelvis. Outside that range the reward decreases smoothly, approaching a maximum 20% reduction. Leaning the whole body together and twisting about the torso’s long axis preserve alignment. The standing and crouch scores, PPO returns, and champion comparisons all use this reward. On resume, older cohorts keep their weights and optimizer state and receive fresh evaluations. Each checkpoint records mean waist bend in degrees over surviving physics ticks per action in `muscle_reports`.

## Checking the actuator

Run the muscle and posture tests from the project root. The sweep needs only PyTorch. The loaded-hinge fixture and animated replay use Hotfish.

```sh
python -m unittest training.test_collection training.test_balance training.test_muscles training.test_standing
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

The three trunk hinges share one waist pivot. Their stops engage at 20° of backward bend, 32° of forward bend, 16° of side bend and 22° of twist. These are simulation settings. Ground impacts can briefly carry the torso past a stop. The preview distributes the resulting rotation over three lower-spine bones and keeps the head and shoulders aligned with the simulated chest.

Resuming an existing PPO cohort keeps its networks and optimizer state. On the first run with these trunk settings, the trainer clears the old scores and loss chart and evaluates the cohort again. The standalone replay tool uses the physics recorded for each archived checkpoint and exports interpolated GIFs at 50 frames per second.

## Continuous PPO training

The default four-member cohort keeps a separate continuing simulation for each member and action. A single learner skips evolution. To train a single wide policy at 30 Hz in the 3.14 environment:

```sh
python -m training --members 1 --architecture wide --decision-hz 30 --num-envs 12 --block-steps 64 --minibatch 1024 --run-dir training/runs/solo-wide
```

Reopen that directory to resume its settings. Each checkpoint contains the actor, critic, optimizer, observation statistics and random-generator states. Restarting a process creates fresh simulator episodes from the saved random streams. Pausing in the viewer retains the live solver state and any partially collected block.

Continuous observation channels use running means and variances saved with each policy. Discrete task selectors pass through directly. Statistics stay fixed during collection, PPO ratio calculation, evaluation and replay. Both networks receive the same updated statistics after optimization. At 30 Hz, discount and trace decay use the square roots of the 15 Hz values.

Each checkpoint records approximate KL, PPO clip fraction, critic explained variance, policy dispersion in Gaussian logit space, useful decisions per second, reset time, per-action effort clipping, and motor saturation by joint. The [Stage 3 benchmark](benchmarks/ppo-v3/README.md) includes throughput, held-out performance, and restart checks.
