# Miranda marker-tracking motor policy

The default PPO actor tracks twelve moving landmarks on Miranda's physical rig at 60 Hz. Both feet, knees, hands, elbows and shoulders have individual targets. The pelvis and nose each have one. The nose uses a point on the head rigid body between the two facial bind landmarks.

Each of the 358 inputs is live feedback. Nine describe gravity and pelvis velocity, 62 describe joint angles and speeds, 155 describe muscle reference angles, activations and normalized opposing pulls, 96 describe contact forces on 32 bodies, and 36 give each target's XYZ displacement from its corresponding body marker in the pelvis frame. The actor maps these through 2048 SiLU, 2048 SwiGLU, 2048 SiLU and 1024 SiLU layers to 93 muscle commands. A separate value network trains alongside it.

The trainer generates rig-limited reference clips for standing, crouching and returning to stand, walking, running, ascending three stairs, reaching, grasping and looking around. Only marker positions from the clips enter the tracking objective. The reward scores the average and worst marker, charges muscle energy, and terminates falls. Grasping also requires actual pad contact and, at higher levels, lifting the object. Each difficulty mixes all eight skills. Promotion requires two validation sweeps with at least 75% success on every tested skill and level.

## Supervised marker pretraining

A fresh marker actor receives 4,096 supervised updates before its first PPO rollout. Each training example starts at a sampled pose in one of the eight predefined animations from 192 clips. Each skill has its three original clips plus 21 variants spanning difficulty, tempo, arm posture and gaze. The physical pose and all twelve target tracks are recomputed together. Joint and pelvis velocities come from adjacent frames. The labels are the twelve XYZ marker positions in each of the next six frames (100 ms). Validation uses separate 16-frame segments of the same clips.

At each tick the actor sees its simulated body state and the next requested marker displacements. The supervised loss adds mean squared 3D marker distance (m²) to a weighted mean muscle power (kW). Power integrates both antagonist holding costs and absolute joint work over each 100 ms window. Use `--pretrain-energy WEIGHT` to set the coefficient (default 0.0004 m²/kW). Zero gives marker-only training. The training journal records tracking RMS and power separately. PPO uses its own `--energy` coefficient. PyTorch differentiates it through the actor's muscle commands, the antagonistic force law and the articulated motion. The short rollout uses measured segment masses and inertias, free pelvis motion, gravity, and an approximation to stance contacts. The full Hotfish solver takes over for PPO, including falls, object contact and energy cost. Marker RMS in the chart is measured in metres.

Use `--pretrain-steps N` on a fresh `train` run to change the budget, or `--blank` to enter PPO immediately. The trainer selects the snapshot with the lowest held-out supervised loss, saves it in `pretrained.pt`, and uses it to initialise PPO. Stop and resume work in either phase. Loading a trained actor via `--from` goes straight to PPO unless a pretraining budget is supplied. To resume an earlier PPO-only experiment, pass its original run directory.

At the handoff, the trainer tests seven muscle-command gains on matched Hotfish resets covering all eight skills. It selects the gain with the highest mean integrated physical reward over trials capped at two seconds. The raw supervised actor stays in `pretrained.pt`; the scaled final layer and PPO state are saved in `latest.pt`.

PPO begins with 0.30 s, 0.70 s and 1.50 s trials at the easiest level. Each stage requires two successful validation sweeps over all eight actions before the duration increases. It then trains on full clips at three difficulty levels, rehearsing earlier levels and testing their retention. Grasp completion is tested at its authored deadline. Standalone evaluation and preview use full clips. Earlier runs resume their original curriculum.

## Launch from the Miranda checkout

Run `python -m training` from the repository root. The dashboard resumes `training/runs/markers-deep/latest.pt` or starts marker pretraining in `training/runs/markers-deep`. Reopening the dashboard attaches to an existing trainer for that directory. The background worker runs until the curriculum completes and continues after the preview closes. Its PID is printed on startup and its output goes to `trainer.log` in the run directory. Use **Stop training** below the loss chart to finish the current update, save it and exit the worker. **Start training** resumes the same run. Both controls work while playback is paused. A worker launched before these controls were installed stops at its last saved update.

The preview shows the current curriculum skill and level and checks for a newer actor every 30 seconds, including while paused. The chart tracks the last 120 updates and refreshes about once a second. New workers report the mean PPO loss used for backpropagation. Existing logs with only critic mean squared error are charted under that label. Use `python -m training --run PATH` for another run, or `python -m training watch --help` for skill and asset overrides. The explicit train, tune, evaluate, preview and export subcommands also work from the repository root.

## First run on the RTX 4090

Use the Python environment in which Hotfish and CUDA-enabled PyTorch already work together. Run from the directory containing this file. The tested CPU environment used Python 3.12, PyTorch 2.10 and Hotfish 1.3.2. If using an unpublished Hotfish build, check compatibility before installing the pinned requirements.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -q
python -m miranda_motor train --run runs/markers-deep --backend cuda \
  --lanes 64 --steps 128 --updates 1000 --eval-every 25 --eval-lanes 8
```

Training does not require Blender or any legacy project imports. The body data come from the supplied Miranda dimensions, inertias and joint limits combined with the 162 bind landmarks extracted from `miranda.blend`.

`--backend cuda` requires shared CUDA buffers on the chosen Vulkan device. The default `auto` falls back to PyTorch on CPU and host copies. Hotfish still requires Vulkan. On an unfamiliar machine start with two lanes and short batches. Check the printed device and samples per second before a long run. I used 64 lanes as a starting configuration for the 4090. Throughput on that GPU remains unmeasured.

Resume after interruption or after the requested update budget.

```bash
python -m miranda_motor train --run runs/markers-deep --resume --backend cuda --updates 1000
python -m miranda_motor evaluate runs/markers-deep/latest.pt --skill stand --level 1 --lanes 32 --seed 96021
python -m miranda_motor preview runs/markers-deep/latest.pt --asset /path/to/miranda.blend --skill stand --level 0
```

Resume restores training settings, optimiser, actor, critic, random sampling state and curriculum. It starts fresh episodes. An interrupted simulator trajectory cannot be reproduced exactly. A new run refuses to overwrite a populated directory. Use `--from` for a fresh optimiser and course.

Version 1 motor checkpoints upgrade automatically when loaded for preview, evaluation, transfer or resume. Existing joint channels retain their weights and optimiser moments. The two new joints start with neutral mean commands. Resumed training writes version 2 at its next checkpoint.

## Preview Myodyssey on Miranda

From the repository root in the training environment, run the two previews with the same skill, terrain, difficulty and seed.

```sh
python -m training --myodyssey --skill walk --terrain steps --level 0 --seed 713
python -m training preview training/runs/markers-deep/latest.pt --skill walk --terrain steps --level 0 --seed 713
```

The comparison accepts `stand` (default), `crouch`, `walk` and `run`. Both previews default to a flat floor. The optional steps are 3.5–7 cm high and perturb the same reference gait. The terminal prints elapsed simulated time, forward displacement and the task verdict at each reset.

The sibling package `training/myodyssey_adapter` runs NJIT's released tracking policy and muscle geometry on CPU, with Miranda's usual Hotfish simulation and Blender skin. It uses Miranda's motion targets for six future reference frames and measures her live pelvis and hinge state. Source forward kinematics reconstructs the tracked body landmarks. The 11×11 heightmap samples the same boxes that Hotfish collides with. The adapter converts each of the 354 excitations into opposing pulls on Miranda's corresponding joints using learned moment arms, anatomical force capacity and a bind-pose joint mapping. Miranda's fingers, neck and head have no matching source actuators and receive no policy drive. This measures transfer to Miranda's body at her 60 Hz control rate. The authors' tracking scores use their own body, reference clips and a 100 Hz controller. [Myodyssey code and paper](https://github.com/NJITBioDynamics/myodyssey)

On a fresh training environment, install the optional inference dependencies once:

```sh
python -m pip install mujoco huggingface_hub pyyaml
python -m pip install --no-deps -r training/myodyssey_adapter/requirements.txt
```

The preview uses `training/runs/myodyssey/myodyssey_policy.pt` if present. Otherwise it downloads the pinned terrain-capable release into the Hugging Face cache. For an offline checkpoint at another location, use `python -m training preview --myodyssey /path/to/myodyssey_policy.pt`. [Official weights](https://huggingface.co/BioDynamicsLab-NJIT/myodyssey-fullbody)

## Legacy command-conditioned checkpoints

The following sections describe the earlier command-conditioned actor and its bootstrap and transfer experiments. Loading a checkpoint from that architecture selects the corresponding trainer and simulator.

### Earlier architecture

There are 31 actuated hinges with 62 opposing virtual muscles. These are joint-space contractile pairs with approximate length and velocity curves. They do not model individual anatomical tendons, wrapping, biarticular moment arms or independently articulated fingers. Each hand has a wrist, a thumb pad and a coupled four-finger pad. Separate neck and skull boxes articulate at the neck base (pitch) and skull base (yaw). The initial manipulation task uses the left hand.

The 60 Hz policy receives 330 numbers. They include the task and clock, root and trunk orientation, velocities, centre of mass, angles and angular rates, filtered references, activations, previous action, sole loads, clearance and object observations. The final eight channels are reserved for the example extension. The policy produces 93 unconstrained Gaussian variables. PPO scores the sampled values before the muscle transform.

| Action block | Effect |
| --- | --- |
| 0–30 | Equilibrium angle, scaled to joint range and filtered |
| 31–61 | Signed differential recruitment, limited by available activation |
| 62–92 | Common recruitment of both antagonists, including full release |

For common activation `c` and signed drive `u`, the excitations are `c ± tanh(u) min(c,1−c)`. Both muscles are charged for holding tension. At equal activation around equilibrium, the active small-displacement stiffness scales approximately as `2 c × 0.55 × capacity × length_factor / stretch_width`. With both muscles off the active restoring torque vanishes. At full common activation there is no extra recruitment headroom. The test suite checks this trade-off and the sign of restoring torque.

The policy sets excitation and equilibrium once per tick. Muscles integrate at 180 Hz and Hotfish takes eight substeps each time. Power and work are heuristic effort costs. The default `--energy 0.04` charges both active force and absolute joint work, integrated once. These values are unsuitable for metabolic estimates or comparison with the old trainer's penalty.

### Bootstrap and physical learning

1. Generate stand, crouch, walking, running and grasp trajectories offline. Estimate static loads, use approximate stance load sharing in gait and solve for muscle commands. A first pinch starts with an open hand around the block and a closing command. Later trials require reaching forward.
2. Fit a linear layer on cosine features of normalised episode time at three difficulty settings. A separate station-feedback layer starts with nonzero ankle responses to displacement and speed. These weights are editable by PPO from the first update. The shared nonlinear feedback network initially contributes zero.
3. Run the policy alone in the articulated simulator. No reference angles, target root motion, animation reward, grip constraint or standing controller are applied during PPO. The actor retains its learned time dependence and a gait clock. It can therefore exploit timing. To test feedback and robustness, use fresh seeds and vary noise. Test recovery separately from initial stability.
4. PPO updates the shared state network, time-dependent command weights, station response and exploration scales. Value estimates bootstrap across rollout cuts. Falls and visible task deadlines end the return. Evaluation uses the mean action and the configured excitation noise.

Regenerate the bootstrap with `python -m miranda_motor init --output rebuilt.pt`. For an ablation, train in another run directory with `--blank` and omit `--from`. This disables the offline fit and ankle response. Raw zero still gives 50% co-activation. A genuinely passive test requires common drive −1, zero noise and time for existing activation to decay.

## Skill tests and promotion

Each row runs at levels 0, 0.5 and 1 in order. The table lists physical goals. Exact tolerances and dense rewards are in `miranda_motor/tasks.py`.

| Skill | From first to final level | What the verdict checks |
| --- | --- | --- |
| Stand | 1.5 to 6 seconds, widening initial tilt and lateral velocity | Stable fraction of episode, loaded feet, low drift, slow and upright finish |
| Crouch | 8, 22 and 36 cm pelvis drop | Bilateral support, knees flexed, sustained low phase, distinct recovery and steady finish |
| Walk | 0.30, 0.825 and 1.35 m/s | Forward speed, direction, bounded slip, advancing alternating strikes, little flight |
| Run | 1.6, 2.4 and 3.2 m/s | Gait checks plus genuine flight followed by alternating landings |
| Grasp | Pinch, then lifts of 10 and 14 cm | Opposing loads, object geometry, support clearance, stable grip through the final 0.12, 0.46 or 0.80 seconds |

The 90 g block is dynamic. Net pad loads and oriented-box separation approximate contact. See `Hotfish-Physics-Devnote.md` for exact pair reporting. A stable pinch on the pedestal is sufficient only for level zero. The isolated hand test uses a kinematic forearm to separate grip mechanics from whole-body learning.

The course advances after two consecutive evaluation sweeps with at least 75% success on the current level, 62.5% on every previously passed skill and difficulty and no invalid physics states. A quarter of the training lanes normally rehearse passed commands, including easier levels of the current skill. After a regression the share increases to 45%, with extra practice for the failing commands. When enough lanes are available each passed command has dedicated lanes. Smaller runs sample passed commands at episode resets.

At the final stage roughly 60% of lanes sample earlier commands. The last two sweeps must each reach 75% **on every one of the 15 skill and difficulty combinations**. This is a candidate-selection threshold. For a stronger independent assessment, run larger fresh batches after selection.

```bash
for level in 0 0.5 1; do
  python -m miranda_motor evaluate runs/foundation/base.pt --skill base --level "$level" --lanes 64 --seed 712349
done
```

All skills start from the measured bind configuration with mild perturbations. This version tests discrete episodes. It does not establish continuous transitions such as walking into a crouch, stopping from a run, or carrying the block. Those are useful subsequent transfer tests.

## Extending the base

```bash
python -m miranda_motor tune --from runs/foundation/base.pt --run runs/reach --backend cuda --updates 500
python -m miranda_motor evaluate runs/reach/latest.pt --skill all --level 1 --lanes 32 --seed 83109
```

The example samples a fixed reachable point in world space, then discards the generating angles. The left palm must finish within 4 cm for 0.25 seconds while passing the standing test. The extension sees an enable flag, the target relative to the palm and pelvis, and a hold fraction. The default freezes the base and trains an additive network using shared features and the new goal. When disabled it contributes exactly zero. The optimiser test checks both the mean and standard deviation for all five original commands after a real update. A frozen base cannot repair a failing earlier skill.

Use `tune --full` in a separate run to update the shared policy as well. It rehearses the original commands. Resume that run with `tune --full --resume`. For either mode the last sweep includes all 18 combinations. The output is `reach.pt`.

For another action, start from the same validated base. Copy the pattern in `transfer.py` and define a physical target, a reset sampler, observable errors, a reward rate and an independent success test. Select the closest existing task command for the underlying movement. The included reach example uses stand. Route the new task in `world.py`, `course.py` and the viewer. For several extensions in one actor, assign separate gates and heads so a new adapter cannot overwrite a previous one. Change the schema and migrate weights explicitly if sensor order or the muscle map changes.

## Measuring the contribution of PPO

The short stand can pass at initialisation. Test an updated actor against the bootstrap on the same perturbations, then run the same trained command layer with all state feedback removed.

```bash
python -m miranda_motor evaluate runs/foundation/latest.pt --skill stand --level 1 \
  --lanes 32 --seed 9201 --compare initial.pt --phase-only
```

The three JSON lines report the current policy, the comparison policy and the current actor with only its task and timing weights. The muscle physics, including intrinsic stiffness, still operates in that last condition. Compare success first, then stability, slip and effort at equal success. If the current policy and the timing-only run both pass, that trial has little power to distinguish reactive balance. If the initial and current policies are indistinguishable across fresh perturbations, there is no evidence yet that PPO improved that skill.

## Diagnostics and files

- `train.jsonl` records rollout speed, active task fraction, successful and failed episodes, invalid states, effort, actor updates, exact Gaussian KL and validation results. A high average reward can coexist with zero physical successes.
- `latest.pt` resumes training. `best-NN.pt` is a candidate for a stage. `pass-NN-SKILL.pt` records the actor that cleared it. Only the final all-skill test writes `base.pt`.
- If learning stalls, first compare `latest.pt` against `initial.pt` at identical seeds. For gait inspect steps, flight fraction, mean speed and slip. For grasp inspect peak lift and final continuous grip duration. Increasing effort cost alone can make stillness attractive.
- The viewer uses the original Blender file. Space pauses, R restarts, V changes view, B shows physical boxes, G gives a closer view of the object or reach goal, and Escape exits.
- `python -m tests.test_hands` runs the isolated physical grip fixture. The command below exports a numeric trajectory with world rigid poses and parent-relative Blender transforms. The exporter refuses to overwrite existing files.

```bash
python -m miranda_motor export initial.pt --asset /path/to/miranda.blend --skill stand --output example.npz
```

See `evidence/RESULTS.md` for the limited tests completed here and the remaining validation work.
