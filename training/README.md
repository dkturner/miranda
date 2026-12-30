# Miranda training

Run `python -m training` from the repository root to train the [simple walker](simple/README.md) with live replay. The policy fits one recorded IK stride, learns to walk in closed loop from varied starts, then mixes randomized recovery with walking. The trainer saves and resumes `training/runs/simple/phases.pt`. Use `python -m training --help` for the schedule and worker options.

## Whole-body marker tracking

Run `python -m training watch` from the repository root to train and replay **walk imitation**. The dashboard starts or resumes `training/runs/imitate-walk/latest.pt` and attaches if its worker is already running. The worker continues after the window closes. **Stop training** lets the current update finish and save. **Start training** resumes the same run. The worker exits when the full walk passes.

The replay loops the current training stage from its saved seed with motor noise off. It picks up a new `best.pt` between trials. **Replay full walk** continues beyond the training stage until a fall or the end of the four-second clip. **Target skeleton** overlays the requested markers. The plot tracks the retained learner’s AVBD error and starts a new series when the horizon changes. **Rejected trial** means the trainer rolled back the proposed change. **Swing improved** means AVBD accepted a change to the leg motion. The replay label identifies the selected model, which can be older than the latest plotted update.

Use `python -m training --shared` for the eight-skill PPO dashboard. Use `--run PATH` to choose another directory. Existing checkpoints identify their training mode.

The shared PPO actor tracks twenty moving landmarks on Miranda's physical rig at 60 Hz. Both feet, knees, hands, elbows and shoulders have individual targets. The pelvis and nose each have one. Each heel, forefoot, thumb pad and finger pad also has a target. The nose uses a point on the head rigid body between the two facial bind landmarks.

The actor has 402 inputs. Nine describe gravity and pelvis velocity, 62 describe joint angles and speeds, 155 describe muscle reference angles, activations and normalized opposing pulls, 96 describe contact forces on 32 bodies, 60 give each target's XYZ displacement from its body marker in the pelvis frame, and two give the signed target-minus-measured grip apertures in metres. The final 18 inputs give the future displacement of the left foot, right foot and pelvis relative to the next target, at 100 and 250 ms in the current pelvis frame. Lookahead clamps at the clip endpoint. The actor maps these through 2048 SiLU, 2048 SwiGLU, 2048 SiLU and 1024 SiLU layers to 93 muscle commands. A separate value network trains alongside it.

The trainer generates rig-limited reference clips for standing, crouching and returning to stand, walking, running, ascending three stairs, reaching, grasping and looking around. Tracking combines precise near-target scores with a gradually decaying score for large errors. Walking and running also reward supported progress toward the current pelvis target, relative foot placement and alternating landings. Passing a gait trial requires at least two alternating landings. The trainer charges muscle energy and ends trials on falls. Grasping also requires actual pad contact and, at higher levels, lifting the object. Each difficulty mixes all eight skills. Promotion requires two validation sweeps with at least 75% success on every tested skill and level.

In the preview, check **Target skeleton** to see the current frame's targets over the character. Gold dots show the 20 scored markers and cyan lines connect them. The overlay starts off and stays in sync when you pause, reset, change the camera or switch to collision boxes.

Drag with the middle mouse button to orbit, hold **Shift** while middle-dragging to pan, and scroll to zoom. The camera follows Miranda and keeps your adjustments across trial resets. **Home** restores the current view, **V** switches between front and side views, and **G** toggles a close-up for grasp or reach. Camera controls also work while paused.

## Imitating one walk through Hotfish

Use `imitate` for headless training on the same level-zero walk from one repeatable reset. If the dashboard has already created the run, stop its worker and use `--resume`. Run these commands from the repository root. The first command starts a fresh marker network in `training/runs/imitate-walk`. The second continues from its last update.

```sh
python -m training imitate --backend cuda --updates 100
python -m training imitate --backend cuda --resume --updates 100
python -m training evaluate training/runs/imitate-walk/best.pt --skill walk --level 0 --noise 0 --lanes 1 --seed 713
python -m training preview training/runs/imitate-walk/best.pt --skill walk
```

The default backend is `auto`. CPU execution requires Vulkan and can take tens of seconds per update even at the shortest horizon. Use `--run PATH` for another experiment and `--from FILE` to initialize a fresh run from a shared marker checkpoint. The imitation trainer removes the optional balance layer, including its leg excitation floor. Hotfish's functional step does not expose AVBD contact impulses, so the actor ignores the contact input columns in both simulation and deployment. The actor retains marker errors, target lookahead, body motion and muscle feedback. The rollout has no PPO sampling, motor noise, energy cost or mixing of skills.

Each update starts at the same seeded pose. PyTorch backpropagates through the policy, the opposing muscles and Hotfish's `rigid_step` using `tensor.compile_rollout`. The actor runs at 60 Hz with three muscle updates and 24 rigid substeps per tick. The loss averages whole-body and feet-plus-pelvis squared distances. This pose term, the lateral pelvis error squared and the error squared in right-versus-left foot height each carry one third of the weight. The last two terms measure the first mid-swing at tick 24. During weight transfer, Adam trains the feedback network through the whole prefix with a default learning rate of 0.001.

For the first two landings, the trainer freezes the feedback network and learns bounded corrections to its outputs. The actor identifies the requested motion from foot and pelvis lookahead, so the same checkpoint works in training and replay. The corrections are specific to this clip. The trainer tries hip and knee flexion from the reference pose and seeded variations in leg support. If none improves the AVBD trial, Adam updates the corrections through Hotfish with a default learning rate of 0.01. Rejected Adam steps clear momentum and halve the learning rate down to one sixteenth of the starting rate.

During the full walk, the trainer updates both the neural output layer and the corrections. It records the states from the retained AVBD replay up to the first fall or the end of the clip. Eight parallel eight-tick Hotfish simulations begin at those recorded poses, velocities and muscle states. Each gradient step minimizes mean squared marker distance across these short windows. The trainer normalizes each phase gradient separately and limits the neural output change across the recorded observations. The default step size is 0.03. Rejected steps vary the window starts and step size.

Short windows can miss the transition to the next contact. At full-walk entry and periodically thereafter the trainer also tests leg and trunk reference changes in two batches of 256 AVBD lanes. The second batch refines the strongest proposal from the first. The lanes start with identical lean and include an unchanged control. The trainer fits each of the four strongest examples to the bounded phase corrections and tests them separately from the neural gradient update. It keeps the strongest candidate only if it improves an independent, single-lane replay from the original reset.

Selection favors passing, survival, weight transfer and alternating landings starting with the right foot. For the full walk, ties are broken by total tracking error with a 60 cm penalty for each missing tick. This lets the actor improve posture even if the exact fall time changes slightly. The chart shows weighted AVBD RMS over the observed ticks. The HUD shows the reached tick and landing count.

A pass requires surviving the prefix with weighted RMS error below 8 cm. At tick 24 the pelvis must be within 2 cm of the requested lateral displacement and the left foot must bear at least 65% of the measured foot load, with both feet together supporting at least a quarter of body weight. Later stages retain this check.

| Prefix | Ticks | Additional AVBD requirement |
| --- | ---: | --- |
| Weight transfer | 24 | Initial load and displacement checks |
| First landing | 42 | Right foot lands after an advancing swing |
| Second landing | 78 | At least two alternating landings, right first |
| Whole clip | 240 | At least six alternating landings, right first, and the ordinary walk pass |

`latest.pt` resumes the learner, seed, stage and Adam moments. `best.pt` is the actor selected by AVBD at the current horizon. On resume the trainer rechecks an older best from the same seed and stage. If it performs better, training restores its weights, resets Adam and keeps the update number. A zero or non-finite gradient stops the worker without saving a bad update. Older full-walk checkpoints switch from Adam to normalized gradient steps automatically. A best prefix may still fail the full walk.

In `train.jsonl`, `avbd_after` records the retained replay. Check `ticks`, `steps`, `mean_marker_m`, `rms_m` and `success` together. A rolled-back proposal has a separate `avbd_rejected` result. The journal distinguishes early `swing` and `gradient` updates from full-walk `window` and `example` trials. At the full horizon `predicted_before_m` and `predicted_after_m` refer only to the sampled windows. The functional solver uses smooth penalty contacts and can disagree with AVBD.

For an optional finite-difference test on the physical rig, run `MIRANDA_TEST_HOTFISH=1 python -m unittest tests.test_imitate` from the training directory.

The shared `train` command, dashboard and PPO walking specialist retain their existing workflows.

## Supervised marker pretraining

Standing clips lower both arms over 0.8 seconds at normal tempo, then hold the pose measured with the torso fixed and the arms released under gravity in Hotfish. Standing variations preserve this motion. New marker actors start with a tension bias of −0.95 from shoulders through fingers and −0.4 elsewhere. These give 2.5% and 30% common excitation respectively, leaving more stiffness for balance. All biases remain trainable. Loading a checkpoint restores its learned biases.

A fresh marker actor receives 4,096 supervised updates before its first PPO rollout. Training draws from 192 clips across eight skills. Each skill has three original clips and 21 variations in difficulty, tempo, upper-body posture and gaze. The actor tracks twenty XYZ markers and both grip apertures over 18 feedback ticks (300 ms). Batches mix on-trajectory poses, delayed poses, starts from rest with displaced joints and pelvis, and states recorded from Hotfish with their measured velocities, activations and contact forces. Contiguous reference segments and a separately seeded physical state bank are held out.

Shared marker training charges both holding and work energy only when the whole requested pose is stationary. At each tick it checks all 20 target markers over 100 ms starting with that transition, repeating the last target at the deadline. A displacement above 1 µm in any tick prevents a charge. The actor cannot avoid the penalty by moving. At level zero, standing costs no energy for the first 48 ticks and incurs the full price for the last 42. Standing variants settle their gaze with their arms. Continuous walks and runs incur no muscle energy penalty.

The marker objective adds mean squared marker error (m²) to penalized power (kW) times `--pretrain-energy` (default 0.0004 m²/kW). PPO has its own `--energy` coefficient. The journal reports actual power and the portion subject to the penalty, averaged over the same duration. Compare `power_kw` with `penalized_power_kw` during pretraining and `power_proxy` with `penalized_power_w` during PPO. During pretraining PyTorch differentiates through the muscle model and a reduced articulated solver. The trainer measures leg velocity changes in Hotfish to calibrate this approximation. Ground support depends on achieved sole positions and terrain height and is updated throughout each rollout.

From the `training` directory, run `python -m tests.arm_gradient` to check the standing gradient against finite differences and compare arm bias changes on matched Hotfish starts. It reads the shared checkpoint and tests temporary changes in memory.

Use `--pretrain-steps N` on a fresh `train` run to change the budget, or `--blank` to enter PPO immediately. The trainer screens the initial actor, every 128th update and the end of the warm-up in Hotfish. It saves the best physically scored raw actor in `pretrained.pt`. Stop and resume work in either phase. Loading a trained actor via `--from` goes straight to PPO unless a pretraining budget is supplied. To run supervised updates on the current PPO actor and then continue PPO in the same folder, use `python -m training train --resume --pretrain-steps 512`. An interrupted warm-up resumes with `python -m training train --resume`. The trainer keeps the PPO update number, curriculum level, critic and its optimizer history. It starts fresh PPO actor optimizer moments after the supervised pass and rechecks the updated actor. Older 358- and 384-input marker checkpoints upgrade automatically. The appended actor and critic columns and their optimizer moments start at zero.

The physical screen compares five gains for reference and differential muscle commands. The common drive is preserved, so fully released muscles can stay released. Each gain sees the same eight skill starts plus paired walking trials in which only the actor's targets change from walk to stand. Ranking adds three bounded bonuses to the two-second mean return across skill families. One-second walking displacement accuracy contributes up to 0.5, with credit decreasing linearly to zero at one target displacement of error. A further 0.5 is available for walking accurately **and** staying near the start under the standing command on the matched reset. Either trial falling by one second gives that pair zero credit. Up to 0.3 comes from two alternating landings and forward travel toward the two-second target while surviving the whole screen. The journal reports the component scores and survival fractions. Resuming an interrupted warm-up replays the saved best actor under the current references and scoring rules before comparing further updates. The handoff repeats this screen on a different seed and saves the selected gain in the actor in `latest.pt`. To screen a deployed actor again, use `python -m training train --resume --calibrate-handoff`. Its winning gain multiplies the current reference and differential outputs, including any scaling from an earlier handoff. The raw supervised actor in `pretrained.pt` retains its original gain of one for direct evaluation and preview.

The authored walk checks whether the ground reaction implied by Miranda’s link masses, inertias and motion can act through a planted sole. The clip generator adjusts the pelvis and re-solves leg IK around the planted foot path, including after retiming.

For a walking-start bootstrap, `python -m training train --resume --walk-launch` fits a candidate from short physical demonstrations, rehearses the other skills and evaluates the student with its ordinary marker inputs. If at least half the validation starts reach two alternating landings and the walk command outperforms the standing control on that measure, the trainer writes `walking-launch.pt` in the same folder. The candidate takes over from the current PPO actor only if its mixed-skill physics score also improves. The journal records full-clip success and falls separately from these launch criteria.

To check walking independently, run `python -m training evaluate training/runs/markers-energy/latest.pt --skill walk --level 0 --lanes 16 --backend cuda --seed 8319 --stand-control`. The second result uses the same starting conditions and walk scoring with standing targets shown to the actor.

PPO, validation and playback use each animation’s full duration starting at the easiest level. A fall or other physical failure can end a trial early. Two successful validation sweeps over all eight actions advance the difficulty. Later levels rehearse and retest earlier ones. Runs saved in the former short-trial stages resume at the first full-clip level.

## Trajectory supervision during shared training

After warm-up the shared actor continues to learn primarily from marker and grip trajectories. At startup the trainer calibrates the differentiable solver on eight separate Hotfish lanes. Every actor step uses 32 reference windows, four per action with at least one at the current difficulty, and up to 32 more windows from the current rollout. The latter start from recorded body motion, muscle activation and contacts. The actor predicts 18 successive commands under feedback in the reduced solver. Tracking error and energy after the whole target settles supply the primary gradient. The separate validation trials remain in Hotfish.

The trainer samples action noise at 25% of the learned reference and differential drive standard deviations and 12.5% of the learned tension standard deviation. This gives initial standard deviations of 0.020, 0.025 and 0.015. The trainer uses that same distribution for sampling, PPO likelihoods and KL checks. Preview and validation continue to use the policy mean. Motor noise inside the simulator is unchanged.

Each epoch accumulates the PPO actor gradient over the whole rollout, weighted by sample count, before one actor step. With 64 lanes and 128 ticks this gives 8,192 samples per step. The critic still updates on each minibatch. Before clipping and Adam, the trainer caps the PPO gradient at 20% of the trajectory gradient norm and combined gait and standing rehearsal at 40%. It measures the actual policy change over the rollout and shortens the update if it exceeds the KL limit. The first resume of an older run clears actor optimizer moments and caps the actor learning rate at 5e-8. It retains the policy, critic, curriculum and rehearsal data. Later resumes restore the new optimizer state.

The journal records the live start count, training-window RMS error, fixed reference check, trajectory gradient norm, PPO multiplier, actor batch size and fraction of the proposed parameter change retained. The fixed check uses 64 repeatable windows at each curriculum level. Its distances include the two hand opening errors. These short reduced-physics predictions complement the full Hotfish trial results below the plot.

## Gait and standing rehearsal

Run `python -m training --shared` to cross-train one policy on all eight actions. The shared actor learns both the angle reference and the excitation of each opposing leg muscle. The loss compares positive and negative excitations after decoding the actor's common and differential drives. It also compares their signed difference, so equal opposing pulls incur an error when the joint needs net drive.

### Shared balance layer

After the initial supervised warm-up, shared marker training enables a balance layer for all eight actions. It starts with a bounded ankle correction based on pelvis tracking relative to the feet, forward velocity and upper-body lean error. Each leg starts with a minimum common excitation of 30% before exploration and simulator noise. Arm and shoulder commands pass through unchanged.

The layer learns separate ankle pitch, ankle roll and minimum leg excitation adjustments for each side. It uses gravity, pelvis velocities, relative marker errors and the load on each foot. The 102 weights start at zero so the first rollout reproduces the fixed correction. The learned minimum can range from 15% to 45% per leg. PPO and trajectory supervision train these weights with the shared actor. The training journal records their learning rate (`balance_lr`) and weight norm (`balance_weight_norm`).

The actor checkpoint stores the calibrated gains and learned weights. Previewing an older checkpoint preserves its original behaviour. Resuming shared training adds any missing balance parameters while retaining the existing optimizer history.

The earlier Model 4045 experiment used fixed feedback. With the local experiment files present, preview the crouch from the repository root with `python -m training preview training/runs/balance-4045/balanced.pt --skill crouch`. Use `original.pt` in the same directory for the unassisted comparison. Both checkpoints are independent of the live training run.

### Rehearsal schedule

The introductory walk delays the first right swing by five ticks for weight transfer. Its IK pass adjusts the pelvis using planted sole geometry. A linear program then solves all 240 control ticks together with unilateral contact forces, a 1 mm sole tolerance, a friction polygon, joint torque caps, reference slew limits and the 45 ms activation response from rest. It minimizes total excitation. The solve assumes fixed joint angles and speeds within a tick. Training caches the solution in memory and checks corrections in Hotfish with the live actor.

During marker pretraining the trainer adds 0.01 times the mean recruitment loss on training frames of that walk, respecting the marker holdout. During PPO it rehearses the entire solved walk and at most as many frames from physically improved correction windows. Walking and running at every difficulty also earn credit for matching forward and lateral center-of-mass velocity and its change over 200 ms while upright and supported. Velocity change measures horizontal impulse per unit mass. Curriculum validation still covers every skill.

The same actor rehearses successful standing trials during PPO. Each refresh runs the current policy on separate training starts at the current difficulty. Successful trials compete for 16 places per level, ranked by mean tracking error and worst final marker error relative to their pass thresholds. The trainer keeps each selected trajectory from reset through the final hold. It samples 96 frames across available levels per actor step and adds five times the mean summed squared error across all 93 action outputs. Failed starts and validation trials never supply targets. Until a stand succeeds, gait rehearsal continues on its own.

The first PPO update on a new run or a checkpoint with older gait examples collects the new replay. Collection repeats every 32 updates by default. The shared checkpoint `latest.pt` saves both sets of examples and the schedule. A resumed run with an existing gait buffer and no standing bank can load a one-time seed from `standing-replay.pt` in the run directory. This file contains the level tensors from `StandingReplay.levels`. Once saved, the checkpoint's bank takes precedence. In `train.jsonl`, `gait_collection.standing` reports trial and success counts, `standing_examples_in_replay` counts retained frames, and `supervised_updates` counts optimizer steps using replay. Use `train --gait-supervision-every N` to set the interval. Zero disables both replay losses and gait supervision during warm-up.

From the `training` directory, run `python -m tests.gait_impulse` to check the reference solution and measure launch and stance impulses in the current policy. The diagnostic also runs two temporary command interventions on matched starts.

## Optional walking specialist

The walking specialist charges **0.20 points per simulated kJ** by default. The meter adds holding effort and the absolute work of each active opposing muscle, including braking. The walking preview’s **− / +** controls change this price by 0.05 points/kJ. To set it from the command line use `python -m training walk --energy 0.20`. The setting is saved in `walking-settings.json` in the current run. A running trainer applies a change at the next PPO update and remeasures the selected actor before comparing candidates under the new price.

Walking also charges 0.45 points per metre of upper-body movement above the animation’s speed envelope. The hand and elbow measurements are relative to their shoulders. Shoulder and nose measurements are relative to the pelvis. The envelope allows small balancing movements and moderately early or late arm swings. The gait search and checkpoint ranking include both mean power and mean excess speed over each trial. The preview reports the selected actor’s measurements; the training journal records the learner’s measurements separately. On a fall PPO charges the remaining clip time at the mean effort rate measured since the learner took control.

From the checkout root, run the specialist and preview its selected actor with

```sh
python -m training walk --backend cuda --updates 32
python -m training preview training/runs/markers-energy/walking.pt --skill walk
```

The walking preview picks up newly selected `walking.pt` weights every 30 seconds. Its Start and Stop buttons control the walking specialist. The shared dashboard follows the shared checkpoint and shows when a walking worker occupies the run directory. The first run starts from `walking-launch.pt`. Subsequent invocations resume `walking-practice.pt`, including the optimizer and the frozen launch actor. Omit `--updates` to continue until stopped. All checkpoints use the existing run folder. The general actor is trained separately by `python -m training train`. After two consecutive scheduled validation sweeps below the saved walking actor’s command-specific landing milestone, practice resumes from its validated weights and PPO state. Older actor-only checkpoints retain the current critic and restart the actor optimizer moments.

Six of every eight lanes train walking. Two start from rest under the learner. The others rotate through a first swing, a second swing or supported second or third landing, a verified right-foot launch, and a physical midstride reset. These later handovers require the feet to pass in order and the new foot to bear at least 25% of body weight for 50 ms. Failed teacher starts retry. Only learner decisions enter PPO. The other two lanes rehearse the remaining seven skills. Walking rewards include pelvis speed error, center-of-mass overhang adjusted for excess forward speed, lateral capture on the loaded soles, and control of the next weight transfer.

The default first demonstration search runs eight generations of muscle-command trajectories in Hotfish. `--demo-generations N` requests a search on any invocation, using the previous best plan when available. Zero skips the search. The full report and reusable plan are saved in `walking-teacher.json`. An explicit `--demo-plan FILE` seeds the search from an exported plan. To repeat a saved demonstration directly, run `python -m training walk --replay-demo training/runs/markers-energy/walking-teacher.json --updates 1`. Replay uses the report’s validation seed, lane count and actuation noise, fits qualifying frames from the current specialist champion, and writes the new selection result to `walking-teacher.json`. The `--lanes` option still controls subsequent PPO training. Older reports missing these settings can seed a new search with `--demo-plan`. Demonstration fitting uses four-second walks that pass independent physical replays. When no full walk passes, a separate test can accept a local third or fourth weight transfer. It verifies loading of the landed foot, pelvis height, torso attitude, center-of-mass overhang and average pace for 0.4 seconds after touchdown. Only that interval and its 0.3-second approach enter the local demonstration dataset. The report distinguishes the number of full walks, qualifying transfers and frames used to fit the actor. A fitted actor must improve unassisted validation before becoming the specialist.

One in eight lanes starts partway through the balanced walk, between 0.6 and 2.7 seconds. The reset places each physical link at its reference position and orientation with its reference linear and angular velocity. From the next tick the learner controls the muscles. The reset supplies zero footfalls and a partial clip cannot receive the full-walk completion bonus. The remaining walking lanes practice from rest or during a physical launch. Alongside pace and support, the reward favors advancing the commanded swing foot, loading the opposite leg, preserving heading, and reducing sliding at loaded sole contact points.

`--gait-search N` fits a walking readout to physical muscle demonstrations when the selected actor has no readout, then searches feedback gains over N generations. By default it searches four generations at startup and repeats after every 32 PPO updates. Scheduled searches also compare a fresh readout from new physical trials against the current champion. Six in eight demonstration lanes prioritize advancing feet, one prioritizes settled loading, and one practices catching the pelvis with a longer forward step. `--gait-search 0` disables the search. `--gait-search-every 0` limits it to startup. The demonstrator uses measured landings to exchange the stance and swing legs and corrects foot placement for drift. The deployed specialist uses the ordinary 402 marker and body-state inputs. The readout recognizes the level-zero walk from the requested pelvis and foot trajectories. At each matching frame it compares current joint rates, filtered muscle state, and body and marker measurements with nearby physical examples. The five closest examples supply a weighted muscle command. Frames outside the demonstrated interval fall back to the fitted linear response. PPO trains a neural residual over these outputs. Other commands use the existing neural controller. The learned weights travel in the normal actor checkpoint.

Walking practice also trains on the authored gait during PPO. New and older runs start with a supervised pass. Subsequent passes run every 32 walking updates, including across restarts. Each pass runs the selected actor in Hotfish from standing and from different frames of the walk animation. From matched starts it tries 0.4- and 0.8-second leg corrections toward the animation's joint angles and velocities, followed by 0.2 seconds under the actor alone. A window qualifies when it stays upright with support and improves the physical comparison against the unassisted actor at the current energy price. The comparison includes foot, knee and pelvis tracking, pace, slip and effort. The supervisor keeps whole physical windows together when splitting fit and validation data.

The trained gait readout travels in the usual actor checkpoint. A candidate must pass the existing independent walking checks to appear in the preview. The working PPO actor also rehearses up to 4,096 verified training frames across updates. Teacher actions have their own supervised loss and never supply PPO likelihoods or advantages. The practice checkpoint saves the replay and its schedule. Changing the walking energy price refreshes the examples. `--gait-supervision-every N` changes the interval, and zero disables both collection and rehearsal. `walk_supervision` journal entries report accepted windows and held-out error; `walk_ppo` reports supervised optimizer steps and loss when examples are available.

`--imitation-rounds N` adds supervised practice before PPO. Each round runs in Hotfish with progressively more student control, collects the approach to observed upright landings from the contact-timed teacher, adds short supervised windows at different points along the reference stride using the saved plan, and fits these muscle responses on the encountered marker observations. Each round is then measured unassisted from rest. `--try-actor FILE` evaluates an already fitted marker actor in the same run. For either option a candidate must outperform the selected actor on the usual starts and a second matched set before promotion.

Selection always starts from rest. The trainer replays the four-second walk against matched standing-command controls, counts third and fourth alternating landings, and measures post-ramp mean pelvis speed and the RMS pace error over quarter-second windows. At level zero a controlled walk requires finishing, at least four surviving landings, a finishing distance within 0.24 m of the target, post-ramp mean speed within 0.10 m/s of the requested pace, and RMS pace error at most 0.45 m/s. Intermediate selection also measures how often two or three distinct forward placements occur with mean pelvis speed within 0.15 m/s of the request and quarter-second RMS pace error at most 0.45 m/s. The additional `straight_walk` measure requires four distinct alternating landings with the advancing foot at least 4.5 cm in front, whole-trial heading RMS at most 15 degrees, lateral RMS at most 12 cm and mean loaded-foot sliding speed at most 0.25 m/s. These are trainer thresholds. Raw step counts and the historical controlled-walk benchmark remain available. Each selected checkpoint includes a full-duration retention check of the other skills. For independent evaluation use

```sh
python -m training evaluate training/runs/markers-energy/walking.pt \
  --compare training/runs/markers-energy/walking-launch.pt --skill walk --level 0 \
  --backend cuda --lanes 16 --seed 583917 --stand-control
```

## Shared PPO dashboard

Run `python -m training --shared` from the repository root. The dashboard resumes `training/runs/markers-energy/latest.pt` or starts marker pretraining in `training/runs/markers-energy`. For headless training, run `python -m training train --resume` from the repository root. To preview the supervised actor before its PPO handoff, run `python -m training preview training/runs/markers-energy/pretrained.pt`. Reopening the dashboard attaches to an existing trainer for that directory. The background worker runs until the curriculum completes and continues after the preview closes. Its PID is printed on startup and its output goes to `trainer.log` in the run directory. Use **Stop training** below the loss chart to finish the current update, save it and exit the worker. **Start training** resumes the same run. Both controls work while playback is paused. A worker launched before these controls were installed stops at its last saved update.

The preview shows the current curriculum skill and level and checks for a newer actor every 30 seconds, including while paused. The chart tracks up to 120 updates and refreshes about once a second. **Trajectory RMS (m)** shows the fixed reference check after each shared update. Earlier journals display their available loss metric until the new series begins. The chart skips updates with no actor steps.

The loss covers a mixed training batch across skills. Below the chart, the HUD shows the validation update, pass rate and mean marker error for the displayed skill and a table of all eight success rates for that level. It refreshes after each validation sweep. A dash means a result is unavailable. At the end of each marker trial the terminal reports the mean tracking error over the clip and the worst final marker. Standing requires finishing without a fall, mean error below 8 cm and every final marker within 12 cm. Use `python -m training --shared --run PATH` for another shared run, or `python -m training watch --help` for skill and asset overrides. The explicit train, tune, evaluate, preview and export subcommands also work from the repository root.

## First run on the RTX 4090

Use the Python environment in which Hotfish and CUDA-enabled PyTorch already work together. Run from the directory containing this file. The training requirements pin Hotfish 1.4.0. The simple walker uses its contact reports to identify foot-pad contacts.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -q
python -m miranda_motor train --backend cuda \
  --lanes 64 --steps 128 --updates 1000 --eval-every 25 --eval-lanes 8
```

Training does not require Blender or any legacy project imports. The body data come from the supplied Miranda dimensions, inertias and joint limits combined with the 162 bind landmarks extracted from `miranda.blend`.

`--backend cuda` requires shared CUDA buffers on the chosen Vulkan device. The default `auto` falls back to PyTorch on CPU and host copies. Hotfish still requires Vulkan. On an unfamiliar machine start with two lanes and short batches. Check the printed device and samples per second before a long run. I used 64 lanes as a starting configuration for the 4090. Throughput on that GPU remains unmeasured.

Resume after interruption or after the requested update budget.

```bash
python -m miranda_motor train --resume --backend cuda --updates 1000
python -m miranda_motor evaluate runs/markers-energy/latest.pt --skill stand --level 1 --lanes 32 --seed 96021
python -m miranda_motor preview runs/markers-energy/latest.pt --asset /path/to/miranda.blend --skill stand --level 0
```

Resume restores training settings, optimiser, actor, critic, random sampling state and curriculum. It starts fresh episodes. An interrupted simulator trajectory cannot be reproduced exactly. A new run refuses to overwrite a populated directory. Use `--from` for a fresh optimiser and course.

Version 1 motor checkpoints upgrade automatically when loaded for preview, evaluation, transfer or resume. Existing joint channels retain their weights and optimiser moments. The two new joints start with neutral mean commands. Resumed training writes version 2 at its next checkpoint.

## Preview Myodyssey on Miranda

From the repository root in the training environment, run the two previews with the same skill, terrain, difficulty and seed.

```sh
python -m training --myodyssey --skill walk --terrain steps --level 0 --seed 713
python -m training preview training/runs/markers-energy/latest.pt --skill walk --terrain steps --level 0 --seed 713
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
