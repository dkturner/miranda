# Miranda | Clone the standing controller, then retire it

The training package includes a trained starting policy and an autonomous PPO mode. It extends the behaviour of the saved layout 8 champion at generation 1,311. From the first PPO step the new actor controls every muscle pair. There is no assistance schedule, intervention penalty, teacher loss or fallback controller.

## Start with the included student

The archive has been integrated into the training package. Its reference student and original measurements are in `training/benchmarks/full-v1/`. The original champion remains in its own run directory. Use the Python environment that runs the layout 8 controller, with PyTorch, Hotfish, NumPy, SciPy and filelock installed. Run these commands from the repository root.

```bash
python -m unittest discover -s . -p 'test_full_*.py' -v
python -m training evaluate training/benchmarks/full-v1/student.pt --lanes 6 --ticks 480 --noise 0.5 --seed 7713
python -m training full training/benchmarks/full-v1/student.pt --run training/runs/full-v1 --backend cuda --updates 1000
```

The second command repeats the eight-second evaluation. The third starts a new PPO run on a CUDA device shared with Hotfish. Omit `--backend cuda` to allow automatic selection. The included student uses the saved rigid geometry and approximate wrist landmarks. Regenerate it with `--asset` below for the exact Blender hand observations. Avoid switching wrist sources mid-run.

Use `python -m training preview training/runs/full-v1/best.pt` to watch the promoted actor. The viewer picks up new weights between episodes.

The trainer writes these files in the selected run directory.

| File | Purpose |
|---|---|
| `best.pt` | Best deterministic assessment, including the initial clone as a candidate |
| `latest.pt` | Trainable actor and critic, optimiser, random streams, settings and update count |
| `history.jsonl` | Training metrics and assessment records, including which candidates were promoted |

To resume the example run for another 1,000 updates, use the same settings. Resuming starts fresh simulated episodes. It restores the optimiser and random streams. The physical world is not serialised.

```bash
python -m training full training/runs/full-v1/latest.pt --run training/runs/full-v1 --backend cuda --resume --updates 1000
python -m training evaluate training/runs/full-v1/best.pt --lanes 32 --ticks 1800 --noise 0.5 --seed 9021
```

To change the training configuration, start a new run directory from a student checkpoint without `--resume`. This preserves the network and starts a fresh optimiser. This trainer reads its own command-line settings. The old run's live JSON controls have no effect.

## Rebuild the student from your own teacher

The supplied student is ready for PPO. Use the following commands to repeat the cloning experiment with the original champion or a later compatible checkpoint. Adjust the source path if needed. Select an unused output name.

```bash
python -m training bootstrap training/runs/impedance-v1/cohort.pt --output training/runs/clone-v1/student.pt \
  --lanes 16 --ticks 145 --cold-ticks 180 --validation-ticks 100 --epochs 30 --minibatch 512 --seed 321

python -m training evaluate training/runs/impedance-v1/cohort.pt --teacher --lanes 6 --ticks 480 --noise 0.5 --seed 7713
python -m training evaluate training/runs/clone-v1/student.pt --lanes 6 --ticks 480 --noise 0.5 --seed 7713
```

Bootstrapping uses exact Blender landmarks by default. Use `--no-asset` to reproduce the archive’s reconstructed landmarks. Evaluation and PPO infer the landmark source from the student checkpoint. The normal teacher evaluation starts with its old activation preload. Add `--cold-teacher` to `--teacher` to isolate the effect of removing that initial activation. Student evaluation always starts from zero activation.

The optional `--pushes` flag requests the project's existing disturbance schedule. Verify that impulses actually fire on your checkout. The evaluator reports survival, not a confirmed recovery time. It never treats an enabled flag as proof of a successful recovery.

## What is transferred

**Phase 1 · Supervised imitation.** The original network takes 284 observations and produces 36 outputs at 15 Hz. Its learned modulation, 60 Hz filters, bind preload and 180 Hz balance corrections jointly determine the muscle commands. The demonstrator pairs each pre-action observation with the applied reference angles and the mean of the three final excitation vectors in that simulation tick. This captures the feedback contribution. The 60 Hz student approximates the timing of the three corrections with one held command.

Half of the demonstration batches use ordinary teacher resets. The others clear its starting activations, so that the student sees the transient it will face alone. Collection uses no added muscle noise. Fitting begins with regularised linear regression near equilibrium, followed by supervised optimisation on the complete sample. An independent set of initial states selects the fit. A bounded linear path captures saturation, while an unrestricted trainable network can move outside the demonstrated range. The critic starts fresh.

**Phase 2 · Autonomous PPO.** The bootstrap command exits. The full command loads only the new student file. The old actor, standing bias, gain table, hidden controller features and examples are absent. The existing body module still imports the original control module, so keep the project installed. The free environment never constructs `Impedance`. The existing `stance` attribute holds a small object for sensing, muscle mechanics and task scoring. Its excitation path returns the student's command unchanged apart from physical bounds and optional muscle noise.

| Interface | Contents |
|---|---|
| 269 observations | 244 physical and task channels, two filtered COM velocities, two station errors and 21 previous reference angles |
| 67 outputs at 60 Hz | 21 absolute equilibrium angles in radians, 23 differential drives and 23 common drives |
| 46 physical inputs | One positive and one negative muscle excitation per hinge |
| 180 Hz | Activation dynamics, intrinsic stretch, speed dependence, passive forces and torque production |

Both foot-pitch stretch gains are zero, so those joints need only differential and common drive. The pair decoder clips common drive to [0, 1], then bounds the magnitude of differential drive to `2 min(c, 1 − c)`. Excitations are `c + d/2` and `c − d/2`. Equal recruitment increases stiffness on stretch-enabled joints. Zero common drive releases both opponents.

The original rig and collision geometry are preserved to isolate the transfer. There is no programmed arm rest position or reward for bringing the hands closer together. Imitation initially reproduces the teacher's expensive arm behaviour. The physical clearance issue identified in the earlier shoulder test is still relevant. Evaluate a socket revision as its own versioned experiment with matching demonstrations.

## How to assess learning

The defaults are 64 training lanes, 256 ticks per update, 0.5% muscle noise and 0.05 points per kJ. Each tick uses the standing reward and subtracts the energy weight times `(work_j + hold_j) / 1000`, capped at 0.5 points per second. A terminal event costs two points once. Arm active power is already included in the holding estimate. PPO uses the sampled Gaussian commands before projection and independent noise. The optimiser checks the likelihood ratio and limits large policy shifts.

The trainer evaluates the deterministic mean on a separate panel at update zero, every 25 updates and at completion. Selection ranks survivors first, then credited duration, then task reward less the energy cost of complete trials. Use a fresh panel before trusting a promotion. Compare `arm_active_w`, `com_error_m`, `survivors`, `mean_seconds` and `survivor_energy_j` together. Energy fields for survivors are zero when no trial completes. Do not interpret that as an improvement.

Run a matched `--energy 0` experiment in a different directory to test the effect of the energy term. Inspect arm use, bracing during pushes, stop contact and sway. The project objective remains competent movement with lower effort. Wrist separation alone is not a success criterion.

## Verification of the bundled checkpoint

The student was fitted on 5,200 simulation samples and checked against 3,200 separate samples. The reference-angle RMSE was 0.00195 rad and the individual excitation RMSE was 0.00206 on a 0–1 scale, before projection. A first fit with low single-step error still fell in closed-loop testing. The bundled fit completed four six-second development trials with no added noise and an assertion that failed if the original controller was constructed.

A separate evaluation used six new starts, seed 7713, eight seconds per start, 0.5% muscle noise and no pushes. The teacher had its normal preload. The student started from zero activation. Both used the same starts and noise stream.

| Evaluation | Completed | Mean credited time | Mean horizontal COM error | Active arm cost |
|---|---:|---:|---:|---:|
| Original champion with standing controller | 5/6 | 7.34 s | 24.6 mm | 68.8 W |
| Cloned student on its own | 5/6 | 7.22 s | 21.5 mm | 68.3 W |

The error and cost columns average all credited ticks. This small panel checks the handoff. It gives little evidence about relative robustness. Both policies still hold the arms at substantial effort.

Three short PPO updates exercised 864 transitions in total, including a fresh-process resume. The updated policies did not beat the starting clone on that short selection panel. The archive therefore includes the supervised checkpoint. It makes no claim of improved arm posture after PPO. The 13 unit tests cover action mapping, release, stiffness, reset isolation, imitation labels, checkpoint loading, evaluation, likelihoods, terminal returns and resume.

The live tests ran with CPU PyTorch, Hotfish 1.3.2 and SwiftShader Vulkan. They used the uploaded body, control and muscle sources and a reconstruction of the saved small actor. The uploaded files omitted the project's CUDA feedback and push-schedule modules. The test harness supplied inactive stand-ins for those imports. They are excluded from the archive. Your existing checkout supplies them. CUDA, exact Blender landmarks, active pushes and long-duration learning remain unverified.

## Integration points

- Keep `training/bootstrap.py` isolated to cloning and explicit teacher comparisons. The normal training path uses the `training/full_*.py` modules.
- The old preview expects layout 8. To display this policy, load its checkpoint with `read_student`, build the matching rig with `make_rig(layout, braced=False, asset=...)`, create `FreeStanding` and load the model with `load_policy`. Follow the student branch of `evaluate` and pass the resulting body poses to the existing skin driver. Use one `env.act` call per 60 Hz tick. Never pass these commands through the old residual decoder.
- Keep the old baseline available for measurement. Future work on the rig, arm geometry or rewards should use separate run directories and the same test panel. A learned policy must remain free to recruit both opponents under load and release them when load falls.
