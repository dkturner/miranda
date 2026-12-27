# What was verified

These are engineering tests of the supplied code. A full 15-stage training run has yet to be completed. No claim of convergence or transfer performance follows from these numbers.

## Walking specialist

### Supervised gait coverage

The specialist journal through PPO update 1616 contained zero optional student-state imitation rounds. The earlier plan-based fit used 89 accepted physical gait frames and 2,880 rehearsal frames. Sixty-five complete refits of the walking prior were tried, and none displaced the incumbent through that route.

On 16 matched level-zero starts from rest (seed 747931), the update-1432 actor made four distinct forward foot placements in 14 lanes, versus one lane for the advancing teacher. Average time upright was 2.68 s for the actor and 2.39 s for the teacher. Neither completed the four-second clip. Later animation frames and teacher actions therefore need physical verification before they can supervise this actor.

An independent 32-lane collection using the mixed teacher compared label filters on identical physical trajectories at that seed. The previous filter admitted 4,142 frames, including 276 whose pelvis had an upright cosine below 0.82. Requiring an upright, supported follow-through retained 3,296 frames, including all 154 verified transfer frames and zero below that pelvis threshold. The number of accepted frames in successive seconds of the walk was 1,897, 1,341, 57 and one. Counts measure available teacher guidance, not an actor's ability to finish the walk.

### Walking effort and excess upper-body motion

The specialist selected a calmer actor at update 84 after two matched walk-versus-stand comparisons. Two independent batches of 24 unassisted starts compared this actor with the previous champion on the RTX 4090. Both actors received the same level-zero four-second walk and 0.005 muscle noise in each batch (seeds 641377 and 997425). Both were measured with the corrected muscle-work calculation.

| Measurement over 48 starts per actor | Previous champion | Selected actor |
| --- | ---: | ---: |
| Whole-body muscle power estimate | 5.90 kW | 5.08 kW |
| Arm and shoulder muscle power estimate | 515 W | 407 W |
| Upper-body speed above the reference allowance | 1.29 m/s | 1.02 m/s |
| Trunk joint angular speed, RMS | 3.55 rad/s | 2.98 rad/s |
| Three alternating forward foot placements | 30/48 | 41/48 |
| Four alternating forward foot placements | 0/48 | 31/48 |
| Mean time upright | 2.35 s | 2.45 s |
| Full clips completed | 0/48 | 0/48 |
| Post-ramp speed, requested 0.30 m/s | 0.61 m/s | 0.52 m/s |
| Quarter-second pace RMS error | 0.39 m/s | 0.43 m/s |
| Mean forward travel | 1.06 m | 0.95 m |

Releasing some opposing muscle activation and damping commands using joint velocity reduced excess motion. The new actor still falls, and its speed varies more within each trial. These power estimates describe the simulator’s holding and work costs. Individual seed summaries and actor fingerprints are in `training/runs/markers-energy/walking-effort-comparison.json`. The accompanying `walking-effort-comparison.gif` shows both physical trajectories for lane zero of a separate single-lane seed (383121) with the same camera.

At walking update 1618, the recurring supervisor compared 64 matched starts using the saved energy price of 0.30 points/kJ. Eleven of 32 short windows (0.4 s) and six of 32 longer windows (0.8 s) passed the comparison and the subsequent 0.2 s recovery. Three accepted windows came from rest and fourteen from mid-stride starts. Whole-window splitting produced 360 training frames and 192 validation frames. After the limit on command drift, held-out leg-command RMS error fell from 0.171 to 0.158 at full readout strength. The smaller readout changes tested in unassisted physics did not earn promotion. PPO rehearsed the 360 examples in all 28 actor minibatches of update 1619.

A paired test on a frozen update-1432 champion held the rollout, optimizer state and minibatch order fixed and measured the effect of adding the supervised PPO loss for one update. On 24 independent physical starts, standard PPO reached four advancing placements in 17 trials and supervised PPO reached four in 16. Mean time upright increased from 2.55 to 2.59 s and windowed pace error increased from 0.33 to 0.47 m/s. Both completed zero four-second walks. A separate candidate using later repetitions of demonstrated stride data improved marker error on its first independent batch and passed the primary promotion seed, but lost on the confirmation seed. The existing champion stayed selected. The per-seed results and supervision settings are in `training/runs/markers-energy/walking-supervision-comparison.json`.

### From-rest comparison with the contact-timed training curriculum

Two frozen actors received identical 24-lane resets on the RTX 4090, seeds 870411 and 114915. All 48 trials started standing. Muscle noise was 0.005. The actor received only its normal body, contact and target-marker observations from the first tick. A separate standing-command replay used the same initial conditions.

| On the four-second walk | Earlier selected actor | New specialist |
| --- | ---: | ---: |
| Two alternating forward placements | 0/48 | 43/48 |
| Three alternating forward placements | 0/48 | 29/48 |
| Four alternating forward placements | 0/48 | 3/48 |
| Four alternating touchdown events | 0/48 | 43/48 |
| Completed four seconds | 0/48 | 0/48 |
| Mean time upright | 1.99 s | 2.41 s |
| Mean pelvis displacement at one second | -0.002 m | 0.177 m |
| Post-ramp speed (request 0.30 m/s) | 0.72 m/s | 0.62 m/s |
| Quarter-second pace RMS error | 0.74 m/s | 0.45 m/s |
| Heading RMS | 37.9 ° | 14.2 ° |
| Lateral RMS | 0.147 m | 0.091 m |
| Mean loaded-foot slip | 0.198 m/s | 0.126 m/s |

The matched standing controls produced zero alternating landings. A forward placement requires the new foot to land at least 4.5 cm beyond the other one, with distinct alternating sides, at least 200 ms between accepted placements, heading within 35° and lateral displacement within 20 cm. Both actors were scored with the same loaded-sole slip calculation. The specialist uses a state-conditioned demonstration readout with the neural muscle controller. In a further 32 starts (seed 792541) it made three forward placements in 20 trials and four in two. Sustained speed control and the sagittal catch remain the main limitations.

Per-seed results and actor-state fingerprints are in `training/runs/markers-energy/walking-comparison.json`. The plot `training/runs/markers-energy/walking-trace.png` follows the trial closest to the median duration on seed 114915. The live specialist checkpoint may advance as training continues.

A subsequent braking candidate slowed the post-ramp pelvis from 0.62 to 0.46 m/s and reduced windowed pace RMS error from 0.45 to 0.34 m/s on the same 48 starts. It made two forward placements in 47 trials and three in 19. It lost the matched promotion comparison, so the more consistent three-placement actor remained selected.

### Earlier launch and PPO measurements

On the RTX 4090, the launch actor and the selected PPO specialist each received the same 16 level-zero starts from rest, seed 583917, muscle noise 0.005. Each trial ended on its first fall or at four seconds. The requested pelvis speed after the launch ramp was 0.30 m/s. The standing control replayed the same walking trial with standing targets shown to the actor.

| Actor | Two loaded alternating landings | Three landings | Completed four seconds | Mean trial duration | Mean post-ramp speed | Pace RMS error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Launch | 13/16 | 0/16 | 0/16 | 1.91 s | 0.76 m/s | 0.84 m/s |
| Specialist, update 6 | 13/16 | 0/16 | 0/16 | 2.03 s | 0.71 m/s | 0.70 m/s |

Both standing controls recorded zero alternating landings. The specialist moved 0.2 cm forward in the first second, compared with 4.0 cm backward for the launch actor and a target of 19.1 cm forward. Most of its excess forward speed came later. At update 32 the working actor reduced its mean post-ramp speed to 0.41 m/s on the eight selection starts, but none reached a second landing. The selection rule retained update 6.

A second held-out seed, 720541, produced two landings in 15/16 starts for the same specialist, zero third landings and zero two-step standing controls. Its mean trial lasted 1.96 s. Across both seeds every walking trial ended in a fall.

The eight-generation teacher search used 64 Hotfish lanes. On its primary replay (seed 93977) the selected muscle-command plan reached three landings in 18/64 starts and four in 3/64. No start finished the four-second trial. Across four fixed 64-lane replay batches, three intervals passed the local support-transfer check, for 89 distinct training frames. The student was fitted on those frames alongside 2,880 rehearsal frames. On the eight unassisted selection starts it reached two landings zero times. The validated specialist kept its place. The plan, replay seeds and student measurements are in `walking-teacher.json` in the same run folder.

The specialist ran for 38 PPO updates. Updates 1–6 used the initial transfer reward. Later updates required sustained loading of the landing foot for the extra transfer bonus. The final two scheduled evaluations each lost the two-step milestone. At update 38 recovery automatically restored the selected update-6 actor. A tensor-by-tensor check of `walking-practice.pt` and `walking.pt` confirmed identical actor weights. This earlier champion had only actor weights, so the trainer reset the actor optimizer moments and kept the current critic. Specialist training stopped at that checkpoint.

Reproduce the held-out comparison from the checkout root with

```sh
python -m training evaluate training/runs/markers-energy/walking.pt \
  --compare training/runs/markers-energy/walking-launch.pt --skill walk \
  --level 0 --lanes 16 --backend cuda --seed 583917 --stand-control
```

## Marker-policy walking from rest

The `markers-energy` run completed 768 marker-supervision updates and advanced from PPO update 35 to 55. The physical selection retained the starting actor over the supervised snapshots. The supervised objective improved while the candidate actors still produced no qualified steps on the selection trials.

These unassisted Hotfish trials used CUDA, seed 8319, 16 matched starts, default actuation noise and the corrected four-second level-zero walk. The first-second pelvis target was 19.06 cm forward. All actors were upright in every lane at that measurement. Each lane stopped on its first fall or at four seconds. The standing control changed the actor’s target markers on the same walk trial.

| Actor | Forward at 1 s | Two alternating landings | Two landings with standing targets | Mean trial duration | Walk passes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original PPO, update 35 | −1.04 cm | 0/16 | 0/16 | 2.95 s | 0/16 |
| General PPO, update 55 | −3.73 cm | 0/16 | 0/16 | 2.65 s | 0/16 |
| Walking launch candidate | −4.56 cm | 14/16 | 0/16 | 1.97 s | 0/16 |

The launch candidate also reached two landings in 26/32 trials on its separate selection seed. Its mixed-skill physical score was 0.330, compared with 0.647 for the incumbent. It is available in the same run as `walking-launch.pt`. The general actor and optimizer are in `latest.pt`. The general actor regressed on the walking benchmark. The launch actor learned to alternate feet on command and still failed to carry its weight through a complete walking clip.

From the checkout root, reproduce the two saved actors’ trials with

```sh
python -m training evaluate training/runs/markers-energy/latest.pt \
  --compare training/runs/markers-energy/walking-launch.pt \
  --skill walk --level 0 --lanes 16 --seed 8319 --backend cuda --stand-control
```

## Physical probe of the starting actor

Run `python -m tests.probe initial.pt --backend cpu --seed 713` from the project root. Each of five simultaneous lanes gets one trial on the easiest setting. See `probe-results.json` for the original numbers.

| Command | Observed outcome | Verdict |
| --- | --- | --- |
| Stand | 1.50 s upright, 3.0 cm net forward movement | Pass |
| Crouch | 9.7 cm peak descent, 1.20 s low, 0.65 s recovered | Pass |
| Walk | Fell after 2.08 s, zero qualifying strikes | Fail |
| Run | Fell after 1.15 s, zero qualifying strikes | Fail |
| Grasp | Remained upright for 3 s, final pinch 0.083 s against 0.12 s required | Fail |

The locomotion examples satisfy kinematic checks. They did not produce a dynamically stable gait. In particular the initial gait moved backwards and lost lateral balance. The first locomotion milestone to look for is a loaded foot followed by an advancing swing and stable landing. Reward growth alone is insufficient. The first grasp level checks contact acquisition only.

## PPO and transfer checks

A two-lane CPU smoke run used 48 samples per lane per update, two optimiser epochs, validation every two updates and four validation lanes. It ran for two updates, resumed for a third update and resumed again for a fourth. The two validation sweeps passed 4/4 and 4/4 at the first standing level. Promotion to the next standing level occurred automatically. The four update records are in `train.jsonl`. The saved example actor `pass-00-stand.pt` is the first-stage checkpoint only. This demonstration checks the training machinery. The bootstrap already passed a short stand, so these results do not establish a PPO gain.

A separate two-lane, eight-tick transfer run performed one reach update. See `transfer-smoke.jsonl`. A unit test confirms that after an adapter update the mean actions and exploration scales remain identical on inputs covering all five earlier skills. Reach performance is unmeasured.

## Mechanics and playback

- 26 automated tests passed, covering activation, contact geometry, motion generation, task gates, generalised advantage estimation, checkpoint loading, policy ablation and transfer.
- In the isolated pickup fixture the forearm follows a kinematic trajectory. The dynamic wrist and opposing fingers use the muscle model. The 90 g block reached 15.3 cm lift and stayed pinched above 14 cm for 2.21 s, then fell on release. Whole-body lifting remains unproven.
- The included `stand-seed713.npz` contains 91 frames including reset, 31 rigid-body poses per frame and 162 local bone transforms per frame. It was exported from `initial.pt` using the supplied Blender asset. Read it with `numpy.load(..., allow_pickle=False)`.
- The tests used software Vulkan with SwiftShader and CPU PyTorch. The Blender scene loaded, but the software driver failed on a minimal live rendering test. Desktop window rendering and the CUDA sharing path remain unverified. No RTX 4090 timing is implied.

## Matched diagnostic

Run the following from the project root.

```bash
python -m miranda_motor evaluate evidence/pass-00-stand.pt --backend cpu \
  --lanes 1 --seed 9417 --level 0 --phase-only --compare initial.pt
```

| Actor on the same 1.5 s trial | Forward displacement | Result |
| --- | --- | --- |
| Four PPO updates | 3.28 cm | Pass |
| Initial actor | 3.34 cm | Pass |
| Four updates with state feedback removed | 22.61 cm | Failed the stability test while remaining upright |

The sensor-dependent branches mattered in this single comparison. Their initial ankle coefficients already supplied much of the response. The small difference between the first two rows provides no convincing evidence of improvement from PPO. Repeat at higher difficulty with larger batches and multiple seeds. Full measurements are in `compare.jsonl`.
