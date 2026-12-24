# What was verified

These are engineering tests of the supplied code. A full 15-stage training run has yet to be completed. No claim of convergence or transfer performance follows from these numbers.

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
