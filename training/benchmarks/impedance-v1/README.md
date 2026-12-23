# Impedance standing benchmark

Measured 23 December 2026 on an NVIDIA GeForce RTX 4090 with Hotfish 1.3.2, PyTorch 2.11.0 and Python 3.14.3. The implementation was developed against Miranda revision `049b01acfbdbc12151e2683a39e8e207bd684ac0`. The reference fixture uses Vulkan physics and CPU Torch, matching the supplied probe. PPO and final evaluation use shared CUDA tensors. The original generation-845 checkpoint supplies the layout-6 control.

## Frozen physical reference

The layout-6 champion averaged **1.329 s** over its four archived starts. The production zero-action controller matched the fixed-heading probe at the preload, all three first-tick feedback intervals, muscle pulls, raw and applied torque, joint state, and credited time on all 16 lanes. Maximum checked short-tensor difference was **0**. The four archived starts reached eight seconds in both noise conditions. On the four extra starts, three survived without noise and all four survived with 1% noise.

On seed 713, extra start 4, horizontal COM distance from the original station first exceeded 20 cm on tick 315 (5.25 s). The existing fall flag fired on tick 379 (6.300 credited seconds). This diagnostic records both events. The trace includes both foot positions and speeds, left/right loads, COM relative to station and loaded feet, pelvic pitch and roll, all joint rates and applied torques. Saved-station holding power was about 730 W in the simulator's cost model. The separately run 100-start diagnostic (four saved starts and 96 from seed 714) produced **79/100** 30-second quiet stands and **81/100** at 1% noise. [Reference trace](reference-trace.json.gz) · [Original champion output](layout6-champion.txt) · [100-start diagnostic output](diagnostic-100.txt)

The difficult replay uses the original 16-lane ordering, with the fourth extra quiet start displayed. Both the zero-action branch and the generation-four learner were replayed twice, with zero maximum repeat error. The learner fell on tick 389 (6.467 credited seconds). [Side-by-side replay](hard-case.gif)

## Four PPO updates

One 24-hidden-unit actor, 280 inputs, 32 Gaussian outputs, 64 standing lanes, 64 decisions per lane at 15 Hz and four optimization epochs. Seed 317, 1% muscle noise and zero effort weight. Each block supplied 4,096 samples. The eight-second rotating selection suite used six independent starts, each quiet and pushed, with NumPy seed sequence `[317, generation // 10, 25157]` and muscle-noise seeds 92817 and 92818. The brace and each challenger completed all six quiet and all six pushed trials and had equal median recovery time. No challenger was promoted. The archived checkpoint includes the incumbent and the exploratory learner. [Pilot checkpoint](pilot.pt) · [Append-only update records](updates.jsonl)

| Update | Optimized return, summed | Collection s | Optimizer s | Assessment s | Decisions/s including assessment | KL | Clip fraction |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 244.60 | 17.70 | 0.091 | 53.31 | 57.2 | 0.00787 | 0.101 |
| 2 | 247.06 | 17.04 | 0.026 | 34.06 | 80.1 | 0.01424 | 0.175 |
| 3 | 242.51 | 17.34 | 0.024 | 29.96 | 86.5 | 0.01245 | 0.126 |
| 4 | 244.17 | 29.41 | 0.102 | 37.19 | 61.4 | 0.01688 | 0.204 |

All 35 physical training terminations first crossed the pelvis-height threshold. There were zero invalid simulations. The initial PPO ratio had a maximum deviation from one of 0 on update 1 and 0.000004 on later blocks. The update records include dispersion for each action block, projection frequency, post-noise clipping, per-joint motor saturation, holding and mechanical work, and independent selection scores. Timings are workstation measurements and include other GPU activity. The pilot's selection-tilt metadata was converted to native Python floats for weights-only loading. New runs write that format directly.

## Final held-out comparison

One independent set of 100 unique reset tilts from seed 527091, tested for 30 s. Noise seed 527092 produces one matched noise realization per start. The timed condition adds a single pelvis impulse of ±2, 4, 8 or 12 N·s along one world axis at 0.75, 1.25 or 1.75 s. All policies share starts, times, physical impulses and noise samples. The ablations suppress one raw block starting at reset. The tested learned actor is the fourth update before promotion. [All starts, per-lane outcomes and failed indices](held-out.json.gz)

| Policy and condition | Stood 30 s | Mean credited s | Recovered after push | Median recovery s | Loaded slip mm/s | Time near stops % | Work W | Holding W |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| zero quiet | 88/100 | 26.93 | — | — | 3.9 | 0.2 | 6.4 | 728.1 |
| zero noise | 87/100 | 26.83 | — | — | 4.6 | 0.2 | 9.8 | 728.5 |
| zero push | 72/100 | 22.87 | 72/100 | 0.60 | 6.4 | 0.4 | 11.1 | 728.3 |
| learned quiet | 89/100 | 27.16 | — | — | 4.1 | 0.3 | 6.4 | 728.2 |
| learned noise | 89/100 | 27.17 | — | — | 4.6 | 0.2 | 9.8 | 728.6 |
| learned push | 71/100 | 22.63 | 71/100 | 0.60 | 6.4 | 0.3 | 11.1 | 728.5 |
| without equilibrium push | 70/100 | 22.36 | 70/100 | 0.59 | 6.3 | 0.4 | 11.0 | 728.5 |
| without recruitment push | 72/100 | 22.86 | 72/100 | 0.60 | 6.3 | 0.4 | 11.1 | 728.5 |
| without coactivation push | 71/100 | 22.67 | 71/100 | 0.60 | 6.2 | 0.3 | 11.0 | 728.3 |

Recovery requires station error below 5 cm, horizontal speed below 0.10 m/s and torso tilt error below 0.12 rad continuously for 0.5 s after the push. A subsequent fall counts as a failed recovery. Slip, time near stops, and work and holding power are averaged over complete holds in each row. The release target is 95/100 quiet stands in **each** noise condition. Effort reduction and deeper postures remain gated on demonstrated recovery improvement.

## Reproduce

Run from the checkout root in the 3.14 environment. For the eight-second pilot, put the JSON number `8` in the fresh run's `duration-seconds.json` before launching it.

```sh
python probe_stance.py --mode champion
python probe_stance.py --mode brace --seconds 8 --paired --noise 1 --extra 4 --seed 713
python probe_stance.py --mode brace --seconds 30 --paired --noise 1 --extra 96 --seed 714
python -m training.verify_impedance parity.json
python -m unittest discover -s training -t .
python -m training --impedance --headless --device cuda --num-envs 64 --seed 317 --generations 4 --run-dir training/runs/impedance-reproduce
python -m training.assess_stance held-out.json --checkpoint training/benchmarks/impedance-v1/pilot.pt
python -m training.replay_muscles training/benchmarks/impedance-v1/pilot.pt zero.gif --hard-case --zero-action --ticks 480
python -m training.replay_muscles training/benchmarks/impedance-v1/pilot.pt learner.gif --hard-case --learner --ticks 480
```

The simulator and PPO suite passed 55 tests. A separate fresh process resumed a short layout-7 run at generation 1, retained its first history record and completed generation 2. The original layout-6 champion also reloaded and repeated an eight-tick rendered trajectory exactly.
