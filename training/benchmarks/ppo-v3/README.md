# Stage 3 PPO benchmark

All GPU timings use the 23-axis Miranda rig and an NVIDIA GeForce RTX 4090. Each timed run begins with a fresh single learner, splits lanes equally between standing and crouching, and performs one four-epoch PPO update. Seed 7, 1% excitation noise and an energy weight of 0.5 apply throughout. Collection timing includes lane resets, inference and physics. Optimizer timing includes combining the batches and updating the observation statistics. Initial world construction, model selection and held-out evaluation are outside both timings.

## Scaling at the default block length

Each lane supplies 64 decisions at 15 Hz. Throughput counts transitions supplied to PPO. Reset time is included in collection time. Memory is sampled per process with NVIDIA’s accounting tool every 0.5 s. The raw measurements also include PyTorch’s allocator high-water mark.

| Lanes | Decisions | Minibatch | Decisions/s | Collection (s) | Resets (s) | Optimization (s) | Peak MiB | Held-out 30 s successes |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 12 | 768 | 1,024 | 30.9 | 24.87 | 0.51 | 0.08 | 827 | 0/8 |
| 64 | 4,096 | 1,024 | 87.4 | 46.84 | 1.89 | 0.09 | 883 | 0/8 |
| 256 | 16,384 | 1,024 | 313.6 | 52.24 | 5.49 | 0.15 | 1,025 | 0/8 |
| 512 | 32,768 | 2,048 | 564.6 | 58.03 | 9.41 | 0.15 | 1,235 | 0/8 |
| 1,024 | 65,536 | 2,048 | 865.1 | 75.75 | 20.41 | 0.31 | 1,516 | 0/8 |

At 256 lanes, a 2,048-transition minibatch took 0.12 s for optimization. The 1,024-transition result appears in the table. Each timing is a single workstation measurement.

## Architecture and decision rate

Each row uses 12 lanes and 64 decisions per lane. Four fixed held-out leans per task use noise seed 997. At 30 Hz the same number of decisions covers half as much simulated time. A successful trial must balance for all 30 s.

| Hidden layers | Rate | Decisions/s | Mean standing (s) | Mean crouching (s) | Successes | Invalid states before termination |
|---|---:|---:|---:|---:|---:|---:|
| 24 | 15 | 30.9 | 0.388 | 0.671 | 0/8 | 0 |
| 24 | 30 | 64.6 | 0.388 | 0.704 | 0/8 | 0 |
| 256 → 256 → 128 | 15 | 30.0 | 0.388 | 0.658 | 0/8 | 0 |
| 256 → 256 → 128 | 30 | 63.9 | 0.383 | 0.688 | 0/8 | 0 |

## Profiling and restart checks

A separate short evaluation instrumented the existing pose, joint and contact snapshot clones. It recorded 66 snapshot calls taking 41.51 ms of host wall time in total. The profiler also recorded 3 scalar reads, including the live-lane checks, taking 0.050 ms of CPU time. GPU sharing and snapshot ownership stay intact. Simulator work can overlap host calls, so these measurements are not an attribution of total GPU time.

The physical exit run completed 41 mixed updates with one member, two lanes, eight decisions per lane and a 30 Hz policy. It resumed from disk after update 20. The same member received all 41 updates. The run preserved its lane count and policy settings on restart. Selection used the two original regression leans plus two matched disturbances that rotated every ten updates. Two independent GPU restarts from the same generation-16 checkpoint produced identical model tensors, optimizer state and random-generator states at generation 17. A process restart starts fresh simulator episodes. In-process pause preserves the current block.

All 42 trainer regression tests passed. A four-member CUDA run updated each member once, and the wide 30 Hz policy completed a training update in the graphical preview under Xvfb. Replaying the archived Stage 2 checkpoint produced a byte-identical GIF.

The saved champion completed 0/8 held-out 30-second trials after 41 updates. Mean survival was 0.39 s standing and 0.71 s crouching. The [crouch replay](crouch.gif) shows a fixed regression start.

The shape and rate comparisons establish initial throughput and short-run performance. Stable standing remains an open training result. Raw per-action samples, clipping, saturation, held-out trial durations, machine configuration and source hashes are in the [measurements](measurements.json). The [41-update cohort](champion-cohort.pt) can be opened with the replay command below.

```sh
python -m training.benchmark_ppo --envs 12 --steps 64 --hz 15 --architecture small --minibatch 1024 result.json
python -m training.replay_muscles training/benchmarks/ppo-v3/champion-cohort.pt replay.gif
```
