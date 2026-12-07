# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.1] — 2026-12-08

### Changed

- Documentation: the project page on PyPI now matches the repository README. Full benchmark
  results and methodology are in [docs/benchmarks.md](docs/benchmarks.md). No code changes.

## [0.1.0] — 2026-12-08

First public release.

### Execution

- `Executor`: runs any chunk policy under simulated inference latency. Each chunk is stamped with
  the tick its observation was taken and the tick it arrives, and executed time-aligned. Latency is
  a tick count or a function of the tick.
- Strategies: `OpenLoop`, `RecedingHorizon` (with optional fixed or random `request_delay`),
  `TemporalEnsemble` (with an optional disagreement guard), `LatencyAwareBlend`, and
  `LeRobotAlignedMerge`, a port of LeRobot 0.7's `aligned` chunk merge.
- Action spaces: `EuclideanSpace`, and `PoseSpace` with quaternion slerp and sign alignment.
- Latency models: `LognormalLatency` jitter and `TraceLatency` replay of measured traces (in order
  or resampled), with `load_trace` for CSV and text files.

### Tuning and analysis

- `jetlag.tune` and `python -m jetlag.tune`: success against latency per strategy, L_max with
  bootstrap intervals, and a recommendation for a target latency (constant, jittered or a measured
  trace) from paired seeds, falling back to smoothness when success cannot separate candidates.
- `jetlag.analysis`: Wilson intervals, isotonic fits, bootstrap, exact McNemar and Holm correction.
- `jetlag.metrics`: jerk, seam jump, stalls, chunk disagreement and tracking error.

### Policies and environments

- `Backend` interface: one method, `predict`, plus an optional per-tick `observe` hook for policies
  that condition on observation history.
- `LeRobotACTBackend` (ACT, pinned `lerobot/act_aloha_sim_transfer_cube_human`) and
  `LeRobotDiffusionBackend` (Diffusion Policy, pinned `lerobot/diffusion_pusht`), each validated
  against the checkpoint's published success rate.
- Scripted test policies, a PokeBot Poke-Aurora API client, and `RecordedBackend` with a persistent
  `CallBudget` for record/replay of remote policies.
- Environments: `AlohaEnv` (gym-aloha at LeRobot's 400-step evaluation length, with lazy
  rendering), `PushTEnv` (gym-pusht), a MuJoCo floating-gripper pick scene, and a dependency-free
  mock.
- Presets `mock`, `gripper`, `aloha` and `pusht` for the tuner and the benchmark runner.

### Benchmarks

- `benchmarks/run.py`: strategy × latency sweeps, with batched GPU inference across episodes
  (`--batch`) that matches one-at-a-time runs to float rounding.
- Results and analysis for ACT on ALOHA (strategy sweep, 0-1000 ms latency curve, lognormal
  jitter, request delay and replan interval, LeRobot's merge), Diffusion Policy on Push-T, and the
  scripted gripper. See [docs/benchmarks.md](docs/benchmarks.md).
- `scripts/reproduce.py`: reruns the gripper sweep and compares it with the committed results
  episode by episode.
- Kaggle kernel and Colab notebook for the GPU benchmarks.
