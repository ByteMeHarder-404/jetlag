# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.0] — 2026-12-10

Benchmarks become reusable: any execution method can now be run under the published protocols and
analysed the same way as the baselines.

### Added

- `jetlag.bench`: benchmark protocols as fixed, versioned objects. **jetlag-bench v1** holds
  `aloha-transfer-cube/v1` and `pusht/v1`, each fixing checkpoint revision, latency grid, seeds,
  validation check and statistical tests, plus `mock/v1` for trying the workflow without a
  simulator. `bench.run` runs a protocol with your own strategies ("challengers") alongside or
  instead of the baselines; it validates the policy first, resumes interrupted runs, and can split
  a run across machines by latency or seed range.
- `jetlag.report`: the protocol's pre-specified analysis for any results: validation, success and
  smoothness tables, paired exact McNemar families with Holm correction (including each
  challenger against every baseline), and L_max with bootstrap intervals. Output as Markdown, JSON
  and a figure. On the committed results it reproduces the published Push-T and ALOHA analyses
  exactly.
- `jetlag.results`: the results format. `Episode` records, `load_episodes` for files, directories
  and globs (reading every layout written since 0.1.0, and refusing to merge conflicting copies of
  an episode), `EpisodeWriter`, and a per-run `Manifest` recording protocol, checkpoint, strategy
  settings, seeds, jetlag version and machine.
- `jetlag` command: `jetlag bench list | show | run`, `jetlag report`, `jetlag tune`, and
  `python -m jetlag`.
- `jetlag.analysis.tolerance`: L_max at both thresholds with a joint bootstrap, shared by the
  report and the benchmark scripts.
- Documentation: [docs/bench.md](docs/bench.md) (protocols, adding a method, results format,
  versioning) and [docs/api.md](docs/api.md) (public API, writing a strategy, stability policy).
- Type information: the package ships a `py.typed` marker and passes `mypy`, which CI now runs.
- `CITATION.cff`, for GitHub's "Cite this repository".

### Fixed

- Type annotations that did not match behaviour in `Observation` construction, the executor's
  stall path and the tuner's report.

### Changed

- `benchmarks/pusht_analysis.py` is now a thin wrapper over `jetlag report`; its numbers are
  unchanged and its table layout follows the report.
- `benchmarks/run.py` records the jetlag version in each run's metadata and takes its column
  definitions from `jetlag.results`.
- The public API is now defined in [docs/api.md](docs/api.md). From this release, removing or
  renaming a public name is preceded by a deprecation warning for at least one minor version.
- CI and release workflows use current GitHub Actions versions, and CI runs a benchmark protocol
  end to end.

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
