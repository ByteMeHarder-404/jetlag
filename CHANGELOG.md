# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Videos of one Push-T and one LIBERO episode at 500 ms, beside the ALOHA one, in the README and
  `docs/benchmarks.md`. Each episode is picked by a rule fixed before any video was made (the most
  common combination of outcomes across the 50 seeds, then the median jerk), and its frames come
  from rerunning the published command: every rerun episode reproduces its published row.
- `benchmarks/run.py --frames DIR --frames-seeds ...` keeps the camera frames of chosen episodes
  (`--frames-source render` for the environment's own view) without changing the episodes.
- `scripts/make_video.py --choose` and `--from-frames`: the episode rule, and a video composed from
  saved frames, written only if every outcome matches the published run.

### Changed

- `scripts/make_video.py` writes GIFs on one shared palette with the label colours kept exact:
  about five times smaller for a rendered 3D scene.

## [0.4.0] — 2026-12-29

Any policy, any simulator: one loader for LeRobot checkpoints, Gymnasium and LIBERO environments,
a third benchmark protocol (SmolVLA on LIBERO) with published baselines, latency traces measured on
real hardware, and a documentation site.

### Added

- `LeRobotBackend`: one loader for a LeRobot checkpoint (ACT, Diffusion Policy, pi0, pi0.5,
  SmolVLA, and any other policy in that layout). Named checkpoints stay pinned.
  `episode` / `predict_batch` batch the forward pass, including ACT.
- `GymnasiumEnv`: any Gymnasium environment, with an observation mapping and success taken from
  `info` or a function you pass.
- `LiberoEnv` and a `libero` preset: SmolVLA on any LIBERO suite. The seed selects the task and the
  trial, so a block of seeds covers every task equally and strategies on one seed see the same
  initial state. Every reset checks that the episode starts from the initial state its seed names
  (`LiberoEnv.last_init_state`) and raises otherwise.
- Protocol `libero/v1`: SmolVLA on LIBERO-Spatial, k = 10, latencies 0, 200 and 500 ms. Its
  validation target, 0.90, was measured with LeRobot's own evaluator on the pinned checkpoint
  (no published number describes it), and jetlag's driver matched it: 90/100 on the validation
  seeds. Both runs are in `benchmarks/results/libero/validation`.
- Published `libero/v1` baseline episodes: four strategies at 0, 200 and 500 ms, 50 paired seeds
  each, in `benchmarks/results/libero`: run only your method (`--baselines` with no names) and
  `jetlag report` pairs it with them. `benchmarks/libero_analysis.py` regenerates the tables and
  figure. At 500 ms open loop falls to 0.30 while the replanning strategies stay at 0.64-0.72
  (no significant difference among them).
- The same baselines under SmolVLA's measured T4 latency trace, in
  `benchmarks/results/libero_trace`, analysed by `scripts/analyze_libero_trace.py` (fixed before
  the run): no strategy beats receding horizon; open loop is worse.
- `trace:builtin=<name>`: replay a latency trace shipped with the package. The catalog records
  the hardware and versions each trace was measured on. Included: ACT (ALOHA) and Diffusion
  Policy (Push-T) on a Kaggle CPU and a Tesla T4, and SmolVLA (LIBERO-Spatial) on a Tesla T4.
- `examples/06_your_simulator.py` and `colab/quickstart.ipynb` (mock preset, no GPU).
- A documentation site workflow: the hand-written docs plus a generated API reference, published
  to GitHub Pages.

### Deprecated

- `LeRobotACTBackend` and `LeRobotDiffusionBackend`. Use `LeRobotBackend`. They still work, emit a
  `DeprecationWarning`, and will be removed no earlier than 0.5.0.

## [0.3.0] — 2026-12-13

Latency becomes realistic and requests become schedulable: latency in milliseconds, correlated and
measured latency models, overlapping and cancelled requests, queueing servers, and a method's own
compute charged to its latency.

### Added

- `jetlag.latency`: latency models with a common base, `LatencyModel`. New: `AR1Lognormal`
  (correlated consecutive requests, same marginal as the lognormal), `TwoStateLatency` (a normal
  and a slow state, switching as a Markov chain), and a block-bootstrap mode for `TraceLatency`
  (`mode="block"`) that keeps short-range correlation in a measured trace. `parse_model` builds a
  model from a spec such as `"ar1:mean=300,cv=0.5,rho=0.8"`. Every model draws by request number,
  so strategies stay paired.
- `Executor(latency_ms=...)`: latency in milliseconds (a number, a model or a callable), converted
  at the backend's control rate.
- In-flight policies: `Executor(inflight="wait" | "supersede" | "cancel", max_inflight=...)`.
  Under `supersede`, a chunk overtaken by one from a newer observation is dropped. Strategies see
  the policy as `ExecutorContext.may_overlap`.
- `Executor(servers=n)`: requests queue for `n` inference servers instead of computing
  concurrently.
- Compute charging: `Strategy.overhead_ms` is added to every request's latency;
  `Executor(compute="measured")` also adds the measured time of each `predict` call.
- `jetlag measure` and `jetlag.measure`: time a policy's `predict` on your machine, save the trace,
  and fit lognormal and AR(1) models to it.
- Metrics: `n_wasted` (cancelled or dropped requests), `effective_latency_ms` and
  `mean_action_age_ms`, in `StitchMetrics` and in the results format, with columns for the in-flight
  policy, servers, latency model and charged compute.
- `jetlag tune`: `--target-model SPEC` (and a `Model` target, or a spec string as `target`),
  `--trace-mode block`, and `--inflight` to compare in-flight policies at the target; wasted
  requests in the report.
- `jetlag report` states the compute charged to each strategy and warns if a strategy's runs mix
  different charges.
- `benchmarks/run.py`: `--latency-model`, `--inflight`, `--max-inflight`, `--servers`.
- `jetlag.plot.timeline`: one row per request showing computing, arrival and use, with cancelled
  and dropped requests, stalls and seams marked; several logs side by side.
- `examples/`: runnable scripts for wrapping your own policy, measuring latency and tuning,
  benchmarking your own method, and comparing in-flight policies. Each is tested in CI.
- Results: wait / supersede / cancel on ACT-ALOHA (`benchmarks/results/aloha_inflight/`,
  `scripts/analyze_inflight.py`, "Request scheduling" in `docs/benchmarks.md`). Overlapping
  requests lift temporal ensembling at 800 ms from 0.44 to 0.68; they do not fix receding horizon.
- `CONTRIBUTING.md` and issue templates for bugs, new methods, and new policies or simulators.
- Graphs: `jetlag.plot.tolerance` (a metric against latency, 95% intervals), `tradeoff`
  (success against smoothness at one latency), `compare` (e.g. wait / supersede / cancel per
  strategy) and `latency` (a measured trace with its fitted model), on any results files. On the
  command line as `jetlag plot tolerance|tradeoff|compare|latency`, and `jetlag measure --plot`.
  Conditions that differ are drawn as separate series, never averaged; each baseline keeps one
  colour in every graph. `examples/05_graphs.py` draws them all.

### Changed

- The tune and benchmark report graphs use the same fixed strategy colours as `jetlag plot`.
- The latency models moved from `jetlag.sim.latency` to `jetlag.latency`; the old import path
  still works.
- The v1 benchmark protocols accept only episodes run as before (`inflight="wait"`, constant
  latency, no server limit). Baselines declare no overhead, so no published number changes.
- `Episode` equality treats missing (NaN) metrics as equal.

### Deprecated

- `Executor(latency=<ticks>)`, as a tick count or a `tick -> ticks` callable. Use `latency_ms`. It
  emits a `DeprecationWarning` and will be removed no earlier than 0.5.0. A latency model passed as
  `latency` is read as milliseconds, without a warning.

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
