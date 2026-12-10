# API reference

What jetlag supports as public API, and what may still change. Every name below has a docstring
with the details; this page is the map.

- [Stability](#stability)
- [Running a policy](#running-a-policy)
- [Strategies](#strategies)
- [Writing a strategy](#writing-a-strategy)
- [Simulation and latency](#simulation-and-latency)
- [Metrics and statistics](#metrics-and-statistics)
- [Tuning](#tuning)
- [Benchmarks, results and reports](#benchmarks-results-and-reports)
- [Command line](#command-line)
- [Experimental](#experimental)

## Stability

jetlag follows [semantic versioning](https://semver.org). Before 1.0, minor versions (0.x) may
change the public API, but not without warning:

- A public name that is removed or renamed keeps working for at least one minor version and emits
  a `DeprecationWarning` that says what to use instead.
- Every such change is listed under **Breaking** or **Deprecated** in the
  [changelog](../CHANGELOG.md).
- Patch versions (0.x.y) never change the public API.

Public means: the names listed on this page, the `jetlag` command, and the results format
(`jetlag.results.SCHEMA`). Anything else, including names that start with an underscore and the
modules under [Experimental](#experimental), may change in any release.

Benchmark protocols are versioned separately from the library and never change once published
([docs/bench.md](bench.md#versioning)).

## Running a policy

| name | what it is |
|---|---|
| `jetlag.Backend` | The policy interface: `predict(obs) -> (horizon, action_dim)` array, plus optional `observe`, `reset`, `close`. Attributes `horizon`, `action_dim`, `rate_hz`. |
| `jetlag.Observation` | One tick's input: `tick`, `state`, optional `image`, `instruction`. |
| `jetlag.Chunk` | A predicted action sequence. `actions[i]` is meant for tick `t_obs + i`; `t_arrive` is when it became available. |
| `jetlag.Executor` | Runs a backend under a strategy and a latency: `step(obs) -> action`, `reset()`, `log`. |
| `jetlag.ExecutionLog`, `jetlag.TickRecord` | What was executed, tick by tick; input to the metrics. |
| `jetlag.EuclideanSpace`, `jetlag.PoseSpace`, `jetlag.ActionSpace` | How actions are interpolated and averaged: linearly, or with quaternion slerp for pose dimensions. |

Included backends (`jetlag.backends`): `ScriptedBackend`, `GoalReachingBackend` and path helpers
(`line_path`, `circle_path`, `fork_paths`) for tests and demos; `RebaseToState`, an adapter that
re-anchors chunks to the current state. The LeRobot backends are listed under
[Experimental](#experimental).

## Strategies

All in `jetlag`, all subclasses of `jetlag.Strategy`:

| strategy | parameters |
|---|---|
| `OpenLoop` | none: run each chunk to its end, then request the next |
| `RecedingHorizon` | `k` (replan interval, ticks), `request_delay` (fixed or `(low, high)` random wait before each request), `seed` |
| `TemporalEnsemble` | `k`, `m` (weight decay over chunk age), `guard` (fall back to the newest chunk when chunks disagree by more than this), `request_delay`, `seed` |
| `LatencyAwareBlend` | `k`, `window` (crossfade length, ticks), `request_delay`, `seed` |
| `LeRobotAlignedMerge` | `k`, `blend_steps`, `blend_weight` (LeRobot 0.7's `aligned` merge), `request_delay`, `seed` |

## Writing a strategy

Subclass `jetlag.Strategy` and implement two methods. Both receive a `jetlag.ExecutorContext`:

| field | meaning |
|---|---|
| `t` | the current tick |
| `chunks` | chunks covering tick `t`, oldest first |
| `last_action` | the action executed on the previous tick, or `None` |
| `space` | the `ActionSpace` to interpolate in |
| `pending` | requests in flight |
| `horizon` | the backend's chunk length |
| `ticks_since_request` | ticks since the last request was issued |

```python
import numpy as np
from jetlag import Strategy

class NewestChunk(Strategy):
    """Request every k ticks; always execute the newest chunk."""

    def __init__(self, k: int = 8):
        self.k = k

    def should_request(self, ctx) -> bool:
        return ctx.pending == 0 and ctx.ticks_since_request >= self.k

    def select(self, ctx) -> tuple[np.ndarray, int]:
        chunk = max(ctx.chunks, key=lambda c: (c.t_obs, c.cid))
        return chunk.at(ctx.t), chunk.cid
```

`select` returns the action and the `cid` of the chunk it mainly came from, so the metrics can tell
where one chunk hands over to the next. Override `reset()` if the strategy keeps per-episode state.
To compare it with the baselines, see [docs/bench.md](bench.md#benchmark-your-method).

## Simulation and latency

`jetlag.sim`:

| name | what it is |
|---|---|
| `rollout_env(executor, env, seed=...)` | run one episode in an environment; returns an `EpisodeResult` (`success`, `log`, `n_ticks`, `info`) |
| `rollout(executor, n_ticks, state_fn=None)` | run with no environment (the state comes from `state_fn`); returns the `ExecutionLog` |
| `ChunkEnv` | the environment protocol the rollout expects |
| `MockAlohaEnv` | ALOHA's shapes without MuJoCo, for tests |
| `AlohaEnv`, `PushTEnv`, `FloatingGripperEnv` | gym-aloha, gym-pusht and a MuJoCo gripper scene |
| `LognormalLatency(mean_ms, cv, rate_hz, seed)` | per-request jitter |
| `TraceLatency(samples_ms, rate_hz, seed, mode=...)`, `load_trace(path)` | replay of measured latencies |
| `ticks_for_ms(ms, rate_hz)` | convert a latency to control ticks |

An `Executor`'s `latency` is a tick count, or one of the latency models above.

## Metrics and statistics

`jetlag.metrics`: `summarize(log, space, dims=None) -> StitchMetrics` (ticks, requests, switches,
stalls, jerk, seam jumps), and the individual `jerk`, `boundary_jumps`, `chunk_disagreement`,
`tracking_error`. Definitions: [docs/benchmarks.md](benchmarks.md#metrics).

`jetlag.analysis`: `wilson`, `isotonic_decreasing`, `l_max`, `conservative_l_max`,
`bootstrap_l_max`, `tolerance` (all of these for one strategy's success-by-latency cells),
`mcnemar_exact`, `holm`, `format_interval`, and the constant `BELOW`.

## Tuning

`jetlag.tune`: `tune(env, backend_for, target=..., ...) -> TuneReport`, with targets `Constant`,
`Jitter` and `Trace`, and `default_strategies(k, window)`. `TuneReport` has `curve`, `tolerance`,
`at_target`, `recommend`, `to_markdown`, `save_csv` and `plot`.

## Benchmarks, results and reports

`jetlag.bench`: `PROTOCOLS`, `get(name)`, `Protocol`, `Admission`, `run(protocol, out_dir, ...)`,
`baseline(name, seed, ...)`, `load_strategy("module:attr")`, `AdmissionFailed`, `SUITE`.

`jetlag.results`: `Episode`, `load_episodes(paths)`, `EpisodeWriter`, `Manifest`,
`read_manifest`, `write_manifest`, `machine()`, `EPISODE_FIELDS`, `SCHEMA`, `ResultsError`.

`jetlag.report`: `analyze(protocol, episodes) -> BenchReport` (`to_markdown`, `to_dict`, `plot`,
`success`, `admitted`, `comparisons`, `tolerances`, `warnings`), and `Comparison`.

## Command line

```text
jetlag bench list | show NAME | run NAME --out DIR [--strategy NAME=MODULE:ATTR ...]
jetlag report PATHS... --protocol NAME [--out DIR]
jetlag tune --preset NAME [--target MS | --target-jitter MEAN CV | --target-trace FILE]
jetlag --version
```

`python -m jetlag` is the same command.

## Experimental

May change in any release, without deprecation:

- `jetlag.presets`: ready-made environment and policy pairs used by the benchmarks.
- `jetlag.sim.batch`: batched inference across episodes.
- `jetlag.backends.lerobot_act`, `jetlag.backends.lerobot_diffusion`: LeRobot checkpoints. They
  follow LeRobot's API, which changes between its releases.
- `jetlag.backends.pokebot`, `jetlag.backends.recording`: a remote API client, and recording and
  replay of a backend's responses.
