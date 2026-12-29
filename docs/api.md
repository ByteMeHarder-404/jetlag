# API reference

What jetlag supports as public API, and what may still change. Every name below has a docstring
with the details; this page is the map.

- [Stability](#stability)
- [Running a policy](#running-a-policy)
- [Strategies](#strategies)
- [Writing a strategy](#writing-a-strategy)
- [Latency and request scheduling](#latency-and-request-scheduling)
- [Simulation](#simulation)
- [Metrics and statistics](#metrics-and-statistics)
- [Tuning](#tuning)
- [Benchmarks, results and reports](#benchmarks-results-and-reports)
- [Graphs](#graphs)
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
| `jetlag.Executor` | Runs a backend under a strategy and a latency: `step(obs) -> action`, `reset()`, `log`. See [Latency and request scheduling](#latency-and-request-scheduling). |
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
| `may_overlap` | whether a new request may be issued while others are pending (see [in-flight policies](#in-flight-policies)) |

```python
import numpy as np
from jetlag import Strategy

class NewestChunk(Strategy):
    """Request every k ticks; always execute the newest chunk."""

    def __init__(self, k: int = 8):
        self.k = k

    def should_request(self, ctx) -> bool:
        if ctx.pending and not ctx.may_overlap:
            return False
        return ctx.ticks_since_request >= self.k

    def select(self, ctx) -> tuple[np.ndarray, int]:
        chunk = max(ctx.chunks, key=lambda c: (c.t_obs, c.cid))
        return chunk.at(ctx.t), chunk.cid
```

`select` returns the action and the `cid` of the chunk it mainly came from, so the metrics can tell
where one chunk hands over to the next. Override `reset()` if the strategy keeps per-episode state.

If the method spends compute of its own on every request (an extra network pass, guidance,
sampling several candidates), declare it: set the class attribute `overhead_ms` to the
milliseconds it adds. The executor adds it to every request's latency, so the method is compared
with the baselines on equal terms. It defaults to 0.
To compare it with the baselines, see [docs/bench.md](bench.md#benchmark-your-method).

## Latency and request scheduling

```python
from jetlag import Executor, RecedingHorizon
from jetlag.latency import AR1Lognormal

executor = Executor(backend, RecedingHorizon(k=10),
                    latency_ms=AR1Lognormal(mean_ms=300, cv=0.5, rho=0.8, seed=0),
                    inflight="supersede")
```

### Latency

`Executor(latency_ms=...)` takes milliseconds: a number, a latency model, or a callable
`(tick) -> ms`. It is converted to control ticks at the backend's `rate_hz` (or the executor's
`rate_hz` argument), rounding to the nearest tick: a request issued at tick `t` with latency `L` ms
arrives at tick `t + round(L * rate_hz / 1000)`. The first request of an episode arrives
immediately (`warm_start=True`): the robot is at rest before the episode starts.

Latency models, in `jetlag.latency` (also importable from `jetlag.sim`):

| model | what it simulates |
|---|---|
| `LognormalLatency(mean_ms, cv, seed=0)` | independent jitter around a mean |
| `AR1Lognormal(mean_ms, cv, rho, seed=0)` | the same marginal distribution, but consecutive requests are correlated (`rho` in [0, 1)): slow requests come in runs, as with thermal throttling or a contended GPU |
| `TwoStateLatency(normal_ms, slow_ms, p_slow=0.05, p_recover=0.3, cv=0.0, seed=0)` | a normal and a degraded state, switching as a Markov chain: network congestion, a shared server |
| `TraceLatency(samples_ms, seed=0, mode=...)` | replay of measured latencies: `"sequential"` from a random offset, `"block"` (block bootstrap, keeps short-range correlation; `block=10`), or `"bootstrap"` (independent resampling) |
| `LatencyModel` | the base class: implement `_draw(tick) -> ms` for your own |

`load_trace(path)` reads a trace (one number per line, or a CSV with a `latency_ms` column).
`parse_model(spec, mean_ms=None, seed=0)` builds a model from a string such as
`"lognormal:mean=300,cv=0.5"`, `"ar1:mean=300,cv=0.5,rho=0.8"`,
`"two_state:normal=150,slow=600,p_slow=0.05,p_recover=0.3"` or
`"trace:path=trace.csv,mode=block,block=20"` or `"trace:builtin=<name>"`; `mean` (or `normal`)
may come from `mean_ms`. `builtin` names a trace shipped with the package
(`jetlag.traces`): each one records the hardware and the library versions it was measured on.
`jetlag.traces.available()` lists them. Shipped so far, 200 calls each:

| name | policy | machine | mean |
|---|---|---|---|
| `act-aloha-cpu` | ACT, ALOHA cube transfer | Kaggle CPU (Intel Xeon @ 2.20 GHz) | 521 ms |
| `act-aloha-t4` | ACT, ALOHA cube transfer | Kaggle Tesla T4 | 108 ms |
| `diffusion-pusht-cpu` | Diffusion Policy, Push-T | Kaggle CPU (Intel Xeon @ 2.20 GHz) | 11.1 s |
| `diffusion-pusht-t4` | Diffusion Policy, Push-T | Kaggle Tesla T4 | 1.82 s |
| `smolvla-libero-t4` | SmolVLA, LIBERO-Spatial | Kaggle Tesla T4 | 542 ms |

Each value is one full `predict` call as jetlag makes it: preprocessing, inference and
postprocessing, with the simulator stepped between calls. A trace replays its measured values; it
is not rescaled to another mean. The Diffusion Policy traces show why that policy is served on a
GPU: 100 denoising steps per chunk take 11 s on CPU and 1.8 s on a T4. On the T4 that trace also
drifts slowly upward over the run, and replay keeps that order.

Every model draws by request number from its seed, so two strategies run with the same model and
seed see the same sequence of latencies, whatever ticks they request on: comparisons are paired.

`Executor(latency=<ticks>)`, the 0.2 interface, still works but is deprecated (it emits a
`DeprecationWarning`) and will be removed no earlier than 0.5.0.

### In-flight policies

What happens when a strategy wants a new chunk while a request is still being computed:

| `inflight=` | behaviour |
|---|---|
| `"wait"` (default) | no new request until the pending one arrives. The behaviour of every earlier version and of the v1 benchmark protocols. |
| `"supersede"` | new requests may be issued while up to `max_inflight` (default 2) are pending. When chunks arrive out of order, one computed from an older observation than a chunk already received is dropped unused. |
| `"cancel"` | a new request cancels all pending ones. With a latency longer than the replan interval this can starve: every request is cancelled before it lands. |

`servers=None` (default) computes pending requests concurrently. `servers=1` models a single
inference server: requests queue, and a request's latency starts when the server is free.

Strategies see the policy as `ctx.may_overlap`. `OpenLoop` always waits. Cancelled and dropped
requests are recorded in `log.cancelled`, `log.dropped` and `log.n_wasted`.

### Charging compute

`compute="declared"` (default) adds the strategy's `overhead_ms` to every request.
`compute="measured"` also adds the measured wall-clock time of each `backend.predict` call, to see
a method's cost on your own hardware; results then depend on the machine and are not reproducible,
so the benchmark protocols never use it.

### Measuring your own latency

`jetlag.measure`: `measure(backend, env=..., n=200, warmup=10) -> Measurement` times `predict` on
observations from a real episode. `Measurement` has `samples_ms`, `mean_ms`, `cv`,
`percentile(q)`, `lag1` (autocorrelation of consecutive log-latencies), `fit(mean_ms=None)`
(lognormal and AR(1) specs for `parse_model`; `mean_ms` keeps the measured spread and correlation
at another mean, to simulate a slower or faster model on the same hardware), `summary()` and
`save(path)` (a trace for `load_trace`). From the
command line: `jetlag measure --preset NAME [--backend MODULE:ATTR] --out trace.csv`.

### Seeing what happened

`jetlag.plot.timeline(logs, path=None, start=0, stop=None, title=None)` draws one row per request:
when it was computing, when it had arrived, and when it drove the robot, with cancelled and
dropped requests, stalls and seams marked. Pass one `ExecutionLog` or several by name (one panel
each, shared tick axis) to compare in-flight policies on the same episode. Returns the matplotlib
figure; needs the `plot` extra.

![Timeline of one episode under the three in-flight policies](https://raw.githubusercontent.com/ByteMeHarder-404/jetlag/main/benchmarks/figures/inflight_timeline.png)

## Simulation

`jetlag.sim`:

| name | what it is |
|---|---|
| `rollout_env(executor, env, seed=...)` | run one episode in an environment; returns an `EpisodeResult` (`success`, `log`, `n_ticks`, `info`) |
| `rollout(executor, n_ticks, state_fn=None)` | run with no environment (the state comes from `state_fn`); returns the `ExecutionLog` |
| `ChunkEnv` | the environment protocol the rollout expects |
| `MockAlohaEnv` | ALOHA's shapes without MuJoCo, for tests |
| `AlohaEnv`, `PushTEnv`, `FloatingGripperEnv` | gym-aloha, gym-pusht and a MuJoCo gripper scene |
| `GymnasiumEnv` | any Gymnasium environment, plus a function mapping its observation to a state and an optional image. Success comes from `info` (`is_success` or `success`, or a key or function you name) and latches for the episode |
| `LiberoEnv` | one LIBERO suite. Seed `s` is task `s % n_tasks` and trial `s // 10` (or `// 90` for `libero_90`). 20 Hz, 7-D actions |
| `ticks_for_ms(ms, rate_hz)` | convert a latency to control ticks |
| `LatencyModel`, `LognormalLatency`, `AR1Lognormal`, `TwoStateLatency`, `TraceLatency`, `load_trace` | re-exported from `jetlag.latency` |

`GymnasiumEnv(env, rate_hz=, observe=, success_key=None, success_fn=None, max_steps=None)` —
`env` is an environment or a Gymnasium id. `observe(gym_observation)` returns an `Observation` or
a mapping with `state` and optional `image`, `instruction` and `extra`.

`LiberoEnv(suite="libero_spatial")` needs LeRobot's LIBERO extra. The SmolVLA finetune is
`LeRobotBackend("lerobot/smolvla_libero")`; its cameras are renamed to match the checkpoint.

```python
from jetlag.backends.lerobot import LeRobotBackend

policy = LeRobotBackend("lerobot/act_aloha_sim_transfer_cube_human", device="cuda")
```

`LeRobotBackend` loads ACT, Diffusion Policy, pi0, pi0.5, SmolVLA, or any other LeRobot checkpoint
with the same layout. Named checkpoints are pinned to the revision their published numbers used;
pass `revision=` to override. `episode(seed)` and `predict_batch` run several episodes through one
forward pass. `LeRobotACTBackend` and `LeRobotDiffusionBackend` still work, emit a
`DeprecationWarning`, and will be removed no earlier than 0.5.0.

## Metrics and statistics

`jetlag.metrics`: `summarize(log, space, dims=None) -> StitchMetrics` (ticks, requests, switches,
stalls, jerk, seam jumps; `n_wasted`, `effective_latency_ms` (observation to arrival, averaged over
the requests that arrived) and `mean_action_age_ms` (how old the observation behind each executed
action was)), and the individual `jerk`, `boundary_jumps`, `chunk_disagreement`,
`tracking_error`. Definitions: [docs/benchmarks.md](benchmarks.md#metrics).

`jetlag.analysis`: `wilson`, `isotonic_decreasing`, `l_max`, `conservative_l_max`,
`bootstrap_l_max`, `tolerance` (all of these for one strategy's success-by-latency cells),
`mcnemar_exact`, `holm`, `format_interval`, and the constant `BELOW`.

## Tuning

`jetlag.tune`: `tune(env, backend_for, target=..., inflight=("wait",), ...) -> TuneReport`, with
targets `Constant`, `Jitter`, `Trace` and `Model` (any latency spec; a spec string also works as
`target`), and `default_strategies(k, window)`. With several in-flight policies, every (strategy,
policy) pair is a candidate at the target, labelled `"name [policy]"`. `TuneReport` has `curve`, `tolerance`,
`at_target`, `recommend`, `to_markdown`, `save_csv` and `plot`.

## Benchmarks, results and reports

`jetlag.bench`: `PROTOCOLS`, `get(name)`, `Protocol`, `Admission`, `run(protocol, out_dir, ...)`,
`baseline(name, seed, ...)`, `load_strategy("module:attr")`, `AdmissionFailed`, `SUITE`.

`jetlag.results`: `Episode`, `load_episodes(paths)`, `EpisodeWriter`, `Manifest`,
`read_manifest`, `write_manifest`, `machine()`, `EPISODE_FIELDS`, `SCHEMA`, `ResultsError`.

`jetlag.report`: `analyze(protocol, episodes) -> BenchReport` (`to_markdown`, `to_dict`, `plot`,
`success`, `admitted`, `comparisons`, `tolerances`, `warnings`), and `Comparison`.

## Graphs

`jetlag.plot` turns results into graphs (needs the `plot` extra:
`pip install "jetlag[plot]"`). Every function takes results as CSV files, directories, globs or a
list of `Episode`, returns the matplotlib figure, and also saves it when given a path (PNG, SVG
or PDF by extension). The same graphs are on the command line as `jetlag plot`, so any results
directory becomes a picture without writing Python. A runnable tour:
[`examples/05_graphs.py`](../examples/05_graphs.py).

| function | what it shows |
|---|---|
| `tolerance(results, path=None, metric="success", by="strategy", where=None)` | a metric against latency, one line per strategy, with 95% intervals |
| `tradeoff(results, path=None, latency_ms=None, x="jerk", y="success")` | one point per strategy at one latency: success against smoothness |
| `compare(results, path=None, metric="success", across="inflight", latency_ms=None)` | a dot per value of `across` (e.g. wait / supersede / cancel) for each strategy |
| `latency(trace, path=None)` | a measured latency trace: distribution with the fitted lognormal, calls in order, and the specs to simulate it |
| `timeline(logs, path=None, start=0, stop=None)` | one episode, request by request (see [Seeing what happened](#seeing-what-happened)) |

Metrics (`plot.METRICS`): `success`, `jerk`, `seam`, `stalls`, `wasted`, `action_age_ms`,
`effective_latency_ms`, `requests`. Success intervals are Wilson; the others are normal intervals
on the mean.
`plot.series_colours(names)` returns the colour each strategy gets, for your own figures.

- **Conditions are never averaged together.** If the data mixes conditions (in-flight policy,
  jitter, `k`, compute charge, ...), each combination gets its own line or row, named after what
  differs. To show a subset, filter with `where={"inflight": "wait"}` (CLI:
  `--where inflight=wait`; a list or `a,b` matches any).
- **A strategy keeps its colour** in every graph: the four baselines have fixed colours, and
  other names take the remaining ones in name order. Lines and points are also labelled by name,
  so colour is never the only cue. At most eight series fit in one graph, and `compare` takes at
  most three values across (beyond that colours stop being distinguishable); both say so and ask
  you to narrow with `where`.

```python
from jetlag import plot

plot.tolerance("results/", "tolerance.png")
plot.tradeoff("results/", "tradeoff.png", latency_ms=500)
plot.compare("results/", "inflight.png", across="inflight", latency_ms=500)
plot.latency("trace.csv", "latency.png")     # from jetlag measure --out trace.csv
```

![Success against latency for ACT on ALOHA](https://raw.githubusercontent.com/ByteMeHarder-404/jetlag/main/benchmarks/figures/graph_tolerance.png)

![Success against jerk at 500 ms for ACT on ALOHA](https://raw.githubusercontent.com/ByteMeHarder-404/jetlag/main/benchmarks/figures/graph_tradeoff.png)

![Wait, supersede and cancel under lognormal latency for ACT on ALOHA](https://raw.githubusercontent.com/ByteMeHarder-404/jetlag/main/benchmarks/figures/graph_inflight.png)

![A latency trace: distribution and calls in order](https://raw.githubusercontent.com/ByteMeHarder-404/jetlag/main/benchmarks/figures/graph_latency.png)

## Command line

```text
jetlag bench list | show NAME | run NAME --out DIR [--strategy NAME=MODULE:ATTR ...]
jetlag report PATHS... --protocol NAME [--out DIR]
jetlag tune --preset NAME [--target MS | --target-jitter MEAN CV | --target-trace FILE
                           | --target-model SPEC] [--inflight wait supersede ...]
jetlag measure [--preset NAME] [--backend MODULE:ATTR] [--n 200] [--out trace.csv]
               [--plot latency.png]
jetlag plot tolerance RESULTS... [--metric success] [--by strategy] [--where COL=VAL] [--out FILE]
jetlag plot tradeoff RESULTS... --latency-ms MS [--x jerk] [--y success]
jetlag plot compare RESULTS... --latency-ms MS [--across inflight] [--metric success]
jetlag plot latency TRACE [--out FILE]
jetlag --version
```

`python -m jetlag` is the same command.

## Experimental

May change in any release, without deprecation:

- `jetlag.presets`: ready-made environment and policy pairs used by the benchmarks.
- `jetlag.sim.batch`: batched inference across episodes.
- `jetlag.backends.lerobot`: the checkpoint loader follows LeRobot's API, which changes between
  LeRobot's releases. The class names `LeRobotACTBackend` and `LeRobotDiffusionBackend` are
  deprecated, as above, not experimental.
- `jetlag.backends.pokebot`, `jetlag.backends.recording`: a remote API client, and recording and
  replay of a backend's responses.
