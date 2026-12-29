# jetlag

**Choose and tune how to run an action-chunking robot policy under inference latency.**

[![CI](https://github.com/ByteMeHarder-404/jetlag/actions/workflows/ci.yml/badge.svg)](https://github.com/ByteMeHarder-404/jetlag/actions/workflows/ci.yml)
[![Release](https://img.shields.io/badge/release-v0.4.0-blue)](https://github.com/ByteMeHarder-404/jetlag/blob/main/CHANGELOG.md)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://github.com/ByteMeHarder-404/jetlag/blob/main/pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](https://github.com/ByteMeHarder-404/jetlag/blob/main/LICENSE)

Policies like ACT, Diffusion Policy and VLAs predict a *chunk* of future actions per inference
call. On a real system, inference takes time while the robot keeps moving, so every deployment has
to decide when to re-query, how to account for the ticks that pass during inference, and how to
join each new chunk to the one already executing. Those choices change task success and motion
quality, and the right ones depend on the policy and the latency.

jetlag makes that decision measurable. Give it your policy, your simulator and your latency (a
number, a distribution, or a trace recorded on your hardware) and it reports which execution
strategy holds up, how much latency each one tolerates, and how confident that answer is.

![ACT on ALOHA at 500 ms latency: open loop, receding horizon, temporal ensembling and latency-aware blending on the same episode](https://raw.githubusercontent.com/ByteMeHarder-404/jetlag/main/benchmarks/figures/aloha_500ms_seed8.gif)

<sub>Same policy, same episode, 500 ms inference latency. Only the execution strategy differs.</sub>

## Highlights

- **Tuner.** `jetlag.tune` sweeps latency for every strategy, estimates L_max (the latency each
  tolerates) with bootstrap intervals, and recommends a strategy for your target latency from paired
  seeds, stating when the data cannot separate the candidates.
- **Benchmark protocols.** `jetlag bench` runs your execution method under a frozen, versioned
  protocol (ACT on ALOHA, Diffusion Policy on Push-T, SmolVLA on LIBERO) on the same seeds as the
  published baselines, after checking the policy reproduces its reference success; `jetlag report`
  gives the pre-specified paired analysis.
- **Five strategies, one interface.** Open loop, receding horizon, temporal ensembling, latency-aware
  blending, and a port of LeRobot 0.7's aligned merge, all swappable behind one `Executor`.
- **Realistic latency.** In milliseconds: constant, lognormal jitter, correlated (AR(1)) and
  two-state slowdowns, or replay of a trace; `jetlag measure` records one on your hardware and
  fits the models to it.
- **Request scheduling.** Wait for each request, let new requests supersede pending ones, or cancel
  them; one inference server or many; a method's own compute charged to its latency. Wasted
  requests, effective latency and action age are reported.
- **Graphs.** `jetlag plot` turns any results directory into success-against-latency curves,
  success-against-smoothness trade-offs and side-by-side comparisons, all with 95% intervals;
  `jetlag measure --plot` draws your latency trace, and `jetlag.plot.timeline` one episode.
- **Any policy, any simulator.** One loader for LeRobot checkpoints (ACT, Diffusion Policy, pi0,
  pi0.5, SmolVLA), your own model, or a remote API. A Gymnasium environment becomes a jetlag
  environment with an observation mapping; LIBERO runs through `LiberoEnv`.
- **Validated on real policies.** Benchmarks on LeRobot ACT (ALOHA), Diffusion Policy (Push-T) and
  SmolVLA (LIBERO), each reproducing the checkpoint's reference success rate before any comparison:
  the published one, or for SmolVLA the one LeRobot's own evaluator measures.
- **Statistics built in.** Wilson intervals, isotonic fits, bootstrap, and exact paired tests with
  multiple-comparison correction; every benchmark analysis was specified before its data.
- **Lightweight core.** The library depends only on NumPy; the test suite runs offline.

## Key results

| | ACT on ALOHA, 500 ms | Diffusion Policy on Push-T, 500 ms | SmolVLA on LIBERO, 500 ms |
|---|---|---|---|
| open loop | 0.57 | 0.52 | 0.30 |
| receding horizon | 0.11 | **0.58** | 0.64 |
| temporal ensembling | 0.74 | 0.44 | **0.72** |
| latency-aware blending | **0.76** | **0.58** | 0.66 |
| LeRobot aligned merge (blending on) | 0.42 | 0.46 | not run |

- **On ACT/ALOHA, the strategy decides the outcome.** At 500 ms, receding horizon collapses to 0.11
  while blending holds 0.76 (Holm-corrected p < 0.001), with 27× smaller seams. Blending also stays
  ahead of LeRobot's merge beyond 400 ms (+0.36 at 500 ms).
- **On Diffusion Policy/Push-T, the ranking changes.** Receding horizon matches blending to 500 ms,
  and no strategy is significantly ahead on success.
- **On SmolVLA/LIBERO, any replanning strategy holds up.** At 500 ms receding horizon, ensembling
  and blending stay within 0.08 of each other; only open loop falls (0.30, Holm-corrected
  p ≤ 0.005 against each). Under SmolVLA's measured inference times on a T4 (mean 542 ms), no
  strategy beats receding horizon either.
- **The smoothest strategy is policy-specific too.** Blending has the lowest jerk on ALOHA and
  Push-T wherever chunks overlap; on SmolVLA temporal ensembling does, at about half receding
  horizon's jerk. On the diffusion policy, averaging strategies show about 2× the jerk of plain
  replanning.

<table>
<tr>
<td width="50%"><img src="https://raw.githubusercontent.com/ByteMeHarder-404/jetlag/main/benchmarks/figures/pusht_500ms_seed235.gif" alt="Diffusion Policy on Push-T at 500 ms latency: open loop, receding horizon, temporal ensembling and latency-aware blending on the same episode"></td>
<td width="50%"><img src="https://raw.githubusercontent.com/ByteMeHarder-404/jetlag/main/benchmarks/figures/libero_500ms_seed202.gif" alt="SmolVLA on LIBERO-Spatial at 500 ms latency: open loop, receding horizon, temporal ensembling and latency-aware blending on the same episode"></td>
</tr>
<tr>
<td><sub>Diffusion Policy on Push-T, 500 ms. Receding horizon and blending succeed; open loop and
ensembling run out of time. The most common combination of outcomes, but only on 6 of 50 seeds:
no strategy is significantly ahead here.</sub></td>
<td><sub>SmolVLA on LIBERO-Spatial, 500 ms. Open loop runs out of time; the three replanning
strategies finish within a tick of each other, as they do on 17 of 50 seeds.</sub></td>
</tr>
</table>

<sub>Each episode was picked by a rule fixed before any video was made (the most common combination
of outcomes across the benchmark's 50 seeds, then the median jerk), and every outcome shown matches
the published run.</sub>

The best strategy is policy-specific, which is why jetlag measures it on your policy rather than
prescribing one. Full results: [docs/benchmarks.md](https://github.com/ByteMeHarder-404/jetlag/blob/main/docs/benchmarks.md).

## Installation

```bash
pip install jetlag
```

From source, with optional extras:

```bash
git clone https://github.com/ByteMeHarder-404/jetlag && cd jetlag
pip install -e .                  # core: NumPy only
pip install -e ".[sim,plot]"      # MuJoCo gripper benchmark, figures
pip install -e ".[api]"           # remote-API backend
pip install -e ".[dev]"           # pytest, ruff, mypy
```

The ALOHA and Push-T presets use LeRobot: `pip install "lerobot[dataset]" gym-aloha` or
`pip install "lerobot[dataset,diffusion]" gym-pusht`. LIBERO needs `pip install "lerobot[libero]"`.
Python 3.10+.

## Quickstart

Tune on a built-in preset:

```bash
jetlag tune --preset gripper --target 300                 # constant 300 ms
jetlag tune --preset gripper --target-jitter 300 0.5      # lognormal, mean 300 ms
jetlag tune --preset gripper --target-model ar1:mean=300,cv=0.5,rho=0.8 \
            --inflight wait supersede                     # correlated; compare in-flight policies
jetlag tune --preset aloha --target-trace latencies.csv   # measured, one ms per line
```

Measure your policy's latency on your machine, then tune for it:

```bash
jetlag measure --preset pusht --n 200 --out pusht_trace.csv --plot pusht_latency.png
jetlag tune --preset pusht --target-trace pusht_trace.csv --trace-mode block
```

Graph any results (`pip install "jetlag[plot]"`):

```bash
jetlag plot tolerance results/                       # success against latency
jetlag plot tradeoff results/ --latency-ms 500       # success against jerk
jetlag plot compare results/ --across inflight --latency-ms 500
```

![Success against latency for ACT on ALOHA](https://raw.githubusercontent.com/ByteMeHarder-404/jetlag/main/benchmarks/figures/graph_tolerance.png)

Runnable starting points, each a single file that runs in seconds on a CPU, are in
[`examples/`](https://github.com/ByteMeHarder-404/jetlag/tree/main/examples): wrap your own
policy, measure latency and tune, benchmark your own method, compare in-flight policies, draw
every graph, or wrap your own simulator. A notebook that does the mock-preset quickstart with no
GPU is in [`colab/quickstart.ipynb`](https://github.com/ByteMeHarder-404/jetlag/blob/main/colab/quickstart.ipynb).
The API reference is published from this repository's docs workflow.

Tune on your own policy and simulator:

```python
from jetlag.tune import tune, Trace

report = tune(env, backend_for,                      # backend_for: seed -> your policy
              target=Trace.from_file("latencies.csv"),
              latencies_ms=range(0, 1001, 100), episodes=40)
print(report.to_markdown())                          # recommendation, L_max, full curves
report.plot("tolerance.png")
```

Example output on the gripper preset (lognormal 300 ms, spread 0.5, 40 paired seeds):

| strategy | success [95%] | jerk |
|---|---|---|
| open loop | 0.15 [0.07, 0.29] | 538.5 |
| receding horizon | 0.55 [0.40, 0.69] | 565.6 |
| temporal ensemble | 0.68 [0.52, 0.80] | 434.4 |
| **latency-aware blend (recommended)** | 0.72 [0.57, 0.84] | **45.95** |

> latency_aware_blend has the highest success and is also the smoothest of the strategies
> statistically tied with it (latency_aware_blend, receding_horizon, temporal_ensemble).

## Bring your own policy

A backend is one method: return a `(horizon, action_dim)` chunk whose first action is meant for
`obs.tick`. The executor handles timing, requests and stitching.

```python
import numpy as np
from jetlag import Backend, Executor, Observation, LatencyAwareBlend

class MyPolicy(Backend):
    horizon, action_dim, rate_hz = 50, 7, 50.0

    def predict(self, obs: Observation) -> np.ndarray:
        chunk = my_model(obs.state, obs.image)   # your network
        return self._check(chunk)                # validates shape and finiteness

executor = Executor(MyPolicy(), LatencyAwareBlend(k=10, window=16), latency_ms=200)
for t in range(n_ticks):
    action = executor.step(Observation(tick=t, state=state, image=frame))
    state, frame = sim.step(action)
```

`latency_ms` is a number, a latency model such as `AR1Lognormal(300, cv=0.5, rho=0.8)`, or a
function `tick -> ms`; `inflight="supersede"` lets requests overlap. See
[latency and request scheduling](https://github.com/ByteMeHarder-404/jetlag/blob/main/docs/api.md#latency-and-request-scheduling).
Policies that condition on observation history can override `Backend.observe`, which the executor
calls on every tick.

`jetlag.plot.timeline` shows what the executor did: which request was computing, which chunk drove
the robot, and where it stalled or switched. Here, the same episode under the three in-flight
policies:

![Timeline of one episode under the wait, supersede and cancel in-flight policies](https://raw.githubusercontent.com/ByteMeHarder-404/jetlag/main/benchmarks/figures/inflight_timeline.png)

## Strategies

| strategy | class | behaviour |
|---|---|---|
| Open loop | `OpenLoop` | Execute the whole chunk, then request the next. |
| Receding horizon | `RecedingHorizon(k, request_delay=0)` | Re-query every `k` ticks; switch to the new chunk when it arrives, aligned to the current tick. |
| Temporal ensembling | `TemporalEnsemble(k, m, guard=None)` | Average all chunks covering the current tick, weighted toward the newest; optional guard that follows the new chunk alone when it disagrees. |
| Latency-aware blending | `LatencyAwareBlend(k, window)` | Keep executing the committed plan, then crossfade into the new chunk over `window` ticks. |
| LeRobot aligned merge | `LeRobotAlignedMerge(k, blend_steps, blend_weight)` | Port of LeRobot 0.7's `aligned` merge with constant-weight blending. |

All strategies work in Euclidean action spaces and, through `PoseSpace`, with quaternion
orientation (slerp).

## Benchmarks

| benchmark | policy | episodes | details |
|---|---|---|---|
| ALOHA cube transfer | `lerobot/act_aloha_sim_transfer_cube_human` | 1,290 sweep + 2,200 curve + jitter, `request_delay` and merge studies | [ACT on ALOHA](https://github.com/ByteMeHarder-404/jetlag/blob/main/docs/benchmarks.md#act-on-aloha) |
| Push-T | `lerobot/diffusion_pusht` | 100 validation + 2,000 grid | [Diffusion Policy on Push-T](https://github.com/ByteMeHarder-404/jetlag/blob/main/docs/benchmarks.md#diffusion-policy-on-push-t) |
| LIBERO-Spatial | `lerobot/smolvla_libero` | 100 validation + 600 grid + 200 measured latency | [SmolVLA on LIBERO-Spatial](https://github.com/ByteMeHarder-404/jetlag/blob/main/docs/benchmarks.md#smolvla-on-libero-spatial) |
| Gripper pick-up (MuJoCo) | scripted chunk policy | 4,000 | [Scripted gripper](https://github.com/ByteMeHarder-404/jetlag/blob/main/docs/benchmarks.md#scripted-gripper-in-mujoco) |

The gripper benchmark reproduces on a laptop CPU, compared episode by episode against the committed
results:

```bash
pip install -e ".[sim,plot]"
python scripts/reproduce.py                # 4,000 episodes, ~10 min
python scripts/reproduce.py --episodes 10  # quick check
```

The ALOHA, Push-T and LIBERO benchmarks run on GPU via Kaggle; see [kaggle/README.md](https://github.com/ByteMeHarder-404/jetlag/blob/main/kaggle/README.md).

### Benchmark your own method

Each learned-policy benchmark is a versioned protocol (`aloha-transfer-cube/v1`, `pusht/v1`,
`libero/v1`) that fixes the checkpoint, latency grid, seeds, validation check and statistical tests.
Write your method as a
[`Strategy`](https://github.com/ByteMeHarder-404/jetlag/blob/main/docs/api.md#writing-a-strategy)
and run it against the published baseline episodes:

```bash
jetlag bench show pusht/v1
jetlag bench run pusht/v1 --out results/mine --baselines --strategy mine=my_method:factory
jetlag report results/mine benchmarks/results/pusht --protocol pusht/v1 --out reports/
```

The report pairs your method with every baseline seed by seed, corrects for multiple comparisons,
and estimates its latency tolerance. Details: [docs/bench.md](https://github.com/ByteMeHarder-404/jetlag/blob/main/docs/bench.md).
Per-episode CSVs for every result are in [`benchmarks/results/`](https://github.com/ByteMeHarder-404/jetlag/tree/main/benchmarks/results/).

## Scope

jetlag is a measurement and tuning tool. Its executor simulates latency deterministically, so every
comparison is exact and repeatable; to run the chosen strategy on hardware, use a runtime built for
deployment, such as LeRobot's async inference. Details of the simulation model are in
[docs/benchmarks.md](https://github.com/ByteMeHarder-404/jetlag/blob/main/docs/benchmarks.md#simulation-model).

## Roadmap

- Policy-aware execution methods that query the policy more than once per request (bidirectional
  decoding, inpainting), with their compute charged.
- Real-Time Chunking.
- Reaction to mid-chunk world changes as a measured metric.

## Documentation

| | |
|---|---|
| [docs/benchmarks.md](https://github.com/ByteMeHarder-404/jetlag/blob/main/docs/benchmarks.md) | Full benchmark results, methodology, metrics and simulation model |
| [docs/bench.md](https://github.com/ByteMeHarder-404/jetlag/blob/main/docs/bench.md) | Benchmark protocols: running them, adding your method, results format, versioning |
| [docs/api.md](https://github.com/ByteMeHarder-404/jetlag/blob/main/docs/api.md) | Public API, writing a strategy, and the stability policy |
| [examples/](https://github.com/ByteMeHarder-404/jetlag/tree/main/examples) | Runnable scripts: your policy, measure and tune, benchmark your method, in-flight policies, graphs |
| [CONTRIBUTING.md](https://github.com/ByteMeHarder-404/jetlag/blob/main/CONTRIBUTING.md) | Adding a method, a policy, a simulator, results or a latency trace |
| [kaggle/README.md](https://github.com/ByteMeHarder-404/jetlag/blob/main/kaggle/README.md) | Running the GPU benchmarks on Kaggle |
| [CHANGELOG.md](https://github.com/ByteMeHarder-404/jetlag/blob/main/CHANGELOG.md) | Release notes |

## License

[MIT](https://github.com/ByteMeHarder-404/jetlag/blob/main/LICENSE)
