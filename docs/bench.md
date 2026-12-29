# Benchmark protocols

`jetlag.bench` turns each benchmark into a fixed, versioned protocol, so a new execution method can
be compared with the baselines under exactly the conditions behind the published numbers, and the
result can be reproduced by someone else.

- [Protocols](#protocols)
- [Benchmark your method](#benchmark-your-method)
- [Reports](#reports)
- [Results format](#results-format)
- [Versioning](#versioning)

## Protocols

```console
$ jetlag bench list
aloha-transfer-cube/v1     ACT on ALOHA cube transfer (MuJoCo), 50 Hz, chunk 100
pusht/v1                   Diffusion Policy on Push-T, 10 Hz (one tick = 100 ms), chunk 15, k = 8 ...
libero/v1                  SmolVLA on LIBERO-Spatial (MuJoCo, 20 Hz), chunk 50, k = 10
mock/v1                    A goal-reaching stand-in with ALOHA's shapes
```

A protocol fixes everything that decides a number. `jetlag bench show pusht/v1` prints it:

| | `aloha-transfer-cube/v1` | `pusht/v1` | `libero/v1` |
|---|---|---|---|
| policy | `lerobot/act_aloha_sim_transfer_cube_human` @ `ba73b276` | `lerobot/diffusion_pusht` @ `046fc281` | `lerobot/smolvla_libero` @ `1611e7bf` |
| environment | `gym_aloha/AlohaTransferCube-v0`, 400 steps, 50 Hz | `gym_pusht/PushT-v0`, 10 Hz | LIBERO-Spatial (10 tasks), 220 steps, 20 Hz |
| replan interval `k`, blend window | 20, 20 | 8, 8 | 10, 10 |
| baselines | open loop, receding horizon, temporal ensemble, latency-aware blend | the same, plus LeRobot's aligned merge (`blend_steps = 8`, `blend_weight = 0.5`) | open loop, receding horizon, temporal ensemble, latency-aware blend |
| latencies | 0–1000 ms in steps of 100 | 0–700 ms in steps of 100 | 0, 200 and 500 ms |
| seeds | 200–249, the same in every cell | 200–249 | 200–249 (trials 20–24 of every task) |
| validation | open loop at 0 ms, seeds 0–99, must contain 0.83 | receding horizon at 0 ms, seeds 0–99, must contain 0.654 | receding horizon at 0 ms, seeds 300–399, must contain 0.90 (measured, see below) |
| primary tests | every pair of baselines at 0, 200 and 500 ms | the same | every pair of baselines at 0 and 500 ms |
| primary L_max threshold | τ = 0.80 | τ_rel = 0.9 × own 0 ms success | τ = 0.80 |
| latency and scheduling | constant latency; each request waits for the previous one (`inflight="wait"`), unlimited servers | the same | the same |

`mock/v1` runs in seconds with no simulator and no GPU. Use it to try the workflow; its numbers
mean nothing.

In `libero/v1`, seed `s` is task `s % 10` and trial `s // 10`, and trial `t` starts from the
suite's `t`-th initial state, so a block of ten seeds covers every task once. No published success
rate describes this checkpoint, so its validation target was measured with LeRobot's own evaluator
(`lerobot-eval`, LeRobot 0.7.1): 90/100, ten episodes per task, same horizon, rate and control
mode. jetlag's driver scored 90/100 on the validation seeds. Both runs are in
[`benchmarks/results/libero/validation`](../benchmarks/results/libero/validation/README.md), with
the command that reproduces the comparison. The baseline episodes are in
[`benchmarks/results/libero`](../benchmarks/results/libero/), so, as for the other protocols, you
can run only your method and let the report pair it with them.

The ALOHA and Push-T protocols need the `lerobot`, `gym-aloha` / `gym-pusht` packages, LIBERO
needs `lerobot[libero]`, and all three need a GPU in practice. [kaggle/README.md](../kaggle/README.md)
runs all three on Kaggle's free GPUs.

## Benchmark your method

A method is a [`Strategy`](api.md#strategies). Give the runner a factory that builds one per
episode:

```python
# my_method.py
from jetlag import LatencyAwareBlend

def factory(seed, protocol):
    # Read the protocol's settings if your method uses them.
    return LatencyAwareBlend(k=protocol.k, window=protocol.window // 2)
```

```bash
jetlag bench run pusht/v1 --out results/mine --baselines --strategy mine=my_method:factory
jetlag report results/mine benchmarks/results/pusht --protocol pusht/v1 --out reports/
```

`--baselines` with no names runs only your method; the report then pairs it, seed by seed, with the
published baseline episodes in `benchmarks/results/pusht`. Leave `--baselines` out to rerun the
baselines on your own machine as well. The same from Python:

```python
from jetlag import bench

bench.run("pusht/v1", "results/mine", baselines=[],
          strategies={"mine": lambda seed: MyStrategy(k=8)})
```

What the runner guarantees:

- **Validation first.** The policy's published success rate is reproduced on your machine before
  any comparison is run. If it fails, the run stops with `AdmissionFailed`: a different library
  version, simulator or GPU has changed the policy's behaviour, and comparisons would be
  meaningless. `--skip-admission` runs anyway, and every report on those results is marked
  provisional.
- **Paired seeds.** Every strategy runs on the protocol's seeds, so your method meets the same
  episodes as every baseline.
- **Resumable.** One CSV per (strategy, latency) cell, written row by row. Rerunning the same
  command skips finished cells, so a killed run resumes and a finished one can be extended with
  more strategies.
- **Compute charged.** If your strategy declares `overhead_ms` (compute it spends per request,
  see [writing a strategy](api.md#writing-a-strategy)), the runner adds it to every request's
  latency and records it in the results, so a method that buys success with extra inference is
  compared at the latency it would really have. The baselines declare none.
- **Splittable.** `--latencies-ms` and `--seeds 200-224` run part of the grid; each part writes
  its own files, and `jetlag report` merges them.

## Reports

`jetlag report` runs the protocol's analysis on any set of results. It uses only episodes run under
the protocol's conditions, so whole results directories can be passed. The analysis is fixed in
advance by the protocol, not chosen after seeing the data:

| section | what it is |
|---|---|
| Validation | the validation cell against the published rate; if it fails, nothing else is shown |
| Success by latency | observed success per strategy and latency |
| Smoothness | mean jerk and seam jump per cell (not tested) |
| Primary family | every pair of baselines at the primary latencies: exact McNemar on paired seeds, Holm-corrected across the family |
| Secondary families | as the protocol lists them (Push-T: LeRobot's merge against blending and receding horizon at every latency) |
| Challenger | your method against every baseline at the primary latencies, Holm-corrected within your method's comparisons |
| L_max | the largest tested latency at which an isotonic fit of success stays at or above the threshold, with 95% bootstrap intervals |

It writes `<name>.md`, `<name>.json` (every number, for scripts and tables) and `<name>.png`.
Incomplete cells are listed under Warnings rather than silently dropped.

Running the report on the committed results reproduces the published analysis exactly; the test
suite checks this for the ALOHA, Push-T and LIBERO protocols.

## Results format

A run directory holds one CSV per cell and a `manifest.json`.

**Episode CSV**, one row per episode (`jetlag.results.EPISODE_FIELDS`):

| column | meaning |
|---|---|
| `backend`, `strategy` | preset and strategy name |
| `k`, `window` | replan interval and blend window, in ticks |
| `latency_ms`, `latency_ticks` | simulated inference latency |
| `latency_cv`, `realized_latency_ms` | jitter (0 for constant latency) and the mean latency actually drawn |
| `request_delay`, `blend_steps`, `blend_weight` | strategy options; empty when not applicable |
| `seed`, `success` | episode seed and outcome (0/1) |
| `n_ticks`, `n_requests`, `n_switches`, `n_stalls` | episode length, policy calls, chunk switches, ticks with no chunk |
| `jerk`, `mean_boundary_jump`, `max_boundary_jump` | smoothness ([metric definitions](benchmarks.md#metrics)) |
| `wall_s` | wall-clock time of the episode |
| `inflight`, `max_inflight`, `servers` | request scheduling ([in-flight policies](api.md#in-flight-policies)); `wait`, empty, empty under the v1 protocols |
| `latency_model` | the latency model, e.g. `ar1(mean=300,cv=0.5,rho=0.8)`; empty for constant latency |
| `overhead_ms` | compute charged per request by the strategy |
| `effective_latency_ms`, `mean_action_age_ms`, `n_wasted` | observation-to-arrival time of the requests that arrived, mean age of the observation behind each executed action, and requests cancelled or dropped |

Columns added in 0.3.0 are empty in files written earlier; such episodes read as `inflight="wait"`
with no latency model, which is how they were run.

**Manifest**: protocol, preset, policy and checkpoint revision, task, control rate, how each
strategy was built (class and parameters for baselines, import path for challengers), latencies,
seeds, the validation outcome, jetlag version, time, and the machine (Python, OS, CPU, GPU, and
versions of NumPy, PyTorch, MuJoCo, LeRobot and the gym packages).

`jetlag.results.load_episodes` reads files, directories and globs, including every layout written
since 0.1.0. An episode found in two files is kept once; if the copies disagree, loading fails,
because two different runs are being mixed.

## Versioning

The benchmark suite is versioned separately from the library. The current suite is
**jetlag-bench v1**, and each protocol's name carries its version. A published protocol never
changes: a correction that would change its numbers becomes a new version (`pusht/v2`), and the old
one stays available, so results labelled `pusht/v1` are comparable whichever jetlag release
produced them. When reporting results, cite the protocol name.
