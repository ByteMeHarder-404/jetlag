# Benchmarks

Full results behind the summary in the [README](../README.md). Raw per-episode CSVs are in
[`benchmarks/results/`](../benchmarks/results/), and each analysis script regenerates its tables in
[`benchmarks/figures/`](../benchmarks/figures/).

- [Methodology](#methodology)
- [Metrics](#metrics)
- [ACT on ALOHA](#act-on-aloha)
- [Diffusion Policy on Push-T](#diffusion-policy-on-push-t)
- [SmolVLA on LIBERO-Spatial](#smolvla-on-libero-spatial)
- [Scripted gripper in MuJoCo](#scripted-gripper-in-mujoco)
- [Simulation model](#simulation-model)

## Methodology

- **Validation before comparison.** Each learned policy is first run under the protocol it was
  published with, and must reproduce its published success rate (Wilson 95% interval) before any
  strategy comparison is reported.
- **Pre-specified analysis.** For every benchmark, the thresholds, test families and corrections
  were fixed before the episodes were run.
- **Paired seeds.** Every strategy and latency runs on the same seeds, so differences are compared
  episode by episode (exact McNemar) rather than between independent samples.
- **Multiple comparisons.** p-values are Holm-corrected within each family of tests; only corrected
  results are called significant.
- **Pinned checkpoints.** Policies load fixed Hugging Face Hub revisions, so results refer to exact
  weights.

## Metrics

Computed per episode by `jetlag.metrics` and averaged over episodes.

| metric | definition | unit | better |
|---|---|---|---|
| **success** | ALOHA: gym-aloha's staged reward reaches its maximum (cube grasped, transferred and held) at any tick. Push-T: gym-pusht's rule, block covers > 95% of the goal at any tick. Gripper: the cube rises ≥ 5 cm above its resting height and stays there for 10 consecutive ticks. | fraction of episodes | higher |
| **jerk** | Root mean square of the third difference of the *executed* actions, times rate³: `sqrt(mean_t ‖Δ³a_t‖²) · f³`. Whole-episode smoothness. | action units / s³ | lower |
| **seam jump** | At each tick where a new chunk takes over: distance from the executed action to the straight-line continuation of the previous two, `‖a_t − (2a_{t−1} − a_{t−2})‖`. Constant-velocity motion scores 0. | action units | lower |
| **stalls** | Ticks on which no chunk covered the current tick, so the last action was held. | ticks | lower |
| **L_max** | The largest tested latency at which a monotone (isotonic) fit of success stays ≥ τ, with a bootstrap interval. τ = 0.80 absolute, and τ_rel = 0.9 × the strategy's own 0 ms success. | ms | higher |

On ALOHA, jerk and seam use all 14 joint channels. In the gripper benchmark they use the hand's
position only, since the gripper channel steps open-to-closed once per episode. Episodes end on
success; jerk and seam are per-tick averages, so short and long episodes are comparable.

Success intervals are Wilson 95%. Differences use an exact McNemar test on paired seeds (or a
two-proportion z-test for independent samples), Holm-corrected within each pre-registered family.

## ACT on ALOHA

![Strategy vs inference latency, ACT on ALOHA](../benchmarks/figures/aloha_sweep.png)

`lerobot/act_aloha_sim_transfer_cube_human` on `gym_aloha/AlohaTransferCube-v0`, 400-step episodes,
50 Hz, chunk 100, `k = 20`. 1,290 episodes pooled from three disjoint seed sets run on different
machines (n = 120 per cell at 0 and 500 ms; 70 at 200 ms, 120 for open loop), checked for agreement
cell by cell. One request is in flight at a time, so the effective replan interval is
`max(k, latency)`.

**Validation.** Open loop at 0 ms reproduces the checkpoint's published success:
**81/100 [0.72, 0.88]** against 0.83.

| strategy | success @ 0 ms | @ 200 ms | @ 500 ms | jerk @ 500 ms | seam @ 500 ms |
|---|---|---|---|---|---|
| open loop | **0.82** [0.74, 0.88] | 0.72 [0.64, 0.80] | 0.57 [0.49, 0.66] | 15732 | 0.486 |
| receding horizon | 0.66 [0.57, 0.74] | 0.63 [0.51, 0.73] | 0.11 [0.06, 0.18] | 34373 | 0.470 |
| temporal ensemble | 0.77 [0.68, 0.83] | 0.80 [0.69, 0.88] | 0.74 [0.66, 0.81] | 8092 | 0.094 |
| latency-aware blend | 0.76 [0.67, 0.83] | **0.86** [0.76, 0.92] | **0.76** [0.67, 0.83] | **5291** | **0.017** |

Significant after Holm correction over 18 pairwise comparisons:

- At 500 ms, receding horizon is below every other strategy: −0.65 vs blending, −0.63 vs
  ensembling, −0.47 vs open loop.
- At 500 ms, blending beats open loop by 0.18.
- At 200 ms, receding horizon is below blending by 0.23.
- Blending's seam jump is 27× smaller than receding horizon's at 500 ms.

At 0 ms no difference is significant; open loop, the protocol the checkpoint was evaluated with, is
nominally best. Ensembling and blending never differ in success.

![All four strategies on one ALOHA episode at 500 ms latency](../benchmarks/figures/aloha_500ms_seed8.gif)

One episode, every strategy, 500 ms latency, real time ([mp4](../benchmarks/figures/aloha_500ms_seed8.mp4)).
Open loop misses the cube; receding horizon grasps it but never completes the handover; ensembling
and blending complete it. Seed 8 is representative: receding horizon fails on 107 of 120 seeds at
this latency, and this episode's jerk is near the median. Each outcome is checked against the
benchmark CSV at render time (`scripts/make_video.py`).

### Latency tolerance, 0-1000 ms

![Success against latency from 0 to 1000 ms, with isotonic fits](../benchmarks/figures/aloha_latency_tolerance.png)

Every strategy from 0 to 1000 ms in 100 ms steps, 50 seeds per point (2,200 episodes). This curve,
with the validation cell, is the `aloha-transfer-cube/v1` protocol ([docs/bench.md](bench.md)); the
pairwise results above come from the larger pooled sweep.

| strategy | L_max, τ = 0.80 | L_max, τ_rel |
|---|---|---|
| open loop | 100 ms [below, 200] | 200 ms [0, 400] |
| receding horizon | never reaches 0.80 | 200 ms [0, 300] |
| temporal ensemble | never reaches 0.80 | **600 ms** [0, 600] |
| latency-aware blend | **300 ms** [below, 500] | **500 ms** [100, 900] |

Brackets are 95% bootstrap intervals; at 50 episodes per point L_max is resolved to a few hundred
milliseconds. Beyond about 600 ms every strategy degrades; at 1000 ms none reaches 0.35.

### Variable latency

Per-request latency drawn from a lognormal (mean 200 or 500 ms, spread 0.5 or 1.0), on the same
seeds as the constant-latency run, compared episode by episode (exact McNemar, Holm over 16).

| at a 500 ms mean | constant | spread 0.5 | spread 1.0 |
|---|---|---|---|
| open loop | 0.56 | 0.46 | 0.50 |
| receding horizon | 0.10 | **0.50** | **0.54** |
| temporal ensemble | 0.72 | 0.64 | 0.60 |
| latency-aware blend | 0.78 | 0.70 | 0.56 |

Jitter **rescues** receding horizon (0.10 → 0.54, corrected p = 0.001). The other strategies lose
ground under heavy jitter, and at spread 1.0 all four sit between 0.50 and 0.60.

### The receding-horizon cliff and `request_delay`

Receding horizon collapses where latency reaches the replan interval: 0.56 at 300 ms, 0.14 at
400 ms (= 20 ticks = `k`). Two candidate mechanisms were tested with pre-registered predictions,
50 paired seeds per cell ([full tables](../benchmarks/figures/receding_horizon.md)):

| receding horizon, `k = 20` | 300 ms | 400 ms | 500 ms | 600 ms |
|---|---|---|---|---|
| no wait | 0.56 | 0.14 | 0.10 | 0.30 |
| **fixed 5-tick wait** before each request | 0.68 | **0.64** | **0.62** | **0.64** |
| random 0-10-tick wait | 0.72 | **0.58** | **0.58** | **0.56** |

Bold: significant against no wait after Holm correction (p ≤ 0.013). A fixed wait helps as much as
a random one, so irregular timing is not the mechanism; a wait never makes a chunk fresher, so
freshness is not either. The cliff moves with `k` (at `k = 30` it falls between 500 and 600 ms,
p = 0.010), so it is tied to the replan schedule. In practice, `RecedingHorizon(request_delay=5)`
recovers most of the loss at 400-600 ms, though not up to blending (0.74-0.78). Replan interval
matters even without latency: at 0 ms, receding horizon gets 0.08 at `k = 10`, 0.66 at `k = 20`
and 0.86 at `k = 30`.

### Request scheduling: wait, supersede, cancel

Can a strategy send a new request while one is still in flight? `inflight="wait"` (the default,
and every result above) holds the next request until the current one lands; `"supersede"` sends
it on schedule and keeps up to two in flight; `"cancel"` sends it on schedule and drops the
pending one. Same 50 paired seeds, `k = 20` unless stated, exact McNemar with Holm correction
within each group; the analysis was fixed before the runs
([`scripts/analyze_inflight.py`](../scripts/analyze_inflight.py), data in
[`benchmarks/results/aloha_inflight/`](../benchmarks/results/aloha_inflight/)).

| constant latency | wait | supersede |
|---|---|---|
| receding horizon, 500 ms | 0.10 | 0.10 |
| receding horizon, 800 ms | 0.18 | 0.08 |
| temporal ensemble, 500 ms | 0.72 | 0.70 |
| temporal ensemble, 800 ms | 0.44 | **0.68** |
| latency-aware blend, 500 ms | 0.78 | 0.88 |
| latency-aware blend, 800 ms | 0.62 | 0.68 |

Bold: significant after correction (+0.24, 95% interval [+0.12, +0.36], corrected p = 0.003;
12 seeds improved, none got worse). At 800 ms a request takes 40 ticks, so waiting halves how
often temporal ensembling gets a new chunk to average in; overlapping restores the 20-tick
schedule. **Overlapping does not fix receding horizon's cliff** (0.10 → 0.10 at 500 ms): the cliff
is about when chunks switch, not how often they arrive, consistent with the `request_delay` result
above.

| lognormal, 500 ms mean, spread 0.5 | wait | supersede | cancel |
|---|---|---|---|
| receding horizon | 0.50 | 0.60 | 0.64 |
| temporal ensemble | 0.64 | 0.78 | 0.72 |
| latency-aware blend | 0.70 | 0.86 | 0.68 |

No difference here survives correction. Supersede was never worse and removed all stalls (3.3 →
0 stall ticks per episode) for about 1.5 wasted requests per episode. Cancel looks fast (effective
latency about 325 ms) only because slow requests are discarded; it brings about 20 stall ticks and
8.6 wasted requests per episode and no success gain.

Replanning faster than the latency (`k = 10`, 500 ms, up to three in flight) did not help either:
receding horizon 0.28 → 0.12, temporal ensemble 0.72 → 0.70, latency-aware blend 0.74 → 0.78,
none significant, although supersede made actions about 130 ms fresher and seams smaller.
Correlated latency (AR(1), correlation 0.8) instead of independent draws at the same mean and
spread changed no strategy's success detectably.

With 50 seeds per cell, differences below about 0.2 cannot be ruled out. **In practice:** under
jitter, or when latency is well above the replan interval, `inflight="supersede"` costs little
and is the better default for ensembling and blending; `cancel` is rarely worth it.

### LeRobot's merge

LeRobot 0.7's `aligned` merge, ported as `LeRobotAlignedMerge`, under the same harness and seeds.
Its default (`blend_steps = 0`) is receding horizon. Best setting found
(`blend_steps = 20, blend_weight = 0.5`):

| | 0 ms | 200 ms | 400 ms | 500 ms | 700 ms | jerk @ 500 ms |
|---|---|---|---|---|---|---|
| LeRobot aligned merge, 20 steps, w 0.5 | 0.82 | 0.78 | 0.82 | 0.42 | 0.30 | 21075 |
| latency-aware blend | 0.80 | 0.82 | 0.74 | **0.78** | **0.60** | **5357** |

Level up to 400 ms. Beyond it, latency-aware blending is ahead at 500 ms (+0.36, Holm p = 0.006)
and 700 ms (+0.30, p = 0.030), against all three LeRobot settings tried (Holm over 30). LeRobot's
merge has 2-4× the jerk at every latency. Enabling its blending is clearly worthwhile: 20 steps lift
it from 0.14 to 0.82 at 400 ms.

## Diffusion Policy on Push-T

![Success vs latency, Diffusion Policy on Push-T](../benchmarks/figures/pusht_latency_tolerance.png)

`lerobot/diffusion_pusht` (pinned revision) on `gym_pusht/PushT-v0`: a diffusion sampler, a 2-D
action, 10 Hz (one tick = 100 ms), 15-action chunks, `k = 8` (LeRobot's own replan interval).
Five strategies × 8 latencies × 50 paired seeds; LeRobot's merge uses `blend_steps = 8`,
`blend_weight = 0.5`. This is the `pusht/v1` protocol: `jetlag report benchmarks/results/pusht
--protocol pusht/v1` regenerates the analysis ([docs/bench.md](bench.md)).

**Validation.** Receding horizon `k = 8` at 0 ms, LeRobot's protocol: **60/100 [0.50, 0.69]**
against the published 0.654 (LeRobot's own `lerobot-eval` gives 61/100 on the same setup).

| strategy | 0 ms | 100 | 200 | 300 | 400 | 500 | 600 | 700 ms |
|---|---|---|---|---|---|---|---|---|
| open loop | **0.70** | 0.46 | 0.52 | 0.52 | 0.44 | 0.52 | 0.48 | 0.40 |
| receding horizon | 0.66 | **0.74** | 0.60 | **0.68** | **0.68** | **0.58** | 0.40 | 0.34 |
| temporal ensemble | 0.58 | 0.58 | 0.50 | 0.62 | 0.44 | 0.44 | 0.44 | 0.34 |
| latency-aware blend | 0.52 | 0.62 | **0.68** | **0.68** | 0.52 | **0.58** | 0.40 | 0.34 |
| LeRobot's merge | 0.62 | 0.66 | 0.50 | 0.52 | 0.48 | 0.46 | 0.36 | 0.34 |

No pairwise success difference is significant (18 primary + 16 secondary McNemar tests, Holm; the
smallest adjusted p is 0.78). At n = 50 the design detects differences of about 0.25. Receding
horizon, the weakest strategy on ALOHA under fixed delay, matches blending to 500 ms here.

| jerk (px/s³) | 0 ms | 200 ms | 400 ms |
|---|---|---|---|
| open loop | 8476 | 18257 | 27492 |
| receding horizon | 8487 | 16796 | 23540 |
| temporal ensemble | 17744 | 20615 | 23105 |
| latency-aware blend | **6294** | **6960** | **10479** |
| LeRobot's merge | 19588 | 20432 | 22122 |

Blending is the smoothest wherever chunks overlap. Temporal ensembling and LeRobot's merge have
about twice receding horizon's jerk even at 0 ms, consistent with averaging across different
sampled plans (descriptive, not tested). At 700 ms every replanning strategy produces identical
episodes: a 15-action chunk executed 8 at a time leaves no overlap. Full tables and L_max:
[benchmarks/figures/pusht.md](../benchmarks/figures/pusht.md).

![All four strategies on one Push-T episode at 500 ms latency](../benchmarks/figures/pusht_500ms_seed235.gif)

One episode, every strategy, 500 ms latency, real time ([mp4](../benchmarks/figures/pusht_500ms_seed235.mp4)).
Receding horizon and blending push the T onto its target; open loop and ensembling run out of time.
No outcome is typical here: the combination shown is the most common across the 50 seeds, but
occurs on only 6 of them. The episode was picked by a rule fixed before any video was made: the
most common combination of outcomes, then the seed whose jerk (averaged over the strategies) is
closest to the median among those seeds (`scripts/make_video.py --choose pusht`). The frames come
from rerunning the published command with `--frames`; all 200 rerun episodes reproduce their
published rows exactly, wall-clock time aside.

## SmolVLA on LIBERO-Spatial

![Success vs latency, SmolVLA on LIBERO-Spatial](../benchmarks/figures/libero_latency_tolerance.png)

`lerobot/smolvla_libero` (pinned revision) on LIBERO-Spatial through `LiberoEnv`: a
vision-language-action model, ten tasks, 220-step episodes, 20 Hz (one tick = 50 ms), 50-action
chunks, `k = 10`. Four strategies × 3 latencies × 50 paired seeds; seed `s` is task `s % 10` and
initial state `s // 10`. This is the `libero/v1` protocol: `jetlag report benchmarks/results/libero
--protocol libero/v1` regenerates the analysis ([docs/bench.md](bench.md)).

**Validation.** No published success rate describes this checkpoint, so the target was measured with
LeRobot's own `lerobot-eval`: 90/100. Receding horizon at 0 ms in jetlag: **90/100 [0.83, 0.94]**
([evidence](../benchmarks/results/libero/validation/README.md)).

| strategy | 0 ms | 200 ms | 500 ms | jerk @ 500 ms | seam @ 500 ms |
|---|---|---|---|---|---|
| open loop | 0.68 | 0.70 | 0.30 | 5659 | 1.15 |
| receding horizon | **0.88** | **0.82** | 0.64 | 5711 | 0.363 |
| temporal ensemble | 0.76 | 0.70 | **0.72** | **2688** | **0.164** |
| latency-aware blend | 0.78 | 0.72 | 0.66 | 4669 | 0.171 |

Significant after Holm correction over the 12 primary comparisons (every pair at 0 and 500 ms):

- At 500 ms, open loop is below every other strategy: −0.34 vs receding horizon, −0.42 vs
  ensembling, −0.36 vs blending (corrected p ≤ 0.005).

Nothing else survives correction. At 0 ms receding horizon is nominally ahead of every other
strategy (+0.20 over open loop, 11 seeds to 1, corrected p = 0.057); at 500 ms the three replanning
strategies are within 0.08 of each other. Only receding horizon reaches τ = 0.80 at all, up to
200 ms (L_max 200 ms, interval [0, 200]).

Receding horizon does not collapse here. On ALOHA it collapses once latency reaches its replan
interval (400 ms = `k` ticks); here 500 ms is also exactly `k` ticks, and it keeps 0.64. Temporal
ensembling has the lowest jerk at every latency, about half of receding horizon's, with blending in
between (both descriptive, not tested). Full tables and L_max:
[benchmarks/figures/libero.md](../benchmarks/figures/libero.md).

![All four strategies on one LIBERO-Spatial episode at 500 ms latency](../benchmarks/figures/libero_500ms_seed202.gif)

One episode, every strategy, 500 ms latency, real time ([mp4](../benchmarks/figures/libero_500ms_seed202.mp4)).
Open loop runs out of time at 220 steps; receding horizon, ensembling and blending place the bowl
within a tick of each other (steps 95, 95, 96). The combination shown is the most common across the
50 seeds (17 of them), picked by the same rule as Push-T's (`scripts/make_video.py --choose
libero`). The published grid ran five seeds per process, and an episode in LeRobot's LIBERO
environment may depend on what ran before it, so the frames come from replaying seed 202's block
from its start (seeds 200–202, one process per strategy); all 12 rerun episodes reproduce their
published rows exactly, wall-clock time aside.

### Measured latency

The same four strategies and seeds, with each request's latency replayed from 200 SmolVLA inference
times measured on a Kaggle T4 (`trace:builtin=smolvla-libero-t4`: mean 542 ms, 511-635 ms) instead
of a constant. Each episode starts the trace at a point set by its seed, so every strategy sees the
same latencies. The analysis was fixed before the run: each strategy against receding horizon, exact
McNemar, Holm over 3 ([`scripts/analyze_libero_trace.py`](../scripts/analyze_libero_trace.py), data
in [`benchmarks/results/libero_trace/`](../benchmarks/results/libero_trace/)).

| strategy | success | 95% interval | jerk |
|---|---|---|---|
| receding horizon | 0.64 | [0.50, 0.76] | 6156 |
| open loop | 0.24 | [0.14, 0.37] | 5888 |
| temporal ensemble | **0.68** | [0.54, 0.79] | **2855** |
| latency-aware blend | 0.66 | [0.52, 0.78] | 4727 |

No strategy beats receding horizon. Open loop is worse (2 seeds to 22, corrected p = 0.0001);
ensembling and blending are one or two episodes ahead of it, which is not significant (corrected
p = 1). The rates are close to the constant 500 ms column above (descriptive; the trace mean is
542 ms). With 50 seeds per cell, a small difference between the replanning strategies cannot be
ruled out.

**In practice:** for SmolVLA on LIBERO at about half a second of latency, keep replanning. Which
replanning strategy you choose matters little for success here, and ensembling gives the smoothest
motion.

## Scripted gripper in MuJoCo

![Chunk execution under inference latency, scripted gripper](../benchmarks/figures/gripper_sweep.png)

A floating gripper picking up a cube, driven by a scripted chunk policy (a smooth reference path
plus a per-chunk deviation growing with lead time). 4 strategies × 5 latencies × 200 seeds = 4,000
episodes; runs on a laptop CPU and is reproduced episode by episode by `scripts/reproduce.py`.

| strategy | success @ 0 ms | @ 200 ms | @ 500 ms | jerk | seam jump |
|---|---|---|---|---|---|
| open loop | 0.395 | 0.255 | 0.145 | 526 | 0.047 |
| receding horizon | **1.000** | 0.755 | 0.415 | 322 | 0.018 |
| temporal ensemble | 0.940 | 0.820 | 0.415 | 288 | 0.007 |
| latency-aware blend | 0.895 | **0.860** | **0.465** | **14** | **0.0008** |

Blending cuts jerk 20-40× and seam discontinuity 20× at every latency. On success it trades: at
0 ms receding horizon solves every episode and blending is lower (−0.105, p < 0.0001), because
fading into a new chunk only adds lag when there is no delay; by 200 ms that reverses (+0.105,
p = 0.008). The scripted policy is unimodal, so it is a test of the executor, not a stand-in for
learned policies: its ranking differs from both real benchmarks above.

## Simulation model

jetlag measures execution strategies under latency it controls exactly:

- `Executor.step()` calls the policy synchronously and withholds the chunk for the configured
  number of ticks, so every run is repeatable to the episode. For deployment on hardware, use the
  chosen strategy in a runtime built for it, such as LeRobot's async inference.
- Latency is constant, lognormal and independent per request, or replayed from a measured trace.
- One request is in flight at a time and is never cancelled; every strategy waits for it.
- Blends are linear (or smoothstep) in action space, with slerp for quaternions; they respect box
  joint limits but do not bound velocity or check collisions.
