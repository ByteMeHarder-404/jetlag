# libero/v1

SmolVLA on LIBERO-Spatial (MuJoCo, 20 Hz), chunk 50, k = 10. Ten tasks; seed s is task s % 10 and trial s // 10. Success: the suite's own check.

`lerobot/smolvla_libero` @ `1611e7bf`, k = 10, blend window = 10. Seeds 200-249, paired across every cell. Tests and thresholds are fixed by the protocol.

## Validation

receding horizon at 0 ms, seeds 300-399: **90/100 = 0.90 [0.83, 0.94]** against the published 0.9. Passes.

## Success by latency (n = 50 each)

| strategy | 0 ms | 200 ms | 500 ms |
|---|---|---|---|
| open loop | 0.68 | 0.70 | 0.30 |
| receding horizon | 0.88 | 0.82 | 0.64 |
| temporal ensemble | 0.76 | 0.70 | 0.72 |
| latency-aware blend | 0.78 | 0.72 | 0.66 |

Mean jerk / seam jump (action units), not tested:

| strategy | 0 ms | 200 ms | 500 ms |
|---|---|---|---|
| open loop | 5047 / 0.481 | 4914 / 0.786 | 5659 / 1.15 |
| receding horizon | 4907 / 0.221 | 4999 / 0.228 | 5711 / 0.363 |
| temporal ensemble | 2156 / 0.115 | 2439 / 0.122 | 2688 / 0.164 |
| latency-aware blend | 3938 / 0.123 | 3934 / 0.115 | 4669 / 0.171 |

## Primary family: exact McNemar, Holm over 12

| latency | A | B | B - A | A only | B only | n | p | p (Holm) |
|---|---|---|---|---|---|---|---|---|
| 0 ms | open loop | receding horizon | +0.20 | 1 | 11 | 50 | 0.0063 | 0.0571 |
| 0 ms | open loop | temporal ensemble | +0.08 | 1 | 5 | 50 | 0.2188 | 1.0000 |
| 0 ms | open loop | latency-aware blend | +0.10 | 2 | 7 | 50 | 0.1797 | 1.0000 |
| 0 ms | receding horizon | temporal ensemble | -0.12 | 7 | 1 | 50 | 0.0703 | 0.5000 |
| 0 ms | receding horizon | latency-aware blend | -0.10 | 5 | 0 | 50 | 0.0625 | 0.5000 |
| 0 ms | temporal ensemble | latency-aware blend | +0.02 | 3 | 4 | 50 | 1.0000 | 1.0000 |
| 500 ms | open loop | receding horizon | +0.34 ** | 3 | 20 | 50 | 0.0005 | 0.0049 |
| 500 ms | open loop | temporal ensemble | +0.42 ** | 1 | 22 | 50 | 0.0000 | 0.0001 |
| 500 ms | open loop | latency-aware blend | +0.36 ** | 2 | 20 | 50 | 0.0001 | 0.0013 |
| 500 ms | receding horizon | temporal ensemble | +0.08 | 2 | 6 | 50 | 0.2891 | 1.0000 |
| 500 ms | receding horizon | latency-aware blend | +0.02 | 3 | 4 | 50 | 1.0000 | 1.0000 |
| 500 ms | temporal ensemble | latency-aware blend | -0.06 | 4 | 1 | 50 | 0.3750 | 1.0000 |

## L_max

Largest tested latency where a non-increasing fit of success stays at or above the threshold; 95% bootstrap intervals (2000 resamples). Primary: **tau** (tau = 0.80; tau_rel = 0.90 x the strategy's own 0 ms success).

| strategy | L_max (primary) | 95% interval | L_max (other) | 95% interval |
|---|---|---|---|---|
| open loop | below tau at 0 ms (tau 0.80) | [below, 0] | 200 ms (tau_rel 0.61) | [0, 200] |
| receding horizon | 200 ms (tau 0.80) | [0, 200] | 200 ms (tau_rel 0.79) | [0, 500] |
| temporal ensemble | below tau at 0 ms (tau 0.80) | [below, 200] | 500 ms (tau_rel 0.68) | [0, 500] |
| latency-aware blend | below tau at 0 ms (tau 0.80) | [below, 200] | 200 ms (tau_rel 0.70) | [0, 500] |
