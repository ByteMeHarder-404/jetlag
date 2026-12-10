# pusht/v1

Diffusion Policy on Push-T, 10 Hz (one tick = 100 ms), chunk 15, k = 8 (LeRobot's own replan interval). Success: block covers > 95% of the goal.

`lerobot/diffusion_pusht` @ `046fc281`, k = 8, blend window = 8. Seeds 200-249, paired across every cell. Tests and thresholds are fixed by the protocol.

## Validation

receding horizon at 0 ms, seeds 0-99: **60/100 = 0.60 [0.50, 0.69]** against the published 0.654. Passes.

## Success by latency (n = 50 each)

| strategy | 0 ms | 100 ms | 200 ms | 300 ms | 400 ms | 500 ms | 600 ms | 700 ms |
|---|---|---|---|---|---|---|---|---|
| open loop | 0.70 | 0.46 | 0.52 | 0.52 | 0.44 | 0.52 | 0.48 | 0.40 |
| receding horizon | 0.66 | 0.74 | 0.60 | 0.68 | 0.68 | 0.58 | 0.40 | 0.34 |
| temporal ensemble | 0.58 | 0.58 | 0.50 | 0.62 | 0.44 | 0.44 | 0.44 | 0.34 |
| latency-aware blend | 0.52 | 0.62 | 0.68 | 0.68 | 0.52 | 0.58 | 0.40 | 0.34 |
| LeRobot aligned merge | 0.62 | 0.66 | 0.50 | 0.52 | 0.48 | 0.46 | 0.36 | 0.34 |

Mean jerk / seam jump (action units), not tested:

| strategy | 0 ms | 100 ms | 200 ms | 300 ms | 400 ms | 500 ms | 600 ms | 700 ms |
|---|---|---|---|---|---|---|---|---|
| open loop | 8476 / 7.98 | 12529 / 14.9 | 18257 / 22.5 | 22260 / 29.9 | 27492 / 38 | 31390 / 43.1 | 37497 / 52 | 40223 / 55.9 |
| receding horizon | 8487 / 6.45 | 11794 / 10.7 | 16796 / 14.3 | 20560 / 17.9 | 23540 / 20.2 | 28362 / 24.1 | 38071 / 33.7 | 41579 / 37.5 |
| temporal ensemble | 17744 / 15.1 | 17864 / 7.44 | 20615 / 9.94 | 21076 / 11.4 | 23105 / 13.5 | 27116 / 15.7 | 18639 / 18.4 | 41579 / 37.5 |
| latency-aware blend | 6294 / 3.18 | 6583 / 3.44 | 6960 / 3.74 | 7826 / 4.74 | 10479 / 7.14 | 15220 / 13.7 | 38071 / 33.7 | 41579 / 37.5 |
| LeRobot aligned merge | 19588 / 16.1 | 18787 / 7.33 | 20432 / 9.36 | 21897 / 11.5 | 22122 / 12.5 | 26874 / 14.5 | 19631 / 18.7 | 41579 / 37.5 |

## Primary family: exact McNemar, Holm over 18

| latency | A | B | B - A | A only | B only | n | p | p (Holm) |
|---|---|---|---|---|---|---|---|---|
| 0 ms | open loop | receding horizon | -0.04 | 10 | 8 | 50 | 0.8145 | 1.0000 |
| 0 ms | open loop | temporal ensemble | -0.12 | 13 | 7 | 50 | 0.2632 | 1.0000 |
| 0 ms | open loop | latency-aware blend | -0.18 | 16 | 7 | 50 | 0.0931 | 1.0000 |
| 0 ms | receding horizon | temporal ensemble | -0.08 | 15 | 11 | 50 | 0.5572 | 1.0000 |
| 0 ms | receding horizon | latency-aware blend | -0.14 | 16 | 9 | 50 | 0.2295 | 1.0000 |
| 0 ms | temporal ensemble | latency-aware blend | -0.06 | 12 | 9 | 50 | 0.6636 | 1.0000 |
| 200 ms | open loop | receding horizon | +0.08 | 12 | 16 | 50 | 0.5716 | 1.0000 |
| 200 ms | open loop | temporal ensemble | -0.02 | 11 | 10 | 50 | 1.0000 | 1.0000 |
| 200 ms | open loop | latency-aware blend | +0.16 | 7 | 15 | 50 | 0.1338 | 1.0000 |
| 200 ms | receding horizon | temporal ensemble | -0.10 | 14 | 9 | 50 | 0.4049 | 1.0000 |
| 200 ms | receding horizon | latency-aware blend | +0.08 | 6 | 10 | 50 | 0.4545 | 1.0000 |
| 200 ms | temporal ensemble | latency-aware blend | +0.18 | 5 | 14 | 50 | 0.0636 | 1.0000 |
| 500 ms | open loop | receding horizon | +0.06 | 10 | 13 | 50 | 0.6776 | 1.0000 |
| 500 ms | open loop | temporal ensemble | -0.08 | 14 | 10 | 50 | 0.5413 | 1.0000 |
| 500 ms | open loop | latency-aware blend | +0.06 | 12 | 15 | 50 | 0.7011 | 1.0000 |
| 500 ms | receding horizon | temporal ensemble | -0.14 | 14 | 7 | 50 | 0.1892 | 1.0000 |
| 500 ms | receding horizon | latency-aware blend | +0.00 | 10 | 10 | 50 | 1.0000 | 1.0000 |
| 500 ms | temporal ensemble | latency-aware blend | +0.14 | 10 | 17 | 50 | 0.2478 | 1.0000 |

## Secondary family: LeRobot aligned merge: exact McNemar, Holm over 16

| latency | A | B | B - A | A only | B only | n | p | p (Holm) |
|---|---|---|---|---|---|---|---|---|
| 0 ms | latency-aware blend | LeRobot aligned merge | +0.10 | 8 | 13 | 50 | 0.3833 | 1.0000 |
| 0 ms | receding horizon | LeRobot aligned merge | -0.04 | 12 | 10 | 50 | 0.8318 | 1.0000 |
| 100 ms | latency-aware blend | LeRobot aligned merge | +0.04 | 7 | 9 | 50 | 0.8036 | 1.0000 |
| 100 ms | receding horizon | LeRobot aligned merge | -0.08 | 11 | 7 | 50 | 0.4807 | 1.0000 |
| 200 ms | latency-aware blend | LeRobot aligned merge | -0.18 | 13 | 4 | 50 | 0.0490 | 0.7847 |
| 200 ms | receding horizon | LeRobot aligned merge | -0.10 | 12 | 7 | 50 | 0.3593 | 1.0000 |
| 300 ms | latency-aware blend | LeRobot aligned merge | -0.16 | 15 | 7 | 50 | 0.1338 | 1.0000 |
| 300 ms | receding horizon | LeRobot aligned merge | -0.16 | 14 | 6 | 50 | 0.1153 | 1.0000 |
| 400 ms | latency-aware blend | LeRobot aligned merge | -0.04 | 11 | 9 | 50 | 0.8238 | 1.0000 |
| 400 ms | receding horizon | LeRobot aligned merge | -0.20 | 18 | 8 | 50 | 0.0755 | 1.0000 |
| 500 ms | latency-aware blend | LeRobot aligned merge | -0.12 | 12 | 6 | 50 | 0.2379 | 1.0000 |
| 500 ms | receding horizon | LeRobot aligned merge | -0.12 | 15 | 9 | 50 | 0.3075 | 1.0000 |
| 600 ms | latency-aware blend | LeRobot aligned merge | -0.04 | 9 | 7 | 50 | 0.8036 | 1.0000 |
| 600 ms | receding horizon | LeRobot aligned merge | -0.04 | 9 | 7 | 50 | 0.8036 | 1.0000 |
| 700 ms | latency-aware blend | LeRobot aligned merge | +0.00 | 0 | 0 | 50 | 1.0000 | 1.0000 |
| 700 ms | receding horizon | LeRobot aligned merge | +0.00 | 0 | 0 | 50 | 1.0000 | 1.0000 |

## L_max

Largest tested latency where a non-increasing fit of success stays at or above the threshold; 95% bootstrap intervals (2000 resamples). Primary: **tau_rel** (tau = 0.80; tau_rel = 0.90 x the strategy's own 0 ms success).

| strategy | L_max (primary) | 95% interval | L_max (other) | 95% interval |
|---|---|---|---|---|
| open loop | 0 ms (tau_rel 0.63) | [0, 300] | below tau at 0 ms (tau 0.80) | [below, 0] |
| receding horizon | 400 ms (tau_rel 0.59) | [0, 500] | below tau at 0 ms (tau 0.80) | [below, 0] |
| temporal ensemble | 300 ms (tau_rel 0.52) | [0, 600] | below tau at 0 ms (tau 0.80) | [below, below] |
| latency-aware blend | 500 ms (tau_rel 0.47) | [300, 700] | below tau at 0 ms (tau 0.80) | [below, below] |
| LeRobot aligned merge | 100 ms (tau_rel 0.56) | [0, 500] | below tau at 0 ms (tau 0.80) | [below, below] |
