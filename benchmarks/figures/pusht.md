# Push-T: Diffusion Policy under latency

Tests and thresholds fixed before data collection. `lerobot/diffusion_pusht` @ `046fc281`, 10 Hz (1 tick = 100 ms), chunk 15, k = 8.

## Validation

Receding horizon k = 8 at 0 ms (LeRobot's protocol), seeds 0-99: **60/100 = 0.60 [0.50, 0.69]** against the published 0.654. Passes.

## Success by latency (n = 50 each, seeds 200-249)

| strategy | 0 ms | 100 ms | 200 ms | 300 ms | 400 ms | 500 ms | 600 ms | 700 ms |
|---|---|---|---|---|---|---|---|---|
| open loop | 0.70 | 0.46 | 0.52 | 0.52 | 0.44 | 0.52 | 0.48 | 0.40 |
| receding horizon | 0.66 | 0.74 | 0.60 | 0.68 | 0.68 | 0.58 | 0.40 | 0.34 |
| temporal ensemble | 0.58 | 0.58 | 0.50 | 0.62 | 0.44 | 0.44 | 0.44 | 0.34 |
| latency-aware blend | 0.52 | 0.62 | 0.68 | 0.68 | 0.52 | 0.58 | 0.40 | 0.34 |
| LeRobot aligned merge | 0.62 | 0.66 | 0.50 | 0.52 | 0.48 | 0.46 | 0.36 | 0.34 |

Mean jerk and seam (pixel units), not tested:

| strategy | 0 ms | 100 ms | 200 ms | 300 ms | 400 ms | 500 ms | 600 ms | 700 ms |
|---|---|---|---|---|---|---|---|---|
| open loop | 8476 / 7.98 | 12529 / 14.95 | 18257 / 22.47 | 22260 / 29.87 | 27492 / 38.03 | 31390 / 43.06 | 37497 / 52.04 | 40223 / 55.89 |
| receding horizon | 8487 / 6.45 | 11794 / 10.66 | 16796 / 14.33 | 20560 / 17.89 | 23540 / 20.18 | 28362 / 24.14 | 38071 / 33.72 | 41579 / 37.45 |
| temporal ensemble | 17744 / 15.14 | 17864 / 7.44 | 20615 / 9.94 | 21076 / 11.43 | 23105 / 13.53 | 27116 / 15.71 | 18639 / 18.40 | 41579 / 37.45 |
| latency-aware blend | 6294 / 3.18 | 6583 / 3.44 | 6960 / 3.74 | 7826 / 4.74 | 10479 / 7.14 | 15220 / 13.74 | 38071 / 33.72 | 41579 / 37.45 |
| LeRobot aligned merge | 19588 / 16.13 | 18787 / 7.33 | 20432 / 9.36 | 21897 / 11.53 | 22122 / 12.53 | 26874 / 14.54 | 19631 / 18.72 | 41579 / 37.45 |

## Primary family: pairwise, exact McNemar, Holm over 18

| latency | A | B | B - A | A only | B only | p | p (Holm) |
|---|---|---|---|---|---|---|---|
| 0 ms | open loop | receding horizon | -0.04 | 10 | 8 | 0.8145 | 1.0000 |
| 0 ms | open loop | temporal ensemble | -0.12 | 13 | 7 | 0.2632 | 1.0000 |
| 0 ms | open loop | latency-aware blend | -0.18 | 16 | 7 | 0.0931 | 1.0000 |
| 0 ms | receding horizon | temporal ensemble | -0.08 | 15 | 11 | 0.5572 | 1.0000 |
| 0 ms | receding horizon | latency-aware blend | -0.14 | 16 | 9 | 0.2295 | 1.0000 |
| 0 ms | temporal ensemble | latency-aware blend | -0.06 | 12 | 9 | 0.6636 | 1.0000 |
| 200 ms | open loop | receding horizon | +0.08 | 12 | 16 | 0.5716 | 1.0000 |
| 200 ms | open loop | temporal ensemble | -0.02 | 11 | 10 | 1.0000 | 1.0000 |
| 200 ms | open loop | latency-aware blend | +0.16 | 7 | 15 | 0.1338 | 1.0000 |
| 200 ms | receding horizon | temporal ensemble | -0.10 | 14 | 9 | 0.4049 | 1.0000 |
| 200 ms | receding horizon | latency-aware blend | +0.08 | 6 | 10 | 0.4545 | 1.0000 |
| 200 ms | temporal ensemble | latency-aware blend | +0.18 | 5 | 14 | 0.0636 | 1.0000 |
| 500 ms | open loop | receding horizon | +0.06 | 10 | 13 | 0.6776 | 1.0000 |
| 500 ms | open loop | temporal ensemble | -0.08 | 14 | 10 | 0.5413 | 1.0000 |
| 500 ms | open loop | latency-aware blend | +0.06 | 12 | 15 | 0.7011 | 1.0000 |
| 500 ms | receding horizon | temporal ensemble | -0.14 | 14 | 7 | 0.1892 | 1.0000 |
| 500 ms | receding horizon | latency-aware blend | +0.00 | 10 | 10 | 1.0000 | 1.0000 |
| 500 ms | temporal ensemble | latency-aware blend | +0.14 | 10 | 17 | 0.2478 | 1.0000 |

## Secondary family: LeRobot's merge, Holm over 16

| latency | against | LeRobot - other | other only | LeRobot only | p | p (Holm) |
|---|---|---|---|---|---|---|
| 0 ms | latency-aware blend | +0.10 | 8 | 13 | 0.3833 | 1.0000 |
| 0 ms | receding horizon | -0.04 | 12 | 10 | 0.8318 | 1.0000 |
| 100 ms | latency-aware blend | +0.04 | 7 | 9 | 0.8036 | 1.0000 |
| 100 ms | receding horizon | -0.08 | 11 | 7 | 0.4807 | 1.0000 |
| 200 ms | latency-aware blend | -0.18 | 13 | 4 | 0.0490 | 0.7847 |
| 200 ms | receding horizon | -0.10 | 12 | 7 | 0.3593 | 1.0000 |
| 300 ms | latency-aware blend | -0.16 | 15 | 7 | 0.1338 | 1.0000 |
| 300 ms | receding horizon | -0.16 | 14 | 6 | 0.1153 | 1.0000 |
| 400 ms | latency-aware blend | -0.04 | 11 | 9 | 0.8238 | 1.0000 |
| 400 ms | receding horizon | -0.20 | 18 | 8 | 0.0755 | 1.0000 |
| 500 ms | latency-aware blend | -0.12 | 12 | 6 | 0.2379 | 1.0000 |
| 500 ms | receding horizon | -0.12 | 15 | 9 | 0.3075 | 1.0000 |
| 600 ms | latency-aware blend | -0.04 | 9 | 7 | 0.8036 | 1.0000 |
| 600 ms | receding horizon | -0.04 | 9 | 7 | 0.8036 | 1.0000 |
| 700 ms | latency-aware blend | +0.00 | 0 | 0 | 1.0000 | 1.0000 |
| 700 ms | receding horizon | +0.00 | 0 | 0 | 1.0000 | 1.0000 |

## L_max

tau_rel = 0.9 x own 0 ms success is primary; tau = 0.80 is above the checkpoint's published 0.654 and reported only for completeness.

| strategy | L_max (tau_rel) | 95% interval | L_max (0.80) |
|---|---|---|---|
| open loop | 0 ms (tau_rel 0.63) | [0, 300] | below tau at 0 ms |
| receding horizon | 400 ms (tau_rel 0.59) | [0, 500] | below tau at 0 ms |
| temporal ensemble | 300 ms (tau_rel 0.52) | [0, 600] | below tau at 0 ms |
| latency-aware blend | 500 ms (tau_rel 0.47) | [300, 700] | below tau at 0 ms |
| LeRobot aligned merge | 100 ms (tau_rel 0.56) | [0, 500] | below tau at 0 ms |
