# Receding horizon and LeRobot's merge, ACT on ALOHA

Tests and thresholds fixed before data collection. Seeds 200-249, n = 50 per cell, paired with the latency curve's cells.

## Does the cliff move with the replan interval k?

| k | 0 | 100 | 200 | 300 | 400 | 500 | 600 | 700 | 800 | 900 | 1000 | largest drop |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 10 | 0.08 | 0.14 | 0.28 | 0.34 | 0.38 | 0.28 | 0.36 | 0.44 | 0.34 | 0.42 | 0.48 | 700 -> 800 ms (+0.10) |
| 20 | 0.66 | 0.70 | 0.62 | 0.56 | 0.14 | 0.10 | 0.30 | 0.22 | 0.18 | 0.34 | 0.28 | 300 -> 400 ms (+0.42) |
| 30 | 0.86 | 0.74 | 0.74 | 0.68 | 0.64 | 0.62 | 0.34 | 0.20 | 0.40 | 0.30 | 0.26 | 500 -> 600 ms (+0.28) |

Step predicted by a timing lock, tested (two-proportion, Holm over the k values):

| k | predicted step | drop there | p (Holm) | largest drop is there? |
|---|---|---|---|---|
| 10 | 100 -> 200 ms | -0.14 | 0.0857 | no |
| 30 | 500 -> 600 ms | +0.28 | 0.0101 | yes |

## Does a wait before each request rescue receding horizon?

Each cell against its twin (same seeds, no wait). Exact McNemar, Holm over the receding-horizon cells; blend reported separately.

| strategy | wait | latency | twin | with wait | lost | gained | p | p (Holm) |
|---|---|---|---|---|---|---|---|---|
| receding_horizon | fixed 5 | 300 ms | 0.56 | 0.68 | 4 | 10 | 0.1796 | 0.1796 |
| receding_horizon | fixed 5 | 400 ms | 0.14 | 0.64 | 5 | 30 | 0.0000 | 0.0001 |
| receding_horizon | fixed 5 | 500 ms | 0.10 | 0.62 | 2 | 28 | 0.0000 | 0.0000 |
| receding_horizon | fixed 5 | 600 ms | 0.30 | 0.64 | 5 | 22 | 0.0015 | 0.0061 |
| receding_horizon | random 0-10 | 300 ms | 0.56 | 0.72 | 3 | 11 | 0.0574 | 0.1147 |
| receding_horizon | random 0-10 | 400 ms | 0.14 | 0.58 | 3 | 25 | 0.0000 | 0.0001 |
| receding_horizon | random 0-10 | 500 ms | 0.10 | 0.58 | 1 | 25 | 0.0000 | 0.0000 |
| receding_horizon | random 0-10 | 600 ms | 0.30 | 0.56 | 3 | 16 | 0.0044 | 0.0133 |
| latency_aware_blend | random 0-10 | 400 ms | 0.74 | 0.80 | 2 | 5 | 0.4531 | 0.9062 |
| latency_aware_blend | random 0-10 | 500 ms | 0.78 | 0.74 | 9 | 7 | 0.8036 | 0.9062 |

## LeRobot's aligned merge

Each setting against latency-aware blending and against receding horizon (LeRobot's default, blend_steps = 0) on the same seeds. Exact McNemar, Holm over all comparisons.

| setting | latency | success [95%] | jerk | seam | vs blend (Holm p) | vs receding horizon (Holm p) |
|---|---|---|---|---|---|---|
| steps 10, w 0.5 | 0 ms | 0.64 [0.50, 0.76] | 9660 | 0.051 | 0.80, p 0.6558 | 0.66, p 1.0000 |
| steps 10, w 0.5 | 200 ms | 0.78 [0.65, 0.87] | 10338 | 0.070 | 0.82, p 1.0000 | 0.62, p 0.6558 |
| steps 10, w 0.5 | 400 ms | 0.22 [0.13, 0.35] | 23731 | 0.196 | 0.74, p 0.0000 | 0.14, p 1.0000 |
| steps 10, w 0.5 | 500 ms | 0.32 [0.21, 0.46] | 21658 | 0.209 | 0.78, p 0.0000 | 0.10, p 0.0649 |
| steps 10, w 0.5 | 700 ms | 0.22 [0.13, 0.35] | 20640 | 0.226 | 0.60, p 0.0005 | 0.22, p 1.0000 |
| steps 20, w 0.25 | 0 ms | 0.70 [0.56, 0.81] | 11748 | 0.120 | 0.80, p 1.0000 | 0.66, p 1.0000 |
| steps 20, w 0.25 | 200 ms | 0.72 [0.58, 0.83] | 12840 | 0.139 | 0.82, p 1.0000 | 0.62, p 1.0000 |
| steps 20, w 0.25 | 400 ms | 0.58 [0.44, 0.71] | 17749 | 0.203 | 0.74, p 0.3867 | 0.14, p 0.0001 |
| steps 20, w 0.25 | 500 ms | 0.38 [0.26, 0.52] | 25493 | 0.111 | 0.78, p 0.0009 | 0.10, p 0.0276 |
| steps 20, w 0.25 | 700 ms | 0.26 [0.16, 0.40] | 25144 | 0.124 | 0.60, p 0.0051 | 0.22, p 1.0000 |
| steps 20, w 0.5 | 0 ms | 0.82 [0.69, 0.90] | 7624 | 0.078 | 0.80, p 1.0000 | 0.66, p 1.0000 |
| steps 20, w 0.5 | 200 ms | 0.78 [0.65, 0.87] | 9998 | 0.106 | 0.82, p 1.0000 | 0.62, p 0.8606 |
| steps 20, w 0.5 | 400 ms | 0.82 [0.69, 0.90] | 9641 | 0.103 | 0.74, p 1.0000 | 0.14, p 0.0000 |
| steps 20, w 0.5 | 500 ms | 0.42 [0.29, 0.56] | 21075 | 0.201 | 0.78, p 0.0061 | 0.10, p 0.0035 |
| steps 20, w 0.5 | 700 ms | 0.30 [0.19, 0.44] | 20541 | 0.221 | 0.60, p 0.0298 | 0.22, p 1.0000 |

In the comparison columns: the other strategy's success on the same seeds, then the Holm-corrected p.
