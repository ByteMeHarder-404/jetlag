# Latency tolerance

tau = 0.80 absolute; tau_rel = 0.90 x the strategy's own success at 0 ms, fixed before data collection.

## L_max

| strategy | L_max (tau 0.80) | 95% interval | conservative | L_max (tau_rel) | 95% interval | conservative |
|---|---|---|---|---|---|---|
| open loop | 100 ms | [below, 200] | below tau at 0 ms | 200 ms (tau_rel 0.72) | [0, 400] | below tau at 0 ms |
| receding horizon | below tau at 0 ms | [below, 0] | below tau at 0 ms | 200 ms (tau_rel 0.59) | [0, 300] | below tau at 0 ms |
| temporal ensemble | below tau at 0 ms | [below, 300] | below tau at 0 ms | 600 ms (tau_rel 0.67) | [0, 600] | below tau at 0 ms |
| latency-aware blend | 300 ms | [below, 500] | below tau at 0 ms | 500 ms (tau_rel 0.72) | [100, 900] | below tau at 0 ms |

## Success by latency

Observed success [Wilson 95%], and the isotonic fit used for L_max.

| strategy | 0 ms | 100 ms | 200 ms | 300 ms | 400 ms | 500 ms | 600 ms | 700 ms | 800 ms | 900 ms | 1000 ms |
|---|---|---|---|---|---|---|---|---|---|---|---|
| open loop | 0.80 [0.67, 0.89] fit 0.81 | 0.82 [0.69, 0.90] fit 0.81 | 0.74 [0.60, 0.84] fit 0.74 | 0.64 [0.50, 0.76] fit 0.64 | 0.60 [0.46, 0.72] fit 0.60 | 0.56 [0.42, 0.69] fit 0.56 | 0.44 [0.31, 0.58] fit 0.44 | 0.36 [0.24, 0.50] fit 0.36 | 0.24 [0.14, 0.37] fit 0.24 | 0.10 [0.04, 0.21] fit 0.13 | 0.16 [0.08, 0.29] fit 0.13 |
| receding horizon | 0.66 [0.52, 0.78] fit 0.68 | 0.70 [0.56, 0.81] fit 0.68 | 0.62 [0.48, 0.74] fit 0.62 | 0.56 [0.42, 0.69] fit 0.56 | 0.14 [0.07, 0.26] fit 0.22 | 0.10 [0.04, 0.21] fit 0.22 | 0.30 [0.19, 0.44] fit 0.22 | 0.22 [0.13, 0.35] fit 0.22 | 0.18 [0.10, 0.31] fit 0.22 | 0.34 [0.22, 0.48] fit 0.22 | 0.28 [0.17, 0.42] fit 0.22 |
| temporal ensemble | 0.74 [0.60, 0.84] fit 0.76 | 0.76 [0.63, 0.86] fit 0.76 | 0.78 [0.65, 0.87] fit 0.76 | 0.74 [0.60, 0.84] fit 0.74 | 0.70 [0.56, 0.81] fit 0.72 | 0.72 [0.58, 0.83] fit 0.72 | 0.74 [0.60, 0.84] fit 0.72 | 0.44 [0.31, 0.58] fit 0.46 | 0.44 [0.31, 0.58] fit 0.46 | 0.50 [0.37, 0.63] fit 0.46 | 0.30 [0.19, 0.44] fit 0.30 |
| latency-aware blend | 0.80 [0.67, 0.89] fit 0.82 | 0.84 [0.71, 0.92] fit 0.82 | 0.82 [0.69, 0.90] fit 0.82 | 0.80 [0.67, 0.89] fit 0.80 | 0.74 [0.60, 0.84] fit 0.76 | 0.78 [0.65, 0.87] fit 0.76 | 0.68 [0.54, 0.79] fit 0.68 | 0.60 [0.46, 0.72] fit 0.63 | 0.62 [0.48, 0.74] fit 0.63 | 0.66 [0.52, 0.78] fit 0.63 | 0.34 [0.22, 0.48] fit 0.34 |

## Jitter against constant latency, same seeds

Exact McNemar on paired outcomes; p Holm-corrected across all rows.

| strategy | mean | cv | n | constant | jittered | lost | gained | p | p (Holm) |
|---|---|---|---|---|---|---|---|---|---|
| open loop | 200 ms | 0.5 | 50 | 0.74 | 0.68 | 3 | 0 | 0.2500 | 1.0000 |
| open loop | 500 ms | 0.5 | 50 | 0.56 | 0.46 | 7 | 2 | 0.1797 | 1.0000 |
| receding horizon | 200 ms | 0.5 | 50 | 0.62 | 0.66 | 3 | 5 | 0.7266 | 1.0000 |
| receding horizon | 500 ms | 0.5 | 50 | 0.10 | 0.50 | 4 | 24 | 0.0002 | 0.0027 |
| temporal ensemble | 200 ms | 0.5 | 50 | 0.78 | 0.72 | 3 | 0 | 0.2500 | 1.0000 |
| temporal ensemble | 500 ms | 0.5 | 50 | 0.72 | 0.64 | 6 | 2 | 0.2891 | 1.0000 |
| latency-aware blend | 200 ms | 0.5 | 50 | 0.82 | 0.88 | 2 | 5 | 0.4531 | 1.0000 |
| latency-aware blend | 500 ms | 0.5 | 50 | 0.78 | 0.70 | 10 | 6 | 0.4545 | 1.0000 |
| open loop | 200 ms | 1 | 50 | 0.74 | 0.64 | 5 | 0 | 0.0625 | 0.8125 |
| open loop | 500 ms | 1 | 50 | 0.56 | 0.50 | 6 | 3 | 0.5078 | 1.0000 |
| receding horizon | 200 ms | 1 | 50 | 0.62 | 0.66 | 6 | 8 | 0.7905 | 1.0000 |
| receding horizon | 500 ms | 1 | 50 | 0.10 | 0.54 | 4 | 26 | 0.0001 | 0.0010 |
| temporal ensemble | 200 ms | 1 | 50 | 0.78 | 0.74 | 3 | 1 | 0.6250 | 1.0000 |
| temporal ensemble | 500 ms | 1 | 50 | 0.72 | 0.60 | 9 | 3 | 0.1460 | 1.0000 |
| latency-aware blend | 200 ms | 1 | 50 | 0.82 | 0.78 | 7 | 5 | 0.7744 | 1.0000 |
| latency-aware blend | 500 ms | 1 | 50 | 0.78 | 0.56 | 15 | 4 | 0.0192 | 0.2690 |
