# ACT on ALOHA: stitching strategy vs inference latency, n = 70-120 per point

Mean over seeds; +- is a 95% interval.

## Task success

| strategy | 0 ms | 200 ms | 500 ms |
|---|---|---|---|
| open loop | 0.817 ± 0.070 | 0.725 ± 0.080 | 0.575 ± 0.089 |
| receding horizon | 0.658 ± 0.085 | 0.629 ± 0.114 | 0.108 ± 0.056 |
| temporal ensemble | 0.767 ± 0.076 | 0.800 ± 0.094 | 0.742 ± 0.079 |
| latency-aware blend | 0.758 ± 0.077 | 0.857 ± 0.083 | 0.758 ± 0.077 |

## Smoothness

| strategy | 0 ms | 200 ms | 500 ms |
|---|---|---|---|
| open loop | 7497 ± 476.495 | 9698 ± 613.956 | 15732 ± 757.117 |
| receding horizon | 9243 ± 599.000 | 15198 ± 1106.495 | 34373 ± 2393.185 |
| temporal ensemble | 4816 ± 371.632 | 5842 ± 533.305 | 8092 ± 643.244 |
| latency-aware blend | 4283 ± 137.463 | 4633 ± 148.985 | 5291 ± 174.043 |

## Seam discontinuity

| strategy | 0 ms | 200 ms | 500 ms |
|---|---|---|---|
| open loop | 0.133 ± 0.015 | 0.243 ± 0.020 | 0.486 ± 0.025 |
| receding horizon | 0.100 ± 0.006 | 0.160 ± 0.011 | 0.470 ± 0.034 |
| temporal ensemble | 0.050 ± 0.005 | 0.048 ± 0.005 | 0.094 ± 0.010 |
| latency-aware blend | 0.015 ± 0.001 | 0.019 ± 0.001 | 0.017 ± 0.001 |
