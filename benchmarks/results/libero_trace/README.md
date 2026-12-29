# SmolVLA on LIBERO under measured latency

The four `libero/v1` baselines (open loop, receding horizon, temporal ensemble, latency-aware blend;
k = 10, blend window 10) on seeds 200-249, with each request's latency replayed from a measured
trace instead of a constant: `trace:builtin=smolvla-libero-t4,mode=sequential`, 200 SmolVLA
inference times on a Kaggle Tesla T4 (mean 542 ms, 511-635 ms). Each episode starts the trace at a
point set by its seed, so every strategy sees the same latencies. Rows are labelled
`latency_ms = 542`, the trace mean; `realized_latency_ms` is what each episode actually got.

Each file is one process: one strategy and five consecutive seeds, named
`libero_trace_<strategy>_s<first seed>.csv`, with its configuration and machine in the `.meta.json`
beside it.

The analysis was fixed before these episodes were run: each strategy against receding horizon,
exact McNemar on paired seeds, Holm-corrected over the three tests. Reproduce it with:

```bash
python scripts/analyze_libero_trace.py benchmarks/results/libero_trace
```

| strategy | success | 95% interval |
|---|---|---|
| receding horizon | 32/50 | [0.50, 0.76] |
| open loop | 12/50 | [0.14, 0.37] |
| temporal ensemble | 34/50 | [0.54, 0.79] |
| latency-aware blend | 33/50 | [0.52, 0.78] |

No strategy beats receding horizon; open loop is worse (corrected p = 0.0001). Details:
[docs/benchmarks.md](../../../docs/benchmarks.md#measured-latency).

These rows carry a latency model, so the `libero/v1` protocol (constant latency) does not accept
them; that is why they live outside `benchmarks/results/libero`. The version field in the
`.meta.json` files reads `0.3.0` because the runs used the development tree before the 0.4.0
version number was set.
