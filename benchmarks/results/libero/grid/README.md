# `libero/v1` baseline episodes

The four baselines of `libero/v1` (open loop, receding horizon, temporal ensemble, latency-aware
blend; k = 10, blend window 10) at a constant 0, 200 and 500 ms, on seeds 200-249. Seed `s` is
LIBERO-Spatial task `s % 10` and initial state `s // 10`, so every strategy and latency sees the same
50 episodes.

Each file is one process: one strategy, one latency and five consecutive seeds, named
`libero_v1_<strategy>_<latency>ms_s<first seed>.csv`. The `.meta.json` beside it records the
command's configuration and the machine. Every run used a Kaggle Tesla T4, LeRobot 0.7.1 and
`lerobot/smolvla_libero` @ `1611e7bf`.

Regenerate the analysis (with the validation run in `../validation`):

```bash
jetlag report benchmarks/results/libero --protocol libero/v1
python benchmarks/libero_analysis.py   # the same, plus benchmarks/figures/libero*.png
```

To compare your own method, run only it (`jetlag bench run libero/v1 --baselines ...`) and pass
its results folder to `jetlag report` together with `benchmarks/results/libero`.

The version field in the `.meta.json` files reads `0.3.0` because the runs used the development
tree before the 0.4.0 version number was set.
