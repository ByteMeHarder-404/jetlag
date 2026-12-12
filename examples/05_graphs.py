"""Every graph jetlag draws, from a benchmark run, your own runs and a latency trace.

    pip install "jetlag[plot]"
    python examples/05_graphs.py

Writes PNGs to ``jetlag_example_out/graphs/``. The same graphs from the command
line, on any results directory:

    jetlag plot tolerance jetlag_example_out/graphs/bench
    jetlag plot tradeoff  jetlag_example_out/graphs/bench --latency-ms 500
    jetlag plot compare   my_runs.csv --across inflight --latency-ms 400
    jetlag plot latency   trace.csv
"""

from __future__ import annotations

import os
from pathlib import Path

from jetlag import Executor, RecedingHorizon, TemporalEnsemble, bench, plot
from jetlag.latency import LognormalLatency
from jetlag.measure import measure
from jetlag.metrics import summarize
from jetlag.presets import preset
from jetlag.results import Episode
from jetlag.sim import rollout_env

QUICK = bool(os.environ.get("JETLAG_EXAMPLES_QUICK"))
OUT = Path("jetlag_example_out") / "graphs"


def my_runs() -> list[Episode]:
    """Your own experiment, recorded as Episodes so the graphs can read it."""
    built = preset("mock", horizon=40, verbose=False)
    strategies = {"receding_horizon": lambda: RecedingHorizon(k=10),
                  "temporal_ensemble": lambda: TemporalEnsemble(k=10, m=0.1)}
    episodes = []
    for name, make in strategies.items():
        for inflight in ("wait", "supersede", "cancel"):
            for seed in range(4 if QUICK else 30):
                executor = Executor(built.backend_for(seed), make(), inflight=inflight,
                                    latency_ms=LognormalLatency(400, cv=0.5, seed=seed))
                result = rollout_env(executor, built.env, seed=seed)
                m = summarize(result.log)
                episodes.append(Episode(
                    backend="mock", strategy=name, latency_ms=400.0, seed=seed,
                    success=bool(result.success), k=10, latency_cv=0.5, inflight=inflight,
                    jerk=m.jerk, mean_boundary_jump=m.mean_boundary_jump,
                    n_stalls=m.n_stalls, n_wasted=m.n_wasted))
    return episodes


def main() -> None:
    try:
        import matplotlib  # noqa: F401
    except ImportError:
        print('the graphs need matplotlib: pip install "jetlag[plot]"')
        return
    # 1-2. A benchmark run: success against latency, and the smoothness trade-off.
    seeds = range(3) if QUICK else None
    run_dir = bench.run("mock/v1", OUT / "bench", seeds=seeds, progress=None)
    plot.tolerance(run_dir, OUT / "tolerance.png", title="mock/v1: success against latency")
    plot.tradeoff(run_dir, OUT / "tradeoff.png", latency_ms=500)
    plot.tolerance(run_dir, OUT / "jerk.png", metric="jerk")

    # 3. Your own runs: wait, supersede and cancel side by side for each strategy.
    plot.compare(my_runs(), OUT / "inflight.png", across="inflight",
                 title="Lognormal latency, mean 400 ms: which in-flight policy?")

    # 4. A latency trace: distribution, correlation, and the specs to simulate it.
    built = preset("mock", verbose=False)
    m = measure(built.backend_for(0), env=built.env, n=30 if QUICK else 200, warmup=5,
                label="mock policy")
    plot.latency(m, OUT / "latency.png")

    for png in sorted(OUT.glob("*.png")):
        print(png)


if __name__ == "__main__":
    main()
