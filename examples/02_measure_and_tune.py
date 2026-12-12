"""Measure your policy's latency on this machine, then find the strategy that holds up.

    python examples/02_measure_and_tune.py

Step 1 times ``predict`` and saves a trace. Step 2 tunes for that latency, here
scaled to a 300 ms model with the same spread and correlation. Swap the preset's
policy and environment for your own (``tune(env, backend_for, ...)``).
"""

from __future__ import annotations

import os
from pathlib import Path

from jetlag.measure import measure
from jetlag.presets import preset
from jetlag.tune import tune

QUICK = bool(os.environ.get("JETLAG_EXAMPLES_QUICK"))
OUT = Path("jetlag_example_out")


def main() -> None:
    built = preset("mock", verbose=False)

    # 1. Measure. On a real policy this is the number that matters.
    m = measure(built.backend_for(0), env=built.env, n=30 if QUICK else 200, warmup=5)
    print(m.summary())
    trace = m.save(OUT / "trace.csv")
    print(f"trace saved to {trace}\n")

    # 2. Tune. The stand-in policy answers in microseconds, so keep the measured shape
    #    (spread and correlation) and move the mean to a realistic 300 ms. With your
    #    own policy, use the trace itself: target=Trace.from_file(trace).
    target = m.fit(mean_ms=300)["ar1"]
    print(f"target latency: {target}\n")
    report = tune(built.env, built.backend_for, target=target,
                  latencies_ms=[0, 200, 400, 600], episodes=4 if QUICK else 20,
                  bootstrap=100 if QUICK else 2000, inflight=("wait", "supersede"),
                  progress=None)
    print(report.to_markdown())
    report.save_csv(OUT / "tune_episodes.csv")
    try:
        report.plot(OUT / "tolerance.png")
    except ImportError:
        print("(install matplotlib for the tolerance figure)")


if __name__ == "__main__":
    main()
