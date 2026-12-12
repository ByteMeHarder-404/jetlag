"""What to do when a new request is due but the last one has not arrived yet.

    python examples/04_inflight_policies.py

Compares the three in-flight policies (wait, supersede, cancel) for receding
horizon replanning every 200 ms under a jittery 400 ms latency, and draws a
timeline of one episode under each.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from jetlag import Executor, RecedingHorizon
from jetlag.latency import LognormalLatency
from jetlag.metrics import summarize
from jetlag.presets import preset
from jetlag.sim import rollout_env

EPISODES = 3 if os.environ.get("JETLAG_EXAMPLES_QUICK") else 30
OUT = Path("jetlag_example_out")
POLICIES = ("wait", "supersede", "cancel")


def run(built, policy: str, seed: int):
    executor = Executor(built.backend_for(seed), RecedingHorizon(k=10),
                        latency_ms=LognormalLatency(400, cv=0.5, seed=seed), inflight=policy)
    return rollout_env(executor, built.env, seed=seed)


def main() -> None:
    built = preset("mock", horizon=40, verbose=False)
    print(f"{'in-flight':<10} {'success':>8} {'wasted/ep':>10} {'stall ticks':>12} "
          f"{'effective latency':>18} {'action age':>11}")
    for policy in POLICIES:
        results = [run(built, policy, seed) for seed in range(EPISODES)]
        ms = [summarize(r.log) for r in results]
        print(f"{policy:<10} {np.mean([r.success for r in results]):>8.2f} "
              f"{np.mean([m.n_wasted for m in ms]):>10.1f} "
              f"{np.mean([m.n_stalls for m in ms]):>12.1f} "
              f"{np.nanmean([m.effective_latency_ms for m in ms]):>15.0f} ms "
              f"{np.nanmean([m.mean_action_age_ms for m in ms]):>8.0f} ms")
    try:
        from jetlag.plot import timeline
    except ImportError:
        return
    try:
        timeline({p: run(built, p, seed=3).log for p in POLICIES}, OUT / "timeline.png",
                 stop=160, title="Receding horizon every 200 ms, lognormal latency mean 400 ms")
        print(f"\ntimeline: {OUT / 'timeline.png'}")
    except ImportError:
        print("(install matplotlib for the timeline figure)")


if __name__ == "__main__":
    main()
