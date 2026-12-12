"""Run your own policy under inference latency and compare execution strategies.

    python examples/01_your_policy.py

Replace ``MyPolicy.predict`` with your network and ``MockAlohaEnv`` with your
simulator (anything with ``reset``, ``step`` and ``success``; see
``jetlag.sim.ChunkEnv``). Runs in seconds on a CPU.

On this toy task every strategy succeeds; they differ in smoothness (jerk) and in
how long the robot waits with nothing to execute (stall ticks). On real policies
the success rates separate too: see the benchmarks in the README.
"""

from __future__ import annotations

import os

import numpy as np

from jetlag import (
    Backend,
    Executor,
    LatencyAwareBlend,
    Observation,
    OpenLoop,
    RecedingHorizon,
    TemporalEnsemble,
)
from jetlag.latency import AR1Lognormal
from jetlag.metrics import summarize
from jetlag.sim import MockAlohaEnv, rollout_env

EPISODES = 3 if os.environ.get("JETLAG_EXAMPLES_QUICK") else 20


class MyPolicy(Backend):
    """A stand-in for your network: a 50-step chunk from the current state toward a goal.

    Like a sampled policy (diffusion, flow), each call lands somewhere slightly
    different, so consecutive chunks disagree and the strategies differ in how
    they join them.
    """

    horizon, action_dim, rate_hz = 50, 14, 50.0

    def __init__(self, goal: np.ndarray, seed: int = 0):
        self.goal = np.asarray(goal, dtype=float)
        self.rng = np.random.default_rng(seed)

    def predict(self, obs: Observation) -> np.ndarray:  # your network goes here
        state = np.asarray(obs.state, dtype=float)
        aim = self.goal + self.rng.normal(0.0, 0.08, size=self.action_dim)
        ramp = np.minimum(np.arange(1, self.horizon + 1) / 25, 1.0)[:, None]
        return self._check(state + ramp * (aim - state))


STRATEGIES = {
    "open loop": lambda: OpenLoop(),
    "receding horizon": lambda: RecedingHorizon(k=10),
    "temporal ensemble": lambda: TemporalEnsemble(k=10),
    "latency-aware blend": lambda: LatencyAwareBlend(k=10, window=10),
}


def main() -> None:
    env = MockAlohaEnv(max_steps=300)
    print(f"{'strategy':<22} {'success':>8} {'jerk':>9} {'stall ticks':>12} {'action age':>11}")
    for name, make in STRATEGIES.items():
        wins, jerks, stalls, ages = [], [], [], []
        for seed in range(EPISODES):
            policy = MyPolicy(MockAlohaEnv.target_for(seed, env.action_dim), seed=seed)
            # 300 ms on average, slow requests come in runs (rho = 0.8). The same seed
            # gives every strategy the same latencies: the comparison is paired.
            latency = AR1Lognormal(mean_ms=300, cv=0.5, rho=0.8, seed=seed)
            executor = Executor(policy, make(), latency_ms=latency)
            result = rollout_env(executor, env, seed=seed)
            m = summarize(result.log)
            wins.append(result.success)
            jerks.append(m.jerk)
            stalls.append(m.n_stalls)
            ages.append(m.mean_action_age_ms)
        print(f"{name:<22} {np.mean(wins):>8.2f} {np.mean(jerks):>9.3g} "
              f"{np.mean(stalls):>12.1f} {np.nanmean(ages):>9.0f} ms")


if __name__ == "__main__":
    main()
