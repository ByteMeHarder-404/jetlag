"""Wrap any simulator that has reset and step, and run the strategies on it.

    python examples/06_your_simulator.py

The toy below is a point that has to reach x = 1. Replace ``Toy`` with a
Gymnasium environment (pass its id, or the env object) and ``observe`` with
the mapping from that env's observation to a state and, if you have one, a
camera frame. No MuJoCo, no GPU.
"""

from __future__ import annotations

import numpy as np

from jetlag import Backend, Executor, LatencyAwareBlend, Observation, RecedingHorizon
from jetlag.sim import GymnasiumEnv, rollout_env


class _Space:
    shape = (2,)


class Toy:
    """A 2-D point. Action is a velocity; success is reaching x >= 1."""

    action_space = _Space()

    def __init__(self):
        self.pos = np.zeros(2)

    def reset(self, seed=None):
        self.pos = np.zeros(2)
        return {"pos": self.pos.copy()}, {}

    def step(self, action):
        target = np.asarray(action, dtype=float).ravel()
        self.pos = self.pos + 0.3 * (target - self.pos)
        info = {"is_success": bool(self.pos[0] >= 1.0)}
        return {"pos": self.pos.copy()}, 0.0, info["is_success"], False, info


def observe(raw):
    return {"state": np.asarray(raw["pos"], dtype=float)}


class GoRight(Backend):
    """Stand-in policy: every chunk is the target point (1, 0)."""

    horizon, action_dim, rate_hz = 20, 2, 20.0

    def predict(self, obs: Observation) -> np.ndarray:
        return np.tile([1.0, 0.0], (self.horizon, 1))


def main() -> None:
    env = GymnasiumEnv(Toy(), rate_hz=20, observe=observe, max_steps=40)
    backend = GoRight()

    for name, strategy in (
        ("receding horizon", RecedingHorizon(k=5)),
        ("latency-aware blend", LatencyAwareBlend(k=5, window=5)),
    ):
        result = rollout_env(
            Executor(backend, strategy, latency_ms=100, rate_hz=env.rate_hz), env, seed=0,
        )
        print(f"{name:<22} success={result.success}  ticks={result.n_ticks}")
    env.close()


if __name__ == "__main__":
    main()
