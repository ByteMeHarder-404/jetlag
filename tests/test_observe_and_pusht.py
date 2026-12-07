"""The per-tick observe hook, and the Push-T environment wrapper."""

from __future__ import annotations

import numpy as np
import pytest

from jetlag import Executor, RecedingHorizon
from jetlag.backends.adapters import RebaseToState
from jetlag.backends.base import Backend
from jetlag.types import Observation


class HistoryBackend(Backend):
    """Records every tick it is shown and every tick it is asked to predict."""

    horizon, action_dim, rate_hz = 6, 2, 10.0

    def __init__(self):
        self.seen: list[int] = []
        self.asked: list[int] = []

    def observe(self, obs):
        self.seen.append(obs.tick)

    def predict(self, obs):
        self.asked.append(obs.tick)
        return self._check(np.full((self.horizon, self.action_dim), float(obs.tick)))


def run(backend, ticks=20, latency=2, k=4):
    ex = Executor(backend, RecedingHorizon(k=k), latency=latency)
    for t in range(ticks):
        ex.step(Observation(tick=t, state=np.zeros(2)))
    return ex


def test_executor_shows_every_tick_before_predicting():
    b = HistoryBackend()
    run(b)
    assert b.seen == list(range(20))
    # Requests are a strict subset of ticks, and each was observed first.
    assert set(b.asked) < set(b.seen)
    assert b.asked[0] == 0


def test_default_observe_is_a_no_op():
    class Plain(Backend):
        horizon, action_dim = 4, 2

        def predict(self, obs):
            return np.zeros((4, 2))

    run(Plain(), ticks=5)  # must not raise


def test_wrappers_forward_observe():
    inner = HistoryBackend()
    run(RebaseToState(inner, rebase_rotation=False), ticks=7)
    assert inner.seen == list(range(7))


# --------------------------------------------------------------------------- Push-T

gym_pusht = pytest.importorskip("gym_pusht")


def test_pusht_env_shapes_and_rate():
    from jetlag.sim import PushTEnv

    env = PushTEnv()
    obs = env.reset(seed=3)
    assert env.rate_hz == 10.0 and env.action_dim == 2 and env.max_steps == 300
    assert obs.tick == 0 and obs.state.shape == (2,) and obs.image.shape == (96, 96, 3)
    obs, done, info = env.step(np.array([256.0, 256.0]))
    assert obs.tick == 1 and not done and "coverage" in info
    env.close()


def test_pusht_reset_is_deterministic_by_seed():
    from jetlag.sim import PushTEnv

    env = PushTEnv()
    a = env.reset(seed=11)
    b = env.reset(seed=11)
    c = env.reset(seed=12)
    assert np.array_equal(a.state, b.state) and np.array_equal(a.image, b.image)
    assert not np.array_equal(a.image, c.image)
    env.close()


def test_pusht_episode_ends_at_limit_without_success():
    from jetlag.sim import PushTEnv

    env = PushTEnv(max_steps=12)
    env.reset(seed=0)
    done, n = False, 0
    while not done:
        _, done, _ = env.step(np.array([10.0, 10.0]))  # a corner, far from the block
        n += 1
    assert n == 12 and not env.success
    env.close()


def test_diffusion_encode_is_safe_across_episode_threads():
    """LeRobot's processor steps keep per-call state on ``self``; batched runs
    encode from many threads. Unguarded, one episode can receive another's
    observation (the 2026-12-07 Push-T bug). A processor that is racy on
    purpose must still give every thread its own input back."""
    import threading
    import time

    torch = pytest.importorskip("torch")
    from jetlag.backends.lerobot_diffusion import LeRobotDiffusionBackend

    class RacyPre:
        def __call__(self, batch):
            self.current = batch  # state on self, like LeRobot's steps
            time.sleep(0.001)
            return {k: v.unsqueeze(0) for k, v in self.current.items()}

    b = object.__new__(LeRobotDiffusionBackend)
    b.torch, b.pre, b._pre_lock = torch, RacyPre(), threading.Lock()
    b.image_key, b.state_key = "observation.image", "observation.state"
    b.image_features = ["observation.image"]

    out = {}

    def worker(i):
        obs = Observation(tick=0, state=np.array([float(i), 0.0]),
                          image=np.full((4, 4, 3), i, dtype=np.uint8))
        out[i] = [float(b._encode(obs)["observation.state"][0, 0]) for _ in range(20)]

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert all(v == [float(i)] * 20 for i, v in out.items())
