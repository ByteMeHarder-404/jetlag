"""Batched episodes must give exactly what the same episodes give one at a time."""

from __future__ import annotations

import numpy as np
import pytest

from jetlag import EuclideanSpace, Executor, LatencyAwareBlend, RecedingHorizon
from jetlag.backends.base import Backend
from jetlag.sim import MockAlohaEnv, rollout_env
from jetlag.sim.batch import BatchCoordinator


class Shared:
    """A 'network' shared by episodes, with per-episode state and random noise."""

    horizon, action_dim, rate_hz = 12, 14, 50.0

    def __init__(self):
        self.batch_sizes = []

    def episode(self, seed):
        return Episode(self, seed)

    def predict_batch(self, episodes):
        self.batch_sizes.append(len(episodes))
        return [ep.chunk() for ep in episodes]


class Episode(Backend):
    def __init__(self, parent, seed):
        self.parent, self.seed = parent, seed
        self.horizon, self.action_dim, self.rate_hz = (
            parent.horizon, parent.action_dim, parent.rate_hz)
        self.reset()

    def reset(self):
        self.rng = np.random.default_rng(self.seed)
        self.last = None
        self.target = MockAlohaEnv.target_for(self.seed, self.action_dim)

    def observe(self, obs):
        self.last = obs

    def chunk(self):
        # Depends on this episode's history and its own random stream only.
        start = self.last.state
        steps = np.linspace(0, 1, self.horizon)[:, None]
        path = start + steps * (self.target - start)
        return path + self.rng.normal(0, 0.05, path.shape)

    def predict(self, obs):
        self.observe(obs)
        return self.parent.predict_batch([self])[0]


def episode(backend, strategy, seed, latency, max_steps):
    env = MockAlohaEnv(max_steps=max_steps)
    ex = Executor(backend, strategy, latency=latency, space=EuclideanSpace())
    r = rollout_env(ex, env, seed=seed)
    return r.success, ex.log.actions


@pytest.mark.parametrize("make_strategy", [
    lambda: RecedingHorizon(k=6),
    lambda: RecedingHorizon(k=6, request_delay=(0, 4), seed=3),
    lambda: LatencyAwareBlend(k=6, window=6),
])
def test_batched_equals_serial(make_strategy):
    seeds = range(8)
    serial_net = Shared()
    serial = [episode(serial_net.episode(s), make_strategy(), s, 3, 60) for s in seeds]

    net = Shared()
    coord = BatchCoordinator(net.predict_batch)
    jobs = [lambda s=s: episode(coord.wrap(net.episode(s)), make_strategy(), s, 3, 60)
            for s in seeds]
    batched = coord.run(jobs)

    for (s_ok, s_act), (b_ok, b_act) in zip(serial, batched, strict=True):
        assert s_ok == b_ok
        assert np.array_equal(s_act, b_act)
    assert max(coord.batch_sizes) == len(seeds)  # they really were batched
    assert sum(coord.batch_sizes) == sum(serial_net.batch_sizes)  # same number of calls


def test_episodes_of_different_length_do_not_deadlock():
    net = Shared()
    coord = BatchCoordinator(net.predict_batch)
    jobs = [lambda s=s, n=n: episode(coord.wrap(net.episode(s)), RecedingHorizon(k=5), s, 2, n)
            for s, n in zip(range(5), (10, 25, 40, 7, 33), strict=True)]
    out = coord.run(jobs)
    assert [len(a) for _, a in out] == [10, 25, 40, 7, 33]
    assert coord.batch_sizes[0] == 5 and coord.batch_sizes[-1] == 1


def test_a_failing_policy_raises_instead_of_hanging():
    def broken(episodes):
        raise RuntimeError("boom")

    net = Shared()
    coord = BatchCoordinator(broken)
    jobs = [lambda s=s: episode(coord.wrap(net.episode(s)), RecedingHorizon(k=5), s, 2, 20)
            for s in range(3)]
    with pytest.raises(RuntimeError):
        coord.run(jobs)
