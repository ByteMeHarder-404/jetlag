"""Timing: the right action on the right tick, whatever the latency.

These are the tests the library exists for. With a noiseless scripted backend
every chunk is a perfect prediction of the reference path, so *any* correct
strategy must reproduce that path exactly, no matter how late chunks arrive.
Any deviation is a timing bug: almost always a chunk being read from index 0 on
arrival instead of from the index matching the current tick.
"""

from __future__ import annotations

import numpy as np
import pytest

from jetlag import (
    Executor,
    LatencyAwareBlend,
    OpenLoop,
    RecedingHorizon,
    TemporalEnsemble,
)
from jetlag.backends.scripted import ScriptedBackend, circle_path, line_path
from jetlag.sim import rollout

N_TICKS = 120


def exact_backend(horizon: int = 16) -> ScriptedBackend:
    """A noiseless backend whose chunks always agree with the reference path."""
    return ScriptedBackend(circle_path([0.0, 0.0], radius=1.0), horizon=horizon, noise=0.0)


# A replanning strategy only stays covered while a new chunk arrives before the
# old one expires: t_obs + k + latency <= t_obs + horizon - 1, i.e.
# latency <= horizon - k - 1. With horizon 16 and k 8 that is 7 ticks.
@pytest.mark.parametrize("latency", [0, 1, 5, 7])
@pytest.mark.parametrize(
    "strategy_fn",
    [
        lambda: RecedingHorizon(k=8),
        lambda: TemporalEnsemble(k=8, m=0.1),
        lambda: LatencyAwareBlend(k=8, window=6),
    ],
    ids=["receding", "ensemble", "blend"],
)
def test_executed_path_is_exact_under_latency(strategy_fn, latency):
    backend = exact_backend()
    ex = Executor(backend, strategy_fn(), latency=latency)
    log = rollout(ex, N_TICKS)

    reference = backend.reference(np.arange(N_TICKS))
    np.testing.assert_allclose(log.actions, reference, atol=1e-9)
    assert not log.stall_ticks, "a replanning strategy should never run dry here"


def test_open_loop_is_exact_without_latency():
    backend = exact_backend()
    ex = Executor(backend, OpenLoop(), latency=0)
    log = rollout(ex, N_TICKS)
    np.testing.assert_allclose(log.actions, backend.reference(np.arange(N_TICKS)), atol=1e-9)


def _runs(ticks: list[int]) -> list[list[int]]:
    """Group consecutive ticks into runs."""
    out: list[list[int]] = []
    for t in ticks:
        if out and t == out[-1][-1] + 1:
            out[-1].append(t)
        else:
            out.append([t])
    return out


def test_open_loop_stalls_once_per_chunk_under_latency():
    """Open loop has nothing queued when a chunk ends, so it waits, holding still.

    This is not a bug to fix in the strategy; it is the cost of never replanning
    early, and it is why every other strategy re-queries before it has to.

    Chunk 0 covers ticks 0..15. At t=15 it cannot reach t=16, so the request is
    issued then and lands at t=20, leaving ticks 16..19 held: ``latency - 1``
    ticks of standing still, once per chunk, forever.
    """
    latency = 5
    backend = exact_backend(horizon=16)
    ex = Executor(backend, OpenLoop(), latency=latency)
    log = rollout(ex, N_TICKS)

    runs = _runs(log.stall_ticks)
    assert runs, "open loop under latency must stall"
    assert runs[0] == [16, 17, 18, 19]
    assert all(len(r) == latency - 1 for r in runs)
    assert len(runs) >= 5, "stalling should recur, not happen once"


def test_replanning_also_stalls_when_latency_exceeds_the_slack():
    """A documented limit, not a bug: latency must fit inside horizon - k.

    The executor keeps one request in flight at a time. If a chunk takes longer
    to arrive than the previous chunk has left to run, there is a gap no
    strategy can fill, and the robot holds position. Raising ``k`` (replanning
    sooner) or the horizon buys the slack back; pipelining several requests
    would too, and is deliberately not done here.
    """
    backend = exact_backend(horizon=16)
    ex = Executor(backend, RecedingHorizon(k=8), latency=11)  # 11 > 16 - 8 - 1
    log = rollout(ex, N_TICKS)
    assert log.stall_ticks

    # A longer horizon buys the slack back. Note that a smaller k does not:
    # with one request in flight at a time, the achievable replan period is at
    # least the latency, so shortening k alone cannot close the gap.
    roomy = Executor(exact_backend(horizon=40), RecedingHorizon(k=8), latency=11)
    assert not rollout(roomy, N_TICKS).stall_ticks


def test_chunk_indexing_is_by_absolute_tick():
    """A chunk's entry i belongs to tick t_obs + i, not to the i-th tick after arrival."""
    backend = exact_backend()
    ex = Executor(backend, RecedingHorizon(k=8), latency=7)
    rollout(ex, 60)

    for chunk in ex.log.chunks:
        assert chunk.t_arrive >= chunk.t_obs
        # The entry executed on arrival is the one for the arrival tick.
        if chunk.t_arrive < chunk.t_end:
            expected = backend.reference(np.array([chunk.t_arrive]))[0]
            np.testing.assert_allclose(chunk.at(chunk.t_arrive), expected, atol=1e-9)


def test_stale_prefix_is_never_executed():
    """With latency d, the first d entries of each chunk describe the past.

    They must be skipped. If the executor ever replayed one, the trajectory
    would lag the reference by d ticks, which the exactness test above would
    catch — this one states the invariant directly.
    """
    latency = 6
    backend = ScriptedBackend(line_path([0.0, 0.0], [1.0, 0.0]), horizon=16, noise=0.0)
    ex = Executor(backend, RecedingHorizon(k=8), latency=latency)
    log = rollout(ex, 60)

    # A lagging executor would show x(t) = (t - d)/rate instead of t/rate.
    xs = log.actions[:, 0]
    expected = np.arange(60) / backend.rate_hz
    np.testing.assert_allclose(xs, expected, atol=1e-9)
    lagged = np.clip(np.arange(60) - latency, 0, None) / backend.rate_hz
    assert not np.allclose(xs, lagged), "test is vacuous if lag and truth coincide"


def test_determinism_same_seed_same_episode():
    def run():
        backend = ScriptedBackend(
            circle_path([0.0, 0.0], radius=1.0), horizon=16, noise=0.05, seed=7
        )
        return rollout(Executor(backend, RecedingHorizon(k=8), latency=4), N_TICKS).actions

    np.testing.assert_array_equal(run(), run())


def test_different_seeds_differ():
    def run(seed):
        backend = ScriptedBackend(
            circle_path([0.0, 0.0], radius=1.0), horizon=16, noise=0.05, seed=seed
        )
        return rollout(Executor(backend, RecedingHorizon(k=8), latency=4), N_TICKS).actions

    assert not np.allclose(run(1), run(2))


def test_variable_latency_is_accepted():
    backend = exact_backend()
    ex = Executor(backend, RecedingHorizon(k=8), latency=lambda t: 3 + (t % 4))
    log = rollout(ex, N_TICKS)
    np.testing.assert_allclose(log.actions, backend.reference(np.arange(N_TICKS)), atol=1e-9)
    assert len({c.meta["latency_ticks"] for c in log.chunks}) > 1
