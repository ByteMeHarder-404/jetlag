"""In-flight request policies, queueing servers, compute charging, milliseconds."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from jetlag import Executor, OpenLoop, RecedingHorizon
from jetlag.backends.scripted import ScriptedBackend, circle_path
from jetlag.metrics import summarize
from jetlag.sim import rollout


def backend(horizon: int = 60) -> ScriptedBackend:
    return ScriptedBackend(circle_path([0, 0], radius=1.0), horizon=horizon, noise=0.0,
                           rate_hz=50.0)


def run(strategy, n_ticks=400, horizon=60, **kw):
    ex = Executor(backend(horizon), strategy, **kw)
    return ex, rollout(ex, n_ticks=n_ticks)


def max_pending(log) -> int:
    """Most requests outstanding at once (issued, not yet arrived)."""
    chunks = [c for c in log.chunks if not c.meta.get("warm")]
    ticks = range(max((c.t_arrive for c in chunks), default=0) + 1)
    return max((sum(c.t_obs <= t < c.t_arrive for c in chunks) for t in ticks), default=0)


# ------------------------------------------------------------------ units


def test_latency_ms_converts_at_the_backends_rate():
    _, log = run(RecedingHorizon(k=10), latency_ms=200)  # 50 Hz: 10 ticks
    later = [c for c in log.chunks if not c.meta["warm"]]
    assert {c.t_arrive - c.t_obs for c in later} == {10}
    assert {c.meta["latency_ms"] for c in later} == {200.0}


def test_ms_and_deprecated_ticks_give_identical_runs():
    _, a = run(RecedingHorizon(k=10), latency_ms=300)
    with pytest.warns(DeprecationWarning, match="latency_ms"):
        ex = Executor(backend(), RecedingHorizon(k=10), latency=15)
    b = rollout(ex, n_ticks=400)
    assert np.array_equal(a.actions, b.actions)


def test_zero_ticks_does_not_warn():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        Executor(backend(), RecedingHorizon(k=10))
        Executor(backend(), RecedingHorizon(k=10), latency=0)


def test_giving_both_units_is_an_error():
    with pytest.raises(ValueError):
        Executor(backend(), RecedingHorizon(k=10), latency=5, latency_ms=100)


def test_callable_latency_ms():
    _, log = run(RecedingHorizon(k=10), latency_ms=lambda t: 100 if t < 100 else 400)
    later = [c for c in log.chunks if not c.meta["warm"]]
    assert {c.t_arrive - c.t_obs for c in later if c.t_obs < 100} == {5}
    assert {c.t_arrive - c.t_obs for c in later if c.t_obs >= 100} == {20}


# ------------------------------------------------------------------ in-flight policies


def test_wait_never_has_two_requests_outstanding():
    _, log = run(RecedingHorizon(k=10), latency_ms=600)  # 30 ticks > k
    assert max_pending(log) == 1
    assert log.n_wasted == 0


def test_supersede_overlaps_up_to_max_inflight():
    _, log = run(RecedingHorizon(k=10), latency_ms=600, inflight="supersede")
    assert max_pending(log) == 2
    _, log3 = run(RecedingHorizon(k=10), latency_ms=600, inflight="supersede", max_inflight=3)
    assert max_pending(log3) == 3


def test_supersede_gets_fresher_actions_than_wait():
    wait = summarize(run(RecedingHorizon(k=10), latency_ms=600)[1])
    sup = summarize(run(RecedingHorizon(k=10), latency_ms=600, inflight="supersede")[1])
    assert sup.mean_action_age_ms < wait.mean_action_age_ms


def test_supersede_drops_a_chunk_overtaken_by_a_newer_one():
    # The request at t=10 is slow; the one at t=20 overtakes it.
    slow_then_fast = lambda t: 1000 if t == 10 else 100  # noqa: E731
    _, log = run(RecedingHorizon(k=10), n_ticks=120, latency_ms=slow_then_fast,
                 inflight="supersede")
    dropped = {c.t_obs for c in log.dropped}
    assert dropped == {10}
    assert log.n_wasted == 1
    # Never executed.
    cid = next(c.cid for c in log.chunks if c.t_obs == 10)
    assert all(r.source != cid for r in log.records)


def test_wait_keeps_every_chunk_even_when_order_inverts():
    """The 0.2 behaviour: nothing is dropped under the default policy."""
    slow_then_fast = lambda t: 1000 if t == 10 else 100  # noqa: E731
    _, log = run(RecedingHorizon(k=10), n_ticks=120, latency_ms=slow_then_fast)
    assert log.dropped == [] and log.cancelled == []


def test_cancel_with_latency_longer_than_k_starves():
    """Every request cancels the previous one before it can land."""
    _, log = run(RecedingHorizon(k=10), n_ticks=300, latency_ms=600, inflight="cancel")
    cancelled = {c.cid for c in log.cancelled}
    arrived = [c for c in log.chunks if not c.meta["warm"] and c.cid not in cancelled]
    assert len(log.cancelled) > 20
    assert len(arrived) <= 1  # at most the last one, still pending at the end
    assert len(log.stall_ticks) > 100


def test_cancel_with_short_latency_wastes_nothing():
    _, log = run(RecedingHorizon(k=10), latency_ms=100, inflight="cancel")
    assert log.n_wasted == 0


def test_open_loop_always_waits():
    _, a = run(OpenLoop(), latency_ms=600)
    _, b = run(OpenLoop(), latency_ms=600, inflight="supersede")
    assert np.array_equal(a.actions, b.actions)
    assert max_pending(b) == 1


def test_unknown_policy_and_bad_limits():
    with pytest.raises(ValueError):
        Executor(backend(), OpenLoop(), inflight="sometimes")
    with pytest.raises(ValueError):
        Executor(backend(), OpenLoop(), inflight="supersede", max_inflight=0)
    with pytest.raises(ValueError):
        Executor(backend(), OpenLoop(), servers=0)


# ------------------------------------------------------------------ servers


def test_one_server_queues_overlapping_requests():
    _, free = run(RecedingHorizon(k=10), latency_ms=600, inflight="supersede")
    _, queued = run(RecedingHorizon(k=10), latency_ms=600, inflight="supersede", servers=1)
    assert max(c.meta["queued_ticks"] for c in free.chunks) == 0
    assert max(c.meta["queued_ticks"] for c in queued.chunks) > 0
    # One server finishes one request at a time: arrivals are 30 ticks apart at least.
    arrivals = sorted(c.t_arrive for c in queued.chunks if not c.meta["warm"])
    assert min(np.diff(arrivals)) >= 30
    assert (summarize(queued).effective_latency_ms
            > summarize(free).effective_latency_ms)


def test_enough_servers_is_the_same_as_none():
    _, free = run(RecedingHorizon(k=10), latency_ms=600, inflight="supersede")
    _, two = run(RecedingHorizon(k=10), latency_ms=600, inflight="supersede", servers=2)
    assert np.array_equal(free.actions, two.actions)


# ------------------------------------------------------------------ compute charging


class Slow(RecedingHorizon):
    overhead_ms = 100.0


def test_declared_overhead_is_added_to_every_request():
    _, log = run(Slow(k=10), latency_ms=200)
    later = [c for c in log.chunks if not c.meta["warm"]]
    assert {c.t_arrive - c.t_obs for c in later} == {15}  # 300 ms at 50 Hz
    assert {c.meta["latency_ms"] for c in later} == {300.0}


def test_measured_compute_adds_predict_time():
    ticks = iter(np.arange(0, 1e6, 0.05))  # every clock() call: +50 ms
    ex = Executor(backend(), RecedingHorizon(k=10), latency_ms=200, compute="measured",
                  clock=lambda: float(next(ticks)))
    log = rollout(ex, n_ticks=100)
    later = [c for c in log.chunks if not c.meta["warm"]]
    assert [c.meta["latency_ms"] for c in later] == pytest.approx([250.0] * len(later))
    with pytest.raises(ValueError):
        Executor(backend(), OpenLoop(), compute="guessed")


def test_warm_start_is_free_even_with_overhead():
    _, log = run(Slow(k=10), latency_ms=200)
    assert log.chunks[0].t_arrive == log.chunks[0].t_obs == 0


# ------------------------------------------------------------------ metrics


def test_effective_latency_and_action_age():
    m = summarize(run(RecedingHorizon(k=10), latency_ms=200)[1])
    assert m.effective_latency_ms == pytest.approx(200.0)
    assert m.n_wasted == 0
    # Executed actions are between 200 ms (just arrived) and 200 + k ticks old,
    # except the warm-start chunk's first ticks.
    assert 100 < m.mean_action_age_ms < 450
