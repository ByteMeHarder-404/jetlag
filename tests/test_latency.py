"""Latency models: right mean and spread, paired across strategies, wired in."""

from __future__ import annotations

import numpy as np
import pytest

from jetlag import Executor, RecedingHorizon
from jetlag.backends.scripted import ScriptedBackend, circle_path
from jetlag.sim import rollout
from jetlag.sim.latency import LognormalLatency


def draws(model, n):
    for _ in range(n):
        model(0)
    return np.asarray(model.drawn_ms)


def test_mean_and_cv_match_what_was_asked_for():
    ms = draws(LognormalLatency(mean_ms=500, cv=0.5, rate_hz=50, seed=1), 20000)
    assert ms.mean() == pytest.approx(500, rel=0.02)
    assert ms.std() / ms.mean() == pytest.approx(0.5, rel=0.05)
    assert (ms > 0).all()


def test_zero_cv_is_the_constant_latency():
    model = LognormalLatency(mean_ms=200, cv=0.0, rate_hz=50, seed=3)
    assert {model(t) for t in range(50)} == {10}  # 200 ms at 50 Hz


def test_zero_mean_is_instant():
    model = LognormalLatency(mean_ms=0, cv=1.0, rate_hz=50, seed=3)
    assert {model(t) for t in range(20)} == {0}


def test_same_seed_same_sequence_whatever_the_ticks():
    """The pairing that makes strategy comparisons fair: request n gets draw n."""
    a = LognormalLatency(500, 1.0, 50, seed=7)
    b = LognormalLatency(500, 1.0, 50, seed=7)
    seq_a = [a(t) for t in (0, 20, 40, 60)]
    seq_b = [b(t) for t in (0, 25, 50, 75)]  # a different strategy's request ticks
    assert seq_a == seq_b
    other = LognormalLatency(500, 1.0, 50, seed=8)
    assert [other(t) for t in range(4)] != seq_a


def test_heavy_tail_outlives_a_chunk():
    """With cv=1 at a 500 ms mean, some requests exceed a 100-tick chunk (2 s)."""
    ms = draws(LognormalLatency(500, 1.0, 50, seed=0), 20000)
    assert (ms > 2000).mean() > 0.005


def test_executor_takes_it_and_only_the_tail_stalls():
    """A 60-step chunk outlasts a constant 25-tick delay, so a constant latency
    never stalls after the start. The same mean with a heavy tail does: some
    requests take longer than the chunk in hand can cover."""

    def run(latency):
        backend = ScriptedBackend(circle_path([0, 0], radius=1.0), horizon=60, noise=0.0)
        executor = Executor(backend, RecedingHorizon(k=10), latency=latency)
        return executor, rollout(executor, n_ticks=2000)

    _, log_constant = run(25)  # 500 ms at 50 Hz
    model = LognormalLatency(500, 1.0, rate_hz=50, seed=4)
    _, log_jitter = run(model)
    assert model.drawn_ms, "the executor never consulted the latency model"
    assert len(log_constant.stall_ticks) == 0
    assert len(log_jitter.stall_ticks) > 0


# ---------------------------------------------------------------- traces

from jetlag.sim.latency import TraceLatency, load_trace  # noqa: E402


def test_sequential_trace_keeps_slow_stretches_together():
    trace = [100.0] * 50 + [900.0] * 50  # one fast minute, one slow minute
    model = TraceLatency(trace, rate_hz=50, seed=1, mode="sequential")
    drawn = [model(t) for t in range(30)]
    # A contiguous run: at most one switch between fast and slow (plus a wrap).
    switches = sum(1 for a, b in zip(drawn, drawn[1:], strict=False) if a != b)
    assert switches <= 2


def test_bootstrap_trace_breaks_the_correlation_but_keeps_the_values():
    trace = [100.0] * 50 + [900.0] * 50
    model = TraceLatency(trace, rate_hz=50, seed=1, mode="bootstrap")
    drawn = [model(t) for t in range(400)]
    switches = sum(1 for a, b in zip(drawn, drawn[1:], strict=False) if a != b)
    assert switches > 100
    assert set(drawn) == {5, 45}  # 100 and 900 ms at 50 Hz


def test_trace_is_paired_by_seed_and_varies_across_seeds():
    trace = list(np.linspace(50, 950, 37))
    a = [TraceLatency(trace, 50, seed=3)(t) for t in range(1)]
    b = [TraceLatency(trace, 50, seed=3)(t) for t in range(1)]
    starts = {TraceLatency(trace, 50, seed=s)(0) for s in range(20)}
    assert a == b and len(starts) > 5


def test_load_trace_formats(tmp_path):
    plain = tmp_path / "plain.txt"
    plain.write_text("# measured\n120\n\n180.5\n95\n", encoding="utf-8")
    assert load_trace(plain) == [120.0, 180.5, 95.0]
    with_header = tmp_path / "log.csv"
    with_header.write_text("t,latency_ms\n0,110\n1,140\n", encoding="utf-8")
    assert load_trace(with_header) == [110.0, 140.0]
    bad = tmp_path / "bad.csv"
    bad.write_text("t,ms\n0,110\n", encoding="utf-8")
    with pytest.raises(ValueError, match="latency_ms"):
        load_trace(bad)
    with pytest.raises(ValueError):
        TraceLatency([], 50, 0)
