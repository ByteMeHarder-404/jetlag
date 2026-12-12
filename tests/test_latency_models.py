"""Correlated latency models, block-bootstrap traces and latency specs."""

from __future__ import annotations

import numpy as np
import pytest

from jetlag.latency import (
    AR1Lognormal,
    LatencyModel,
    LognormalLatency,
    TraceLatency,
    TwoStateLatency,
    parse_model,
)


def draws(model: LatencyModel, n: int) -> np.ndarray:
    return np.asarray([model.draw_ms(t) for t in range(n)])


def lag1(x: np.ndarray) -> float:
    z = np.log(x)
    return float(np.corrcoef(z[:-1], z[1:])[0, 1])


def test_ar1_keeps_the_marginal_and_adds_correlation():
    ms = draws(AR1Lognormal(300, 0.5, rho=0.8, seed=2), 40000)
    assert ms.mean() == pytest.approx(300, rel=0.04)
    assert ms.std() / ms.mean() == pytest.approx(0.5, rel=0.08)
    assert lag1(ms) == pytest.approx(0.8, abs=0.03)


def test_ar1_with_rho_zero_is_uncorrelated():
    ms = draws(AR1Lognormal(300, 0.5, rho=0.0, seed=2), 20000)
    assert abs(lag1(ms)) < 0.03


@pytest.mark.parametrize("rho", [-0.1, 1.0])
def test_ar1_rejects_rho_outside_zero_one(rho):
    with pytest.raises(ValueError):
        AR1Lognormal(300, 0.5, rho=rho)


def test_two_state_spends_the_stationary_fraction_slow():
    model = TwoStateLatency(100, 800, p_slow=0.05, p_recover=0.2, seed=5)
    ms = draws(model, 40000)
    assert set(np.round(ms)) == {100.0, 800.0}  # cv = 0: exactly the two levels
    expected = 0.05 / (0.05 + 0.2)
    assert model.slow_fraction == pytest.approx(expected, abs=0.02)
    # Slow spells last 1 / p_recover requests on average.
    slow = np.round(ms) == 800
    runs = np.diff(np.flatnonzero(np.diff(np.r_[0, slow.astype(int), 0])))[::2]
    assert runs.mean() == pytest.approx(1 / 0.2, rel=0.1)


def test_same_seed_same_stream_and_strategies_are_paired():
    for make in (lambda: AR1Lognormal(300, 0.5, 0.8, seed=9),
                 lambda: TwoStateLatency(100, 600, seed=9),
                 lambda: TraceLatency([10.0, 20.0, 30.0, 40.0], seed=9, mode="block", block=2)):
        a, b = make(), make()
        # Paired by request number, not by tick: different request ticks, same draws.
        assert [a.draw_ms(t) for t in range(50)] == [b.draw_ms(3 * t + 1) for t in range(50)]


def test_block_bootstrap_keeps_runs_of_the_trace():
    trace = list(range(1, 101))  # strictly increasing, so a block shows as +1 steps
    model = TraceLatency(trace, seed=1, mode="block", block=10)
    ms = draws(model, 1000)
    assert set(ms) <= set(trace)
    steps = np.diff(ms)
    # Inside a block consecutive values follow the trace (wrapping at the end).
    assert np.mean((steps == 1) | (steps == -99)) >= 0.85
    # And the blocks start at different places.
    assert len({ms[i] for i in range(0, 1000, 10)}) > 20


def test_bootstrap_and_sequential_modes_are_unchanged():
    seq = TraceLatency([5.0, 7.0, 9.0], seed=3, mode="sequential")
    first = [seq.draw_ms(t) for t in range(6)]
    assert first[3:] == first[:3] and sorted(first[:3]) == [5.0, 7.0, 9.0]


def test_ticks_at_the_models_own_rate():
    model = LognormalLatency(200, 0.0, rate_hz=50)
    assert model(0) == 10
    with pytest.raises(ValueError):
        LognormalLatency(200, 0.0)(0)  # no rate: milliseconds only


@pytest.mark.parametrize("spec, cls, text", [
    ("lognormal:cv=0.5", LognormalLatency, "lognormal(mean=300,cv=0.5)"),
    ("ar1:cv=0.5,rho=0.8", AR1Lognormal, "ar1(mean=300,cv=0.5,rho=0.8)"),
    ("ar1:mean=120,cv=0.3,rho=0.5", AR1Lognormal, "ar1(mean=120,cv=0.3,rho=0.5)"),
    ("two_state:slow_x=4,p_slow=0.1,p_recover=0.5", TwoStateLatency, None),
    ("two_state:normal=100,slow=900", TwoStateLatency, None),
])
def test_parse_model(spec, cls, text):
    model = parse_model(spec, mean_ms=300, seed=1)
    assert isinstance(model, cls)
    if text:
        assert model.describe() == text


def test_parse_model_two_state_scales_from_the_mean():
    model = parse_model("two_state:slow_x=4", mean_ms=200)
    assert isinstance(model, TwoStateLatency)
    assert (model.normal_ms, model.slow_ms) == (200, 800)


def test_parse_model_trace(tmp_path):
    path = tmp_path / "t.csv"
    path.write_text("latency_ms\n10\n20\n30\n", encoding="utf-8")
    model = parse_model(f"trace:path={path},mode=block,block=2", seed=0)
    assert isinstance(model, TraceLatency)
    assert set(draws(model, 20)) <= {10.0, 20.0, 30.0}


@pytest.mark.parametrize("spec", ["lognormal:cv=0.5,rh0=0.8", "gamma:cv=1", "ar1:cv=0.5"])
def test_parse_model_rejects_bad_specs(spec):
    with pytest.raises(ValueError):
        parse_model(spec, mean_ms=300)


def test_realized_mean_and_record():
    model = AR1Lognormal(300, 0.5, 0.5, seed=0)
    ms = draws(model, 100)
    assert model.drawn_ms == list(ms)
    assert model.realized_mean_ms == pytest.approx(ms.mean())
