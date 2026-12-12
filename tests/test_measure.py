"""``jetlag measure``: timing, statistics and the saved trace, with a fake clock."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from jetlag.latency import TraceLatency, load_trace, parse_model
from jetlag.measure import Measurement, measure
from jetlag.presets import preset


def fake_clock(durations_s):
    """A clock whose every other reading advances by the next duration."""
    it = iter(durations_s)
    now = [0.0]
    flip = itertools.cycle([False, True])

    def clock():
        if next(flip):
            now[0] += next(it)
        return now[0]

    return clock


def test_times_each_call_and_skips_the_warmup():
    built = preset("mock", max_ticks=50)
    durations = [1.0] * 3 + [0.010, 0.020, 0.030, 0.040]  # 3 slow warm-up calls
    m = measure(built.backend_for(0), env=built.env, n=4, warmup=3,
                clock=fake_clock(durations))
    assert m.samples_ms == pytest.approx([10.0, 20.0, 30.0, 40.0])
    assert m.mean_ms == pytest.approx(25.0)
    assert m.percentile(50) == pytest.approx(25.0)


def test_episodes_restart_when_they_end():
    built = preset("mock", max_ticks=5)
    m = measure(built.backend_for(0), env=built.env, n=30, warmup=0, steps_between=2)
    assert m.n == 30  # ran through several 5-tick episodes without error


def test_a_fixed_observation_also_works():
    built = preset("mock")
    obs = built.env.reset(seed=0)
    assert measure(built.backend_for(0), observation=obs, n=5, warmup=1).n == 5
    with pytest.raises(ValueError):
        measure(built.backend_for(0), n=5)


def test_lag1_and_fits_recover_an_ar1_process():
    model = parse_model("ar1:mean=200,cv=0.4,rho=0.7", seed=3)
    samples = [model.draw_ms(t) for t in range(20000)]
    m = Measurement(samples)
    assert m.mean_ms == pytest.approx(200, rel=0.03)
    assert m.cv == pytest.approx(0.4, rel=0.08)
    assert m.lag1 == pytest.approx(0.7, abs=0.03)
    refit = parse_model(m.fit()["ar1"])
    assert refit.rho == pytest.approx(0.7, abs=0.03)


def test_fit_can_move_the_mean_and_keep_the_shape():
    m = Measurement([10.0, 12.0, 30.0, 28.0, 11.0, 9.0])
    fits = m.fit(mean_ms=300)
    assert fits["lognormal"] == f"lognormal:mean=300,cv={m.cv:.3g}"
    assert fits["ar1"].startswith("ar1:mean=300,")


def test_independent_samples_fit_rho_near_zero():
    rng = np.random.default_rng(0)
    m = Measurement(list(rng.lognormal(3, 0.3, 5000)))
    assert abs(m.lag1) < 0.05
    assert "rho=" in m.fit()["ar1"]


def test_saved_trace_round_trips(tmp_path):
    m = Measurement([12.5, 13.0, 40.25], warmup=5, label="my policy", meta={"device": "cpu"})
    path = m.save(tmp_path / "t.csv")
    text = path.read_text(encoding="utf-8")
    assert text.startswith("# jetlag measure: my policy") and "# device: cpu" in text
    assert load_trace(path) == [12.5, 13.0, 40.25]
    assert path.read_bytes().count(b"\r\n") == 0
    TraceLatency(load_trace(path), mode="block")
    assert "p99" in m.summary()


def test_empty_measurement_is_refused():
    with pytest.raises(ValueError):
        Measurement([])
