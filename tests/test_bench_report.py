"""Protocols, the protocol runner, and the pre-specified report."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest

from jetlag import LatencyAwareBlend, OpenLoop, RecedingHorizon, bench
from jetlag.bench import PROTOCOLS, Admission, AdmissionFailed, baseline
from jetlag.report import analyze
from jetlag.results import Episode, load_episodes, read_manifest

RESULTS = Path(__file__).resolve().parent.parent / "benchmarks" / "results"


def ep(strategy="open_loop", latency=0.0, seed=0, success=True, **kw) -> Episode:
    base = dict(backend="mock", strategy=strategy, latency_ms=latency, seed=seed,
                success=success, k=20, window=20, jerk=1.0, mean_boundary_jump=0.1)
    base.update(kw)
    return Episode(**base)


# --------------------------------------------------------------------------- protocols


def test_registry():
    assert set(PROTOCOLS) == {"aloha-transfer-cube/v1", "pusht/v1", "libero/v1", "mock/v1"}
    assert bench.get("pusht/v1") is PROTOCOLS["pusht/v1"]
    with pytest.raises(ValueError, match="unknown protocol"):
        bench.get("pusht/v0")
    with pytest.raises(dataclasses.FrozenInstanceError):
        PROTOCOLS["pusht/v1"].k = 3  # type: ignore[misc]
    for p in PROTOCOLS.values():
        assert set(p.main) <= set(p.strategies)
        assert set(p.primary_latencies) <= set(p.latencies_ms)
        assert p.name in p.describe()


def test_baselines_build():
    for name in bench.BASELINES:
        assert baseline(name, 0) is not None
    assert isinstance(baseline("open_loop"), OpenLoop)
    assert baseline("receding_horizon", k=8).k == 8
    with pytest.raises(ValueError):
        baseline("mine")


def test_accepts_only_the_protocols_conditions():
    p = PROTOCOLS["mock/v1"]
    assert p.accepts(ep())
    assert not p.accepts(ep(k=8))                       # baseline at the wrong k
    assert not p.accepts(ep(latency_cv=0.5))            # jitter is a different experiment
    assert not p.accepts(ep(request_delay="5"))
    assert not p.accepts(ep(backend="aloha"))
    assert p.accepts(ep(strategy="mine", k=None, window=None))  # challengers choose their own
    q = PROTOCOLS["pusht/v1"]
    aligned = dict(backend="pusht", strategy="lerobot_aligned", k=8, window=8)
    assert q.accepts(ep(**aligned, blend_steps=8, blend_weight=0.5))
    assert not q.accepts(ep(**aligned, blend_steps=10, blend_weight=0.5))


def test_load_strategy(tmp_path, monkeypatch):
    (tmp_path / "chal_mod.py").write_text(
        "from jetlag import LatencyAwareBlend, OpenLoop\n"
        "def factory(seed):\n    return LatencyAwareBlend(k=10, window=5)\n"
        "class Mine(OpenLoop):\n    pass\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    assert isinstance(bench.load_strategy("chal_mod:factory")(0), LatencyAwareBlend)
    assert isinstance(bench.load_strategy("chal_mod:Mine")(0), OpenLoop)
    with pytest.raises(ValueError):
        bench.load_strategy("chal_mod")


# --------------------------------------------------------------------------- runner


def small_run(out, **kw):
    lines = []
    args = dict(baselines=["open_loop", "receding_horizon"], latencies_ms=[0, 500],
                seeds=range(0, 3), progress=lines.append)
    args.update(kw)
    bench.run("mock/v1", out, **args)
    return lines


def test_run_writes_cells_and_manifest(tmp_path):
    out = tmp_path / "run"
    small_run(out, strategies={"mine": lambda seed: LatencyAwareBlend(k=20, window=10)})
    names = sorted(p.name for p in out.glob("*.csv"))
    assert names == sorted(f"{s}_{lat}ms_s0-2.csv" for s in ("open_loop", "receding_horizon",
                                                            "mine") for lat in (0, 500))
    episodes = load_episodes(out)
    assert len(episodes) == 3 * 2 * 3
    assert {e.backend for e in episodes} == {"mock"}
    m = read_manifest(out / "manifest.json")
    assert m.protocol == "mock/v1" and m.seeds == [0, 1, 2] and m.latencies_ms == [0.0, 500.0]
    assert m.strategies["receding_horizon"] == {"class": "RecedingHorizon",
                                                "params": {"k": 20}}
    assert "mine" in m.strategies and m.jetlag


def test_run_resumes_and_extends(tmp_path):
    out = tmp_path / "run"
    small_run(out)
    lines = small_run(out)
    assert all("already done" in line for line in lines)
    small_run(out, baselines=[], strategies={"mine": lambda seed: OpenLoop()})
    m = read_manifest(out / "manifest.json")
    assert {"open_loop", "receding_horizon", "mine"} <= set(m.strategies)


def test_run_refuses_what_is_not_the_protocol(tmp_path):
    with pytest.raises(ValueError, match="clash"):
        small_run(tmp_path, strategies={"open_loop": lambda seed: OpenLoop()})
    with pytest.raises(ValueError, match="grid"):
        small_run(tmp_path, latencies_ms=[300])
    with pytest.raises(ValueError, match="seeds"):
        small_run(tmp_path, seeds=range(50, 52))
    with pytest.raises(ValueError, match="not baselines"):
        small_run(tmp_path, baselines=["lerobot_aligned"])


def admitted_mock(published: float) -> bench.Protocol:
    return dataclasses.replace(
        PROTOCOLS["mock/v1"], name="mock-admission/v1",
        admission=Admission("open_loop", 0.0, range(0, 4), published, "test"))


def test_admission_gates_the_run(tmp_path):
    p = admitted_mock(published=0.0)  # the mock policy always succeeds, so 0.0 must fail
    with pytest.raises(AdmissionFailed, match="does not contain"):
        bench.run(p, tmp_path, baselines=["open_loop"], latencies_ms=[0], progress=None)
    m = read_manifest(tmp_path / "manifest.json")
    assert m.admission["passed"] is False and m.admission["n"] == 4
    assert not list(tmp_path.glob("open_loop_*.csv"))  # nothing compared


def test_admission_pass_then_report(tmp_path):
    p = admitted_mock(published=1.0)
    bench.run(p, tmp_path, baselines=["open_loop", "receding_horizon"], latencies_ms=[0, 500],
              seeds=range(0, 3), progress=None)
    report = analyze(p, load_episodes(tmp_path))
    assert report.admitted is True and report.admission["k"] == 4
    assert "Passes." in report.to_markdown()


# --------------------------------------------------------------------------- report


def grid(protocol, strategies, success, seeds=tuple(range(10))):  # noqa: B008
    """success(strategy, latency, seed) -> bool, for every cell of the protocol."""
    return [ep(s, lat, seed, success(s, lat, seed), backend=protocol.preset, k=protocol.k,
               window=protocol.window)
            for s in strategies for lat in protocol.latencies_ms for seed in seeds]


def test_report_families_and_provisional():
    p = PROTOCOLS["mock/v1"]
    episodes = grid(p, [*p.strategies, "mine"],
                    lambda s, lat, seed: not (s == "receding_horizon" and lat == 500))
    r = analyze(p, episodes)
    assert r.admitted is None
    text = r.to_markdown()
    assert "provisional" in text
    primary = [c for c in r.comparisons if c.family == "Primary family"]
    assert len(primary) == 6 * len(p.primary_latencies)
    challenger = [c for c in r.comparisons if c.family == "Challenger: mine"]
    assert len(challenger) == len(p.main) * len(p.primary_latencies)
    worst = [c for c in primary if c.latency_ms == 500 and c.a == "open_loop"
             and c.b == "receding_horizon"][0]
    assert worst.diff == -1.0 and worst.a_only == 10 and worst.p < 0.01
    assert r.challengers == ["mine"]
    json.dumps(r.to_dict(), default=str)


def test_report_warns_on_incomplete_cells():
    p = PROTOCOLS["mock/v1"]
    episodes = grid(p, ["open_loop"], lambda *a: True)[:-1]  # one seed short at 500 ms
    r = analyze(p, episodes)
    assert any("9 of 10 seeds" in w for w in r.warnings)
    assert "## Warnings" in r.to_markdown()


def test_report_stops_at_failed_admission():
    p = admitted_mock(published=0.0)
    episodes = grid(p, p.strategies, lambda *a: True) + [
        ep("open_loop", 0.0, s, True) for s in range(4)]
    r = analyze(p, episodes)
    assert r.admitted is False and not r.comparisons and not r.tolerances
    text = r.to_markdown()
    assert "FAILS" in text and "## Success" not in text


# --------------------------------------------------------------------------- published numbers


def test_pusht_v1_reproduces_the_published_analysis():
    r = analyze("pusht/v1", load_episodes(RESULTS / "pusht"))
    assert r.admission["k"] == 60 and r.admission["n"] == 100 and r.admitted
    assert r.success("open_loop", 0) == pytest.approx(0.70)
    assert r.success("lerobot_aligned", 700) == pytest.approx(0.34)
    assert all(len(c) == 50 for s in r.cells.values() for c in s.values())
    assert sum(c.family == "Primary family" for c in r.comparisons) == 18
    sec = [c for c in r.comparisons if c.family.startswith("Secondary")]
    assert len(sec) == 16
    blend_200 = [c for c in sec if c.latency_ms == 200 and c.a == "latency_aware_blend"][0]
    assert (blend_200.a_only, blend_200.b_only) == (13, 4)
    assert blend_200.p == pytest.approx(0.0490, abs=1e-4)
    assert blend_200.p_holm == pytest.approx(0.7847, abs=1e-4)
    assert not any(c.significant for c in r.comparisons)
    lmax = {t["strategy"]: (t["rel"], t["rel_ci"]) for t in r.tolerances}
    assert lmax["latency_aware_blend"] == (500.0, "[300, 700]")
    assert lmax["lerobot_aligned"] == (100.0, "[0, 500]")
    assert lmax["open_loop"] == (0.0, "[0, 300]")


def test_libero_v1_reproduces_the_published_analysis():
    r = analyze("libero/v1", load_episodes(RESULTS / "libero"))
    assert (r.admission["k"], r.admission["n"]) == (90, 100) and r.admitted
    assert not r.warnings
    assert all(len(c) == 50 for s in r.cells.values() for c in s.values())
    assert r.success("receding_horizon", 0) == pytest.approx(0.88)
    assert r.success("open_loop", 500) == pytest.approx(0.30)
    assert r.success("temporal_ensemble", 500) == pytest.approx(0.72)
    primary = [c for c in r.comparisons if c.family == "Primary family"]
    assert len(primary) == len(r.comparisons) == 12
    significant = {(c.latency_ms, c.a, c.b) for c in primary if c.significant}
    assert significant == {(500.0, "open_loop", s) for s in
                           ("receding_horizon", "temporal_ensemble", "latency_aware_blend")}
    ol_rh_0 = [c for c in primary if c.latency_ms == 0 and c.b == "receding_horizon"][0]
    assert (ol_rh_0.a_only, ol_rh_0.b_only) == (1, 11)
    assert ol_rh_0.p_holm == pytest.approx(0.0571, abs=1e-4)
    lmax = {t["strategy"]: (t["abs"], t["abs_ci"], t["rel"]) for t in r.tolerances}
    assert lmax["receding_horizon"] == (200.0, "[0, 200]", 200.0)
    assert lmax["temporal_ensemble"] == ("below tau at 0 ms", "[below, 200]", 500.0)
    assert lmax["open_loop"] == ("below tau at 0 ms", "[below, 0]", 200.0)


def test_aloha_v1_reproduces_the_published_tolerance():
    r = analyze("aloha-transfer-cube/v1", load_episodes(
        [RESULTS / "aloha_curve", RESULTS / "aloha_control_n100.csv"]))
    assert (r.admission["k"], r.admission["n"]) == (81, 100) and r.admitted
    lmax = {t["strategy"]: (t["abs"], t["abs_ci"], t["rel"]) for t in r.tolerances}
    assert lmax["latency_aware_blend"] == (300.0, "[below, 500]", 500.0)
    assert lmax["open_loop"] == (100.0, "[below, 200]", 200.0)
    assert lmax["temporal_ensemble"][2] == 600.0
    assert r.success("receding_horizon", 400) == pytest.approx(0.14)


def test_receding_horizon_in_reports_is_the_strategy_class():
    assert isinstance(PROTOCOLS["pusht/v1"].baseline("receding_horizon", 0), RecedingHorizon)


class Costly(LatencyAwareBlend):
    overhead_ms = 100.0


def test_a_challengers_declared_compute_is_charged_and_reported(tmp_path):
    out = tmp_path / "run"
    small_run(out, strategies={"costly": lambda seed: Costly(k=20, window=10)})
    eps = [e for e in load_episodes(out) if e.strategy == "costly"]
    assert {e.overhead_ms for e in eps} == {100.0}
    at_500 = [e for e in eps if e.latency_ms == 500]
    assert all(e.effective_latency_ms == pytest.approx(600.0) for e in at_500)
    assert {e.overhead_ms for e in load_episodes(out) if e.strategy == "open_loop"} == {0.0}
    report = analyze("mock/v1", load_episodes(out))
    assert "costly 100 ms" in report.to_markdown()
    assert report.to_dict()["overhead_ms"]["costly"] == 100.0


def test_report_warns_when_a_strategys_compute_charge_varies():
    p = PROTOCOLS["mock/v1"]
    eps = grid(p, ["open_loop", "mine"], lambda s, lat, seed: True)
    eps = [dataclasses.replace(e, overhead_ms=50.0) if e.strategy == "mine" and e.seed < 5
           else e for e in eps]
    report = analyze(p, eps)
    assert any("different compute charges" in w for w in report.warnings)
