"""The LIBERO trace experiment's analysis (scripts/analyze_libero_trace.py), on fake episodes."""

from __future__ import annotations

import importlib.util
from pathlib import Path

from jetlag.results import Episode, EpisodeWriter

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "analyze_libero_trace.py"
spec = importlib.util.spec_from_file_location("analyze_libero_trace", SCRIPT)
mod = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(mod)

TRACE = "trace(n=200,mode=sequential)"


def episode(strategy: str, seed: int, success: bool, latency_model: str = TRACE,
            latency_ms: float = 542.0) -> Episode:
    return Episode(backend="libero", strategy=strategy, latency_ms=latency_ms, seed=seed,
                   success=int(success), k=10, window=10, jerk=1.0, mean_boundary_jump=0.1,
                   latency_model=latency_model)


def write(path: Path, rows: list[Episode]) -> None:
    with EpisodeWriter(path) as w:
        for ep in rows:
            w.write(ep)


def fake_run(tmp_path: Path, failures: dict[str, set[int]], skip: tuple[str, int] | None = None):
    for strategy in ("receding_horizon", "open_loop", "temporal_ensemble",
                     "latency_aware_blend"):
        rows = [episode(strategy, s, s not in failures.get(strategy, set()))
                for s in range(200, 250) if (strategy, s) != skip]
        write(tmp_path / f"libero_trace_{strategy}.csv", rows)
    # Constant-latency rows of the same strategies must be ignored.
    write(tmp_path / "libero_v1_receding_horizon_500ms.csv",
          [episode("receding_horizon", s, False, latency_model="", latency_ms=500.0)
           for s in range(200, 250)])


def test_a_clear_gap_is_significant_and_the_rest_are_not(tmp_path, capsys):
    fake_run(tmp_path, {"receding_horizon": set(range(200, 220)),  # 30/50
                        "temporal_ensemble": set(range(200, 202)),  # 48/50
                        "open_loop": set(range(200, 221)),  # 29/50, one worse
                        "latency_aware_blend": set(range(200, 219))})  # 31/50
    assert mod.main([str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "beats receding horizon: temporal_ensemble" in out
    assert "open_loop" in out and "worse than" not in out
    result = mod.analyze(mod.trace_episodes(mod.load_episodes([str(tmp_path)])))
    te = next(t for t in result["tests"] if t["strategy"] == "temporal_ensemble")
    assert (te["only_strategy"], te["only_reference"]) == (18, 0)
    assert te["p_holm"] < 0.05 and te["direction"] == "better"
    assert result["summary"]["receding_horizon"]["success"] == 30


def test_nothing_is_judged_with_a_seed_missing(tmp_path, capsys):
    fake_run(tmp_path, {}, skip=("open_loop", 237))
    assert mod.main([str(tmp_path)]) == 1
    out = capsys.readouterr().out
    assert "NOT JUDGED" in out and "missing open_loop: 1 seeds" in out


def test_the_published_trace_run_reproduces():
    published = SCRIPT.parents[1] / "benchmarks" / "results" / "libero_trace"
    result = mod.analyze(mod.trace_episodes(mod.load_episodes([str(published)])))
    success = {s: v["success"] for s, v in result["summary"].items()}
    assert success == {"receding_horizon": 32, "open_loop": 12, "temporal_ensemble": 34,
                       "latency_aware_blend": 33}
    tests = {t["strategy"]: t for t in result["tests"]}
    assert (tests["open_loop"]["only_strategy"], tests["open_loop"]["only_reference"]) == (2, 22)
    assert tests["open_loop"]["p_holm"] < 0.001 and tests["open_loop"]["direction"] == "worse"
    assert tests["temporal_ensemble"]["p_holm"] == 1.0
    assert tests["latency_aware_blend"]["p_holm"] == 1.0


def test_identical_strategies_give_no_winner(tmp_path, capsys):
    fake_run(tmp_path, {s: {201, 230} for s in ("receding_horizon", "open_loop",
                                                 "temporal_ensemble", "latency_aware_blend")})
    assert mod.main([str(tmp_path)]) == 0
    assert "verdict: no baseline beats receding horizon" in capsys.readouterr().out
