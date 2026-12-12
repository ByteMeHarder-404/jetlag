"""The tuner: runs what it says, and recommends what the data support."""

from __future__ import annotations

import math

import numpy as np
import pytest

from jetlag.presets import preset
from jetlag.tune import Constant, Jitter, Model, Trace, TuneReport, main, tune


def quick(target, **kw):
    built = preset("mock", max_ticks=80)
    kw.setdefault("latencies_ms", [0, 400])
    return tune(built.env, built.backend_for, target=target, episodes=4, bootstrap=50,
                progress=None, **kw)


def test_runs_every_cell_on_the_same_seeds():
    report = quick(Jitter(300, 0.5))
    curve = [r for r in report.rows if r["condition"] == "curve"]
    target = [r for r in report.rows if r["condition"] == "target"]
    assert len(curve) == 2 * 4 * 4 and len(target) == 4 * 4
    seeds = {(r["strategy"], r["latency_ms"]): sorted(r_["seed"] for r_ in report.rows
             if r_["strategy"] == r["strategy"] and r_["latency_ms"] == r["latency_ms"])
             for r in curve}
    assert all(v == [0, 1, 2, 3] for v in seeds.values())
    assert all(math.isnan(r["latency_ms"]) for r in target)


@pytest.mark.parametrize("target", [250, Constant(250), Jitter(250, 1.0),
                                    Trace((120.0, 400.0, 260.0, 90.0)),
                                    Model("ar1:mean=250,cv=0.5,rho=0.8"),
                                    "two_state:normal=150,slow=600"])
def test_every_kind_of_target_runs_and_recommends(target):
    report = quick(target, strategies=None)
    rec = report.recommend()
    assert rec["strategy"] in report.strategies
    assert "Recommendation" in report.to_markdown()


def synthetic(success: dict, jerk: dict, n: int = 40) -> TuneReport:
    """A report with known target outcomes, no simulation."""
    rows = []
    for s, p in success.items():
        wins = int(round(p * n))
        for seed in range(n):
            rows.append({"condition": "target", "strategy": s, "latency_ms": math.nan,
                         "seed": seed, "success": int(seed < wins), "jerk": jerk[s],
                         "seam": 0.0, "stalls": 0, "n_ticks": 100, "wall_s": 0.0})
    return TuneReport(rows=rows, strategies=list(success), latencies_ms=[],
                      target=Constant(300), tau=0.8, tau_rel=0.9, episodes=n)


def test_a_clear_winner_is_recommended_on_success_even_if_rougher():
    report = synthetic({"a": 0.95, "b": 0.30, "c": 0.25}, {"a": 50.0, "b": 1.0, "c": 2.0})
    rec = report.recommend()
    assert rec["strategy"] == "a"
    assert rec["tied"] == ["a"]
    assert "significantly worse" in rec["reason"]


def test_a_tie_on_success_is_broken_by_smoothness_and_says_so():
    # 0.80 vs 0.75 on 40 paired seeds is nowhere near significant.
    report = synthetic({"a": 0.80, "b": 0.75, "c": 0.10}, {"a": 90.0, "b": 3.0, "c": 1.0})
    rec = report.recommend()
    assert rec["strategy"] == "b"
    assert "c" not in rec["tied"]
    assert "cannot separate" in rec["reason"]


def test_l_max_at_the_top_of_the_range_is_shown_as_a_lower_bound():
    report = quick(None)
    tops = [s for s in report.strategies
            if report.tolerance(s)["l_max"] == 400.0 and report.curve(s)["fit"][-1] >= 0.8]
    assert tops, "the mock should keep at least one strategy above tau at 400 ms"
    assert ">= 400 ms" in report.to_markdown()


def test_cli_writes_a_report(tmp_path):
    rc = main(["--preset", "mock", "--target", "300", "--latencies-ms", "0", "300",
               "--episodes", "3", "--out", str(tmp_path)])
    assert rc == 0
    assert (tmp_path / "report.md").read_text(encoding="utf-8").startswith("# Latency tuning")
    assert (tmp_path / "episodes.csv").exists()


def test_curve_fit_never_rises():
    report = quick(None)
    for s in report.strategies:
        assert (np.diff(report.curve(s)["fit"]) <= 1e-12).all()


def test_several_inflight_policies_become_separate_candidates(tmp_path):
    report = quick(300, inflight=("wait", "supersede"))
    assert "open_loop [wait]" in report.candidates
    assert "open_loop [supersede]" not in report.candidates  # open loop never overlaps
    assert "receding_horizon [supersede]" in report.candidates
    stats = report.at_target()
    assert set(stats) == set(report.candidates)
    assert all(st["n"] == 4 for st in stats.values())
    assert report.recommend()["strategy"] in report.candidates
    assert "[supersede]" in report.to_markdown()
    # The curve always uses the first policy.
    assert {r["inflight"] for r in report.rows if r["condition"] == "curve"} == {"wait"}
    header = report.save_csv(tmp_path / "e.csv").read_text(encoding="utf-8").splitlines()[0]
    assert header.startswith("condition,candidate,strategy,inflight")


def test_an_unknown_inflight_policy_is_rejected():
    with pytest.raises(ValueError):
        quick(300, latencies_ms=None, inflight=("eventually",))
