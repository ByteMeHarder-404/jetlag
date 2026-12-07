"""The L_max analysis, checked against answers known in advance.

This script turns the latency curve into the project's most quotable number,
so each piece is tested against a hand-worked or textbook value rather than
against its own output.
"""

from __future__ import annotations

import csv
import importlib.util
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "benchmarks" / "latency_tolerance.py"
spec = importlib.util.spec_from_file_location("latency_tolerance", SCRIPT)
lt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lt)


def test_isotonic_leaves_a_falling_curve_alone():
    y = np.array([0.9, 0.8, 0.5, 0.1])
    assert np.allclose(lt.isotonic_decreasing(y, np.ones(4)), y)


def test_isotonic_pools_a_violation_by_weight():
    # 0.90 -> 0.95 rises: pooled to their weighted mean, the rest untouched.
    fit = lt.isotonic_decreasing(np.array([0.90, 0.95, 0.80]), np.array([20, 20, 20]))
    assert fit == pytest.approx([0.925, 0.925, 0.80])
    fit = lt.isotonic_decreasing(np.array([0.5, 1.0]), np.array([30, 10]))
    assert fit == pytest.approx([0.625, 0.625])


def test_isotonic_never_increases_on_noise():
    rng = np.random.default_rng(0)
    for _ in range(200):
        y = rng.random(11)
        fit = lt.isotonic_decreasing(y, rng.integers(1, 50, 11))
        assert (np.diff(fit) <= 1e-12).all()


def test_l_max_cases():
    lats = np.array([0.0, 100, 200, 300])
    assert lt.l_max(lats, np.array([0.9, 0.85, 0.7, 0.6]), 0.8) == 100
    assert lt.l_max(lats, np.array([0.9, 0.9, 0.9, 0.9]), 0.8) == 300  # never drops: top of grid
    assert lt.l_max(lats, np.array([0.7, 0.6, 0.5, 0.4]), 0.8) == lt.BELOW
    assert lt.l_max(lats, np.array([0.8, 0.7, 0.6, 0.5]), 0.8) == 0  # exactly at tau counts


def test_conservative_is_never_more_generous():
    lats = np.array([0.0, 100, 200])
    n = np.array([50, 50, 50])
    k = np.array([48, 44, 40])  # 0.96, 0.88, 0.80
    point = lt.l_max(lats, lt.isotonic_decreasing(k / n, n), 0.8)
    cons = lt.conservative_l_max(lats, k, n, 0.8)
    assert point == 200
    # Wilson lower bounds: 48/50 -> 0.865 (clears 0.80), 44/50 -> 0.762 (does not).
    assert round(lt.wilson(48, 50)[0], 3) == 0.865 and round(lt.wilson(44, 50)[0], 3) == 0.762
    assert cons == 0.0


def test_wilson_matches_the_project_control():
    lo, hi = lt.wilson(81, 100)
    assert (round(lo, 3), round(hi, 3)) == (0.722, 0.875)  # the number in the README


def test_mcnemar_textbook_values():
    assert lt.mcnemar_exact(0, 0) == 1.0
    assert lt.mcnemar_exact(5, 5) == 1.0
    # 0 vs 6 discordant: two-sided exact p = 2 / 2**6
    assert lt.mcnemar_exact(0, 6) == pytest.approx(2 / 64)
    assert lt.mcnemar_exact(6, 0) == lt.mcnemar_exact(0, 6)


def test_holm():
    adjusted = lt.holm([0.01, 0.04, 0.03, 0.5])
    assert adjusted == pytest.approx([0.04, 0.09, 0.09, 0.5])


def write_curve(path: Path, probs: dict, n: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["strategy", "latency_ms", "latency_cv", "seed",
                                           "success"])
        w.writeheader()
        for strategy, curve in probs.items():
            for lat, p in curve.items():
                for s in range(n):
                    w.writerow({"strategy": strategy, "latency_ms": lat, "latency_cv": 0.0,
                                "seed": 200 + s, "success": int(rng.random() < p)})


def test_end_to_end_recovers_a_known_tolerance(tmp_path):
    """A true curve that crosses 0.80 between 400 and 500 ms, at large n, must
    give L_max = 400 ms; one that starts below tau must say so."""
    lats = range(0, 1001, 100)
    robust = {lat: 0.98 - 0.0004 * lat for lat in lats}  # 0.82 at 400, 0.78 at 500
    fragile = {lat: 0.70 - 0.0005 * lat for lat in lats}
    path = tmp_path / "curve.csv"
    write_curve(path, {"latency_aware_blend": robust, "receding_horizon": fragile}, n=4000)
    out = subprocess.run(
        [sys.executable, str(SCRIPT), "--curve", str(path), "--out-dir", str(tmp_path),
         "--name", "t"],
        capture_output=True, text=True, cwd=ROOT,
    )
    assert out.returncode == 0, out.stderr
    table = (tmp_path / "t.md").read_text(encoding="utf-8")
    blend_row = next(line for line in table.splitlines() if line.startswith("| latency-aware"))
    rh_row = next(line for line in table.splitlines() if line.startswith("| receding"))
    assert blend_row.split("|")[2].strip() == "400 ms"
    assert rh_row.split("|")[2].strip() == lt.BELOW
