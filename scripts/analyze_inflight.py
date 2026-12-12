"""Pre-registered analysis of the in-flight policy runs on ALOHA.

Exact two-sided McNemar on paired seeds, Holm within each family, alpha 0.05, plus
the paired success difference with a 95% Wald interval. The wait arms are the
committed ``aloha_curve`` and ``aloha_jitter`` runs (same seeds, same latency draws).

A reproduction cell (receding horizon, 500 ms, wait) must equal the committed curve
episode for episode; if it does not, the script stops before any test.

Usage::

    python scripts/analyze_inflight.py benchmarks/results/aloha_inflight A,B,C,D
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CURVE = ROOT / "benchmarks/results/aloha_curve"
JITTER = ROOT / "benchmarks/results/aloha_jitter"
SEEDS = set(range(200, 250))
NAMES = {"rh": "receding_horizon", "te": "temporal_ensemble",
         "lab": "latency_aware_blend", "ol": "open_loop"}
REPRO_KEYS = ["success", "n_ticks", "n_requests", "n_switches", "n_stalls", "jerk",
              "mean_boundary_jump", "max_boundary_jump"]
DESC_KEYS = {"jerk": "jerk", "seam": "mean_boundary_jump", "stalls": "n_stalls",
             "wasted": "n_wasted", "eff_ms": "effective_latency_ms",
             "age_ms": "mean_action_age_ms"}

Rows = dict[int, dict[str, str]]


def load(path: Path) -> Rows:
    with open(path, newline="") as f:
        return {int(r["seed"]): r for r in csv.DictReader(f)}


def mcnemar(a: dict[int, int], b: dict[int, int]) -> tuple[int, int, float]:
    """Exact two-sided McNemar: discordant counts (a only, b only) and p."""
    n10 = sum(1 for s in a if a[s] == 1 and b[s] == 0)
    n01 = sum(1 for s in a if a[s] == 0 and b[s] == 1)
    n = n10 + n01
    if n == 0:
        return n10, n01, 1.0
    tail = sum(math.comb(n, i) for i in range(min(n10, n01) + 1)) / 2**n
    return n10, n01, min(1.0, 2 * tail)


def paired_diff(a: dict[int, int], b: dict[int, int]) -> tuple[float, float, float]:
    """Mean of b - a over seeds with a 95% Wald interval."""
    d = [b[s] - a[s] for s in a]
    m = sum(d) / len(d)
    var = sum((x - m) ** 2 for x in d) / (len(d) - 1)
    half = 1.96 * math.sqrt(var / len(d))
    return m, m - half, m + half


def holm(ps: list[float]) -> list[float]:
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj = [0.0] * len(ps)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = running
    return adj


def describe(rows: Rows) -> str:
    parts = []
    for name, col in DESC_KEYS.items():
        xs = [float(r[col]) for r in rows.values() if r.get(col) not in (None, "")]
        parts.append(f"{name} {sum(xs) / len(xs):.3g}" if xs else f"{name} -")
    return " ".join(parts)


def compare(family: str, tests: list[tuple[str, Rows, Rows]]) -> None:
    results = []
    for label, base, new in tests:
        if set(base) != SEEDS or set(new) != SEEDS:
            raise SystemExit(f"{label}: seeds are not 200-249 in both arms")
        a = {s: int(r["success"]) for s, r in base.items()}
        b = {s: int(new[s]["success"]) for s in a}
        results.append((label, a, b, mcnemar(a, b), paired_diff(a, b), base, new))
    adjusted = holm([r[3][2] for r in results])
    for (label, a, b, (n10, n01, p), (m, lo, hi), base, new), p_adj in zip(results, adjusted,
                                                                              strict=True):
        verdict = "SIG" if p_adj < 0.05 else "ns"
        print(f"[{family}] {label:<32} base {sum(a.values()) / 50:.2f} "
              f"new {sum(b.values()) / 50:.2f} diff {m:+.2f} [{lo:+.2f}, {hi:+.2f}] "
              f"discordant {n10}/{n01} p={p:.3g} holm={p_adj:.3g} {verdict}")
        print(f"      base: {describe(base)}")
        print(f"      new:  {describe(new)}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("results", type=Path)
    p.add_argument("families", help="comma-separated subset of A,B,C,D")
    args = p.parse_args()
    new_dir: Path = args.results
    families = set(args.families.split(","))

    repro = load(new_dir / "inflight_repro_rh_500ms_wait.csv")
    ref = load(CURVE / "aloha_curve_receding_horizon_500ms.csv")
    bad = [(s, k) for s in ref for k in REPRO_KEYS if ref[s][k] != repro.get(s, {}).get(k)]
    print(f"reproduction: {len(ref)} seeds, {len(bad)} mismatches")
    if bad:
        raise SystemExit(f"reproduction failed, nothing interpreted: {bad[:5]}")

    if "A" in families:
        compare("A", [(f"{s} supersede vs wait {lat}ms",
                       load(CURVE / f"aloha_curve_{NAMES[s]}_{lat}ms.csv"),
                       load(new_dir / f"inflight_A_{s}_{lat}ms_supersede.csv"))
                      for s in ("rh", "te", "lab") for lat in (500, 800)])
    if "B" in families:
        compare("B", [(f"{s} {pol} vs wait (lognormal)",
                       load(JITTER / f"aloha_jitter_{NAMES[s]}_500ms_cv0.5.csv"),
                       load(new_dir / f"inflight_B_{s}_500ms_cv0.5_{pol}.csv"))
                      for s in ("rh", "te", "lab") for pol in ("supersede", "cancel")])
    if "C" in families:
        compare("C", [(f"{s} ar1 vs lognormal",
                       load(JITTER / f"aloha_jitter_{NAMES[s]}_500ms_cv0.5.csv"),
                       load(new_dir / f"inflight_C_{s}_500ms_ar1.csv"))
                      for s in ("ol", "rh", "te", "lab")])
    if "D" in families:
        compare("D", [(f"{s} k10 supersede vs wait",
                       load(new_dir / f"inflight_D_{s}_k10_500ms_wait.csv"),
                       load(new_dir / f"inflight_D_{s}_k10_500ms_supersede.csv"))
                      for s in ("rh", "te", "lab")])


if __name__ == "__main__":
    main()
