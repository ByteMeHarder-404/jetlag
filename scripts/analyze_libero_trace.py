"""SmolVLA on LIBERO-Spatial under a measured latency trace: does any baseline beat
receding horizon?

The experiment replays ``trace:builtin=smolvla-libero-t4`` (SmolVLA's own
round-trip times on a Tesla T4, mean 542 ms) in sequential mode, so each
episode seed starts the trace at the same point for every strategy. Four
baselines, k = 10, blend window 10, seeds 200-249, the same episodes as
``libero/v1``. Receding horizon with k = 10 is LeRobot's own loop: replan every
10 steps and wait for the answer.

Analysis, fixed before the runs:

- Primary family, three tests: open loop, temporal ensemble and latency-aware
  blend each against receding horizon on success, paired by seed. Exact
  McNemar test (two-sided), Holm correction across the three, alpha 0.05.
- Success rates are shown with Wilson 95% intervals. Jerk is reported, not
  tested.
- Nothing is judged unless every strategy has all 50 seeds.

Usage::

    python scripts/analyze_libero_trace.py benchmarks/results/libero_trace [--json out.json]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

from jetlag.analysis import holm, mcnemar_exact, wilson
from jetlag.results import Episode, load_episodes

SEEDS = range(200, 250)
REFERENCE = "receding_horizon"
CHALLENGERS = ("open_loop", "temporal_ensemble", "latency_aware_blend")
ALPHA = 0.05
K = WINDOW = 10


def trace_episodes(episodes: list[Episode]) -> dict[str, dict[int, Episode]]:
    """Episodes of this experiment, by strategy and seed. Other runs are ignored."""
    out: dict[str, dict[int, Episode]] = {}
    for ep in episodes:
        if (ep.backend == "libero" and ep.latency_model.startswith("trace(")
                and ep.k == K and ep.window == WINDOW and ep.seed in SEEDS
                and ep.strategy in (REFERENCE, *CHALLENGERS)):
            out.setdefault(ep.strategy, {})[ep.seed] = ep
    return out


def analyze(by_strategy: dict[str, dict[int, Episode]]) -> dict:
    strategies = (REFERENCE, *CHALLENGERS)
    missing = {s: sorted(set(SEEDS) - set(by_strategy.get(s, {}))) for s in strategies}
    summary = {}
    for s in strategies:
        eps = list(by_strategy.get(s, {}).values())
        k, n = sum(e.success for e in eps), len(eps)
        jerks = [e.jerk for e in eps if not math.isnan(e.jerk)]
        lat = [e.realized_latency_ms for e in eps if not math.isnan(e.realized_latency_ms)]
        summary[s] = {"success": k, "n": n, "rate": k / n if n else math.nan,
                      "wilson": list(wilson(k, n)) if n else [math.nan, math.nan],
                      "mean_jerk": sum(jerks) / len(jerks) if jerks else math.nan,
                      "mean_latency_ms": sum(lat) / len(lat) if lat else math.nan}
    result: dict = {"seeds": [SEEDS.start, SEEDS.stop - 1], "summary": summary,
                    "missing": {s: m for s, m in missing.items() if m}}
    if result["missing"]:
        result["verdict"] = "NOT JUDGED (incomplete)"
        return result
    ref = by_strategy[REFERENCE]
    tests = []
    for s in CHALLENGERS:
        other = by_strategy[s]
        b = sum(1 for seed in SEEDS if other[seed].success and not ref[seed].success)
        c = sum(1 for seed in SEEDS if ref[seed].success and not other[seed].success)
        tests.append({"strategy": s, "against": REFERENCE, "only_strategy": b,
                      "only_reference": c, "p": mcnemar_exact(b, c)})
    for t, adj in zip(tests, holm([t["p"] for t in tests]), strict=True):
        t["p_holm"] = adj
        t["significant"] = adj < ALPHA
        t["direction"] = ("better" if t["only_strategy"] > t["only_reference"] else
                          "worse" if t["only_strategy"] < t["only_reference"] else "equal")
    result["tests"] = tests
    winners = [t["strategy"] for t in tests if t["significant"] and t["direction"] == "better"]
    losers = [t["strategy"] for t in tests if t["significant"] and t["direction"] == "worse"]
    result["verdict"] = (
        f"beats receding horizon: {', '.join(winners)}" if winners else
        "no baseline beats receding horizon")
    if losers:
        result["verdict"] += f"; worse than receding horizon: {', '.join(losers)}"
    return result


def report(result: dict) -> str:
    lines = [f"SmolVLA / LIBERO-Spatial under trace smolvla-libero-t4, seeds "
             f"{result['seeds'][0]}-{result['seeds'][1]}", ""]
    lines.append(f"{'strategy':<22}{'success':>10}  {'Wilson 95%':<16}{'mean jerk':>12}"
                 f"{'latency ms':>12}")
    for s, v in result["summary"].items():
        lo, hi = v["wilson"]
        lines.append(f"{s:<22}{v['success']:>4}/{v['n']:<5}  [{lo:.2f}, {hi:.2f}]    "
                     f"{v['mean_jerk']:>12.1f}{v['mean_latency_ms']:>12.1f}")
    if result["missing"]:
        lines.append("")
        for s, m in result["missing"].items():
            lines.append(f"missing {s}: {len(m)} seeds (first {m[:5]})")
    for t in result.get("tests", []):
        if t is result["tests"][0]:
            lines += ["", "primary family (exact McNemar, Holm over 3):"]
        lines.append(f"  {t['strategy']:<22} vs receding horizon: {t['only_strategy']} seeds only "
                     f"it succeeded, {t['only_reference']} only receding horizon; p = "
                     f"{t['p']:.3g}, Holm {t['p_holm']:.3g}"
                     f"{' (significant, ' + t['direction'] + ')' if t['significant'] else ''}")
    lines += ["", f"verdict: {result['verdict']}"]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("results", nargs="+", type=Path)
    ap.add_argument("--json", type=Path, default=None)
    args = ap.parse_args(argv)
    result = analyze(trace_episodes(load_episodes([str(p) for p in args.results])))
    print(report(result))
    if args.json:
        args.json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return 1 if result["missing"] else 0


if __name__ == "__main__":
    sys.exit(main())
