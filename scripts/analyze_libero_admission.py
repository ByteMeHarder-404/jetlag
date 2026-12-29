"""Admission of SmolVLA on LIBERO-Spatial against LeRobot's own evaluator.

No published success rate describes the pinned checkpoint, so jetlag is checked
against a reference measured with LeRobot's ``lerobot-eval`` on the same
checkpoint, horizon, control rate and control mode.

Rule, fixed before the runs: jetlag's receding horizon (k = 10, 0 ms) on 100
seeds and the reference's 100 episodes (10 per task) are compared with a
two-sided Fisher exact test. Admitted if p >= 0.05, every seed is present and
the reference has at least 100 episodes. If the reference produced no number,
nothing is admitted.

Usage::

    python scripts/analyze_libero_admission.py RESULTS_DIR [--reference DIR]
        [--seeds 300-399] [--pattern 'validation_s*.csv']

RESULTS_DIR holds the jetlag CSVs; the reference defaults to
``RESULTS_DIR/libero_reference``. The defaults read ``libero/v1``'s published
validation run in ``benchmarks/results/libero/validation``.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

ALPHA = 0.05


def wilson(k: int, n: int) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    z = 1.96
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def fisher_two_sided(a: int, n1: int, b: int, n2: int) -> float:
    """Two-sided Fisher exact p for successes a/n1 against b/n2."""
    total, k = n1 + n2, a + b

    def prob(x: int) -> float:
        return math.comb(n1, x) * math.comb(n2, k - x) / math.comb(total, k)

    observed = prob(a)
    lo, hi = max(0, k - n2), min(k, n1)
    return min(1.0, sum(prob(x) for x in range(lo, hi + 1) if prob(x) <= observed * (1 + 1e-9)))


def jetlag_episodes(results: Path, pattern: str = "libero_readmit_s*.csv") -> dict[int, int]:
    episodes: dict[int, int] = {}
    for path in sorted(results.glob(pattern)):
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                if row["strategy"] != "receding_horizon" or float(row["latency_ms"]) != 0.0:
                    raise SystemExit(
                        f"{path}: unexpected cell {row['strategy']} {row['latency_ms']}")
                episodes[int(row["seed"])] = int(row["success"])
    return episodes


def _walk(obj: Any):
    yield obj
    if isinstance(obj, dict):
        for value in obj.values():
            yield from _walk(value)
    elif isinstance(obj, list):
        for value in obj:
            yield from _walk(value)


def reference_counts(ref: Path) -> tuple[int, int, str] | None:
    """(successes, episodes, where it came from) from lerobot-eval's output, if any."""
    for path in sorted(ref.rglob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        per_episode = [d for d in _walk(data)
                       if isinstance(d, dict) and isinstance(d.get("success"), bool)]
        if per_episode:
            k = sum(d["success"] for d in per_episode)
            return k, len(per_episode), f"{path.name}: episodes"
        for d in _walk(data):
            if isinstance(d, dict) and "pc_success" in d and "n_episodes" in d:
                n = int(d["n_episodes"])
                return round(float(d["pc_success"]) * n / 100), n, f"{path.name}: pc_success"
    for path in sorted(ref.rglob("*.txt")):
        text = path.read_text(encoding="utf-8", errors="replace")
        found = re.findall(r"'pc_success':\s*([0-9.]+).*?'n_episodes':\s*([0-9]+)", text, re.S)
        if found:
            pc, n = found[-1]
            return round(float(pc) * int(n) / 100), int(n), f"{path.name}: log"
    return None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("results", type=Path)
    ap.add_argument("--reference", type=Path, default=None)
    ap.add_argument("--seeds", default="300-399", help="inclusive range, e.g. 300-399")
    ap.add_argument("--pattern", default="validation_s*.csv")
    args = ap.parse_args(argv)

    first, last = (int(x) for x in args.seeds.split("-"))
    seeds = set(range(first, last + 1))
    jet = jetlag_episodes(args.results, args.pattern)
    missing = seeds - set(jet)
    k_j, n_j = sum(jet[s] for s in seeds & set(jet)), len(seeds & set(jet))
    lo, hi = wilson(k_j, n_j)
    print(f"jetlag: receding horizon k=10, 0 ms, seeds {first}-{last}: {k_j}/{n_j} "
          f"= {k_j / max(n_j, 1):.3f}, Wilson [{lo:.3f}, {hi:.3f}]")
    if missing:
        print(f"  missing seeds: {len(missing)} (first {sorted(missing)[:5]})")

    found = reference_counts(args.reference or args.results / "libero_reference")
    if found is None:
        print("reference: no lerobot-eval result found. NOT ADMITTED (no reference).")
        return 1
    k_r, n_r, where = found
    rlo, rhi = wilson(k_r, n_r)
    print(f"reference: lerobot-eval {k_r}/{n_r} = {k_r / n_r:.3f}, Wilson [{rlo:.3f}, {rhi:.3f}]"
          f"  ({where})")
    p = fisher_two_sided(k_j, n_j, k_r, n_r)
    verdict = "ADMITTED" if p >= ALPHA and not missing and n_r >= 100 else "NOT ADMITTED"
    print(f"Fisher exact two-sided p = {p:.3g}; {verdict}")
    if verdict == "ADMITTED":
        print(f"libero/v1 reference to record: LIBERO_REFERENCE = {k_r / n_r:.4g}")
    return 0 if verdict == "ADMITTED" else 1


if __name__ == "__main__":
    sys.exit(main())
