"""The receding-horizon cliff and LeRobot's merge, on ACT/ALOHA.

    python benchmarks/receding_horizon_analysis.py

Tests and thresholds were fixed before the data were collected. Every
experimental cell is paired with a
"twin" from the latency curve: the same seeds (200-249), constant latency,
``k = 20``, no request delay.

* **Replan interval** - receding horizon at k = 10 and k = 30 across 0-1000 ms. A
  timing lock predicts the largest single-step drop moves with k: 100->200 ms for
  k = 10, 500->600 ms for k = 30. The k = 20 curve's drop was 300->400 ms.
* **Request delay** - receding horizon at 300-600 ms with a random 0-10 tick wait before
  each request, and with a fixed 5-tick wait as the control; blend at 400 and
  500 ms with the random wait. Exact McNemar against the twin, Holm.
* **LeRobot's merge** - LeRobot's aligned merge, three settings, five latencies, each
  against latency-aware blending and against receding horizon (LeRobot's default) on the
  same seeds. Exact McNemar, Holm over all comparisons.
"""

from __future__ import annotations

import csv
import glob
import math
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from jetlag.analysis import holm, mcnemar_exact, wilson  # noqa: E402

RESULTS = Path(__file__).resolve().parent / "results"


def load(pattern: str) -> list[dict]:
    rows = []
    for name in sorted(glob.glob(str(RESULTS / pattern))):
        with open(name, newline="", encoding="utf-8") as fh:
            rows += list(csv.DictReader(fh))
    return rows


def by_seed(rows) -> dict[int, int]:
    return {int(r["seed"]): int(r["success"]) for r in rows}


def mean(rows, key):
    vals = [float(r[key]) for r in rows]
    return sum(vals) / len(vals) if vals else math.nan


def paired(a: dict, b: dict) -> tuple[int, int, float, int]:
    """(b lost relative to a, b gained, McNemar p, n) on shared seeds."""
    seeds = sorted(set(a) & set(b))
    lost = sum(1 for s in seeds if a[s] and not b[s])
    gained = sum(1 for s in seeds if b[s] and not a[s])
    return lost, gained, mcnemar_exact(lost, gained), len(seeds)


def two_prop_p(k1, n1, k2, n2) -> float:
    p = (k1 + k2) / (n1 + n2)
    if p in (0, 1):
        return 1.0
    z = (k1 / n1 - k2 / n2) / math.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))
    return math.erfc(abs(z) / math.sqrt(2))


def twin(strategy: str, latency: float) -> list[dict]:
    return [r for r in load(f"aloha_curve/aloha_curve_{strategy}_{int(latency)}ms.csv")]


def curve_of(rows) -> dict[float, list[dict]]:
    out = defaultdict(list)
    for r in rows:
        out[float(r["latency_ms"])].append(r)
    return dict(sorted(out.items()))


def largest_drop(curve: dict[float, list[dict]]):
    lats = list(curve)
    rates = [sum(int(r["success"]) for r in curve[lat]) / len(curve[lat]) for lat in lats]
    drops = [(rates[i] - rates[i + 1], lats[i], lats[i + 1]) for i in range(len(lats) - 1)]
    return max(drops), dict(zip(lats, rates, strict=True))


def e1(lines: list[str]) -> None:
    lines += ["## Does the cliff move with the replan interval k?", ""]
    k20 = curve_of(load("aloha_curve/aloha_curve_receding_horizon_*ms.csv"))
    curves = {20: k20}
    for k in (10, 30):
        rows = load(f"receding_horizon/rh_k{k}_rh_*ms.csv")
        if rows:
            curves[k] = curve_of(rows)
    lats = sorted({lat for c in curves.values() for lat in c})
    lines.append("| k | " + " | ".join(f"{lat:g}" for lat in lats) + " | largest drop |")
    lines.append("|---" * (len(lats) + 2) + "|")
    predicted = {10: (100.0, 200.0), 20: (300.0, 400.0), 30: (500.0, 600.0)}
    tests = []
    for k, c in sorted(curves.items()):
        (drop, lo, hi), rates = largest_drop(c)
        cells = [f"{rates[lat]:.2f}" if lat in rates else "-" for lat in lats]
        lines.append(f"| {k} | " + " | ".join(cells) + f" | {lo:g} -> {hi:g} ms ({drop:+.2f}) |")
        if k != 20:
            a, b = predicted[k]
            if a in c and b in c:
                ka, na = sum(int(r["success"]) for r in c[a]), len(c[a])
                kb, nb = sum(int(r["success"]) for r in c[b]), len(c[b])
                tests.append((k, a, b, ka / na - kb / nb, two_prop_p(ka, na, kb, nb),
                              (lo, hi) == (a, b)))
    if tests:
        adjusted = holm([t[4] for t in tests])
        lines += ["", "Step predicted by a timing lock, tested "
                  "(two-proportion, Holm over the k values):",
                  "",
                  "| k | predicted step | drop there | p (Holm) | largest drop is there? |",
                  "|---|---|---|---|---|"]
        for t, p in zip(tests, adjusted, strict=True):
            lines.append(f"| {t[0]} | {t[1]:g} -> {t[2]:g} ms | {t[3]:+.2f} | {p:.4f} | "
                         f"{'yes' if t[5] else 'no'} |")
    lines.append("")


def e2(lines: list[str]) -> None:
    lines += ["## Does a wait before each request rescue receding horizon?", "",
              "Each cell against its twin (same seeds, no wait). Exact McNemar, Holm over the "
              "receding-horizon cells; blend reported separately.", "",
              "| strategy | wait | latency | twin | with wait | lost | gained | p | p (Holm) |",
              "|---|---|---|---|---|---|---|---|---|"]
    rh, blend = [], []
    for kind, label in (("rand", "random 0-10"), ("fixed", "fixed 5")):
        for strategy, short in (("receding_horizon", "rh"), ("latency_aware_blend", "blend")):
            pattern = f"receding_horizon/rh_delay_{kind}_{short}_*ms.csv"
            for f in sorted(glob.glob(str(RESULTS / pattern))):
                rows = load(f"receding_horizon/{Path(f).name}")
                lat = float(rows[0]["latency_ms"])
                base = twin(strategy, lat)
                if not base:
                    continue
                lost, gained, p, n = paired(by_seed(base), by_seed(rows))
                entry = (strategy, label, lat, sum(by_seed(base).values()) / len(base),
                         sum(by_seed(rows).values()) / len(rows), lost, gained, p)
                (rh if strategy == "receding_horizon" else blend).append(entry)
    for group in (rh, blend):
        if not group:
            continue
        adjusted = holm([e[7] for e in group])
        for e, p_adj in sorted(zip(group, adjusted, strict=True), key=lambda x: (x[0][1], x[0][2])):
            lines.append(f"| {e[0]} | {e[1]} | {e[2]:g} ms | {e[3]:.2f} | {e[4]:.2f} | {e[5]} | "
                         f"{e[6]} | {e[7]:.4f} | {p_adj:.4f} |")
    lines.append("")


def e3(lines: list[str]) -> None:
    lines += ["## LeRobot's aligned merge", "",
              "Each setting against latency-aware blending and against receding horizon "
              "(LeRobot's default, blend_steps = 0) on the same seeds. "
              "Exact McNemar, Holm over all comparisons.", "",
              "| setting | latency | success [95%] | jerk | seam | vs blend (Holm p) "
              "| vs receding horizon (Holm p) |",
              "|---|---|---|---|---|---|---|"]
    entries, pvals = [], []
    for f in sorted(glob.glob(str(RESULTS / "lerobot/lerobot_*ms.csv"))):
        rows = load(f"lerobot/{Path(f).name}")
        lat = float(rows[0]["latency_ms"])
        steps, weight = rows[0]["blend_steps"], rows[0]["blend_weight"]
        mine = by_seed(rows)
        comps = {}
        for other in ("latency_aware_blend", "receding_horizon"):
            base = twin(other, lat)
            if base:
                lost, gained, p, _ = paired(by_seed(base), mine)
                comps[other] = (sum(by_seed(base).values()) / len(base), p)
                pvals.append(p)
        entries.append((f"steps {steps}, w {weight}", lat, rows, comps))
    adjusted = iter(holm(pvals)) if pvals else iter(())
    for name, lat, rows, comps in sorted(entries, key=lambda e: (e[0], e[1])):
        k = sum(int(r["success"]) for r in rows)
        lo, hi = wilson(k, len(rows))
        cells = []
        for other in ("latency_aware_blend", "receding_horizon"):
            if other in comps:
                cells.append(f"{comps[other][0]:.2f}, p {next(adjusted):.4f}")
            else:
                cells.append("-")
        lines.append(f"| {name} | {lat:g} ms | {k / len(rows):.2f} [{lo:.2f}, {hi:.2f}] | "
                     f"{mean(rows, 'jerk'):.0f} | {mean(rows, 'mean_boundary_jump'):.3f} | "
                     f"{cells[0]} | {cells[1]} |")
    lines += ["", "In the comparison columns: the other strategy's success on the same seeds, "
              "then the Holm-corrected p.", ""]


def main() -> int:
    lines = ["# Receding horizon and LeRobot's merge, ACT on ALOHA", "",
             "Tests and thresholds fixed before data collection. Seeds 200-249, "
             "n = 50 per cell, paired with the latency curve's cells.", ""]
    e1(lines)
    e2(lines)
    e3(lines)
    out = Path(__file__).resolve().parent / "figures" / "receding_horizon.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
