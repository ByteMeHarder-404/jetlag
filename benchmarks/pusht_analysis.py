"""Push-T (Diffusion Policy) benchmark analysis.

    python benchmarks/pusht_analysis.py

Tests and thresholds were fixed before any Push-T episode was run:

* **Validation.** Receding horizon ``k = 8`` at 0 ms (LeRobot's own protocol),
  seeds 0-99: the Wilson 95% interval must contain the published 0.654. If it
  does not, nothing below is reported.
* **Primary family.** The 6 pairwise contrasts of open loop, receding horizon,
  temporal ensemble and latency-aware blend at 0, 200 and 500 ms: 18 exact
  McNemar tests on paired seeds (200-249), Holm.
* **Secondary family.** LeRobot's aligned merge against blend and against
  receding horizon at every latency: 16 exact McNemar tests, Holm.
* **L_max** as for ALOHA. tau_rel (0.9 x own 0 ms success) is primary.
"""

from __future__ import annotations

import csv
import glob
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from latency_tolerance import LABELS, cells, fmt, plot, tolerance  # noqa: E402

from jetlag.analysis import holm, mcnemar_exact, wilson  # noqa: E402

RESULTS = HERE / "results" / "pusht"
PUBLISHED = 0.654
MAIN = ["open_loop", "receding_horizon", "temporal_ensemble", "latency_aware_blend"]
PRIMARY_LATENCIES = (0.0, 200.0, 500.0)


def read(pattern: str) -> list[dict]:
    rows = []
    for name in sorted(glob.glob(str(RESULTS / pattern))):
        with open(name, newline="", encoding="utf-8") as fh:
            rows += list(csv.DictReader(fh))
    return rows


def paired(a: dict, b: dict):
    seeds = sorted(set(a) & set(b))
    a_only = sum(1 for s in seeds if a[s] and not b[s])
    b_only = sum(1 for s in seeds if b[s] and not a[s])
    return a_only, b_only, mcnemar_exact(a_only, b_only), len(seeds)


def label(s: str) -> str:
    return LABELS.get(s, s)


def main() -> int:
    lines = ["# Push-T: Diffusion Policy under latency", "",
             "Tests and thresholds fixed before data collection. "
             "`lerobot/diffusion_pusht` @ `046fc281`, 10 Hz (1 tick = 100 ms), "
             "chunk 15, k = 8.", ""]

    adm = read("pusht_admission_*.csv")
    if not adm:
        raise SystemExit("no admission cell; nothing may be reported")
    k = sum(int(r["success"]) for r in adm)
    lo, hi = wilson(k, len(adm))
    admitted = lo <= PUBLISHED <= hi
    lines += ["## Validation", "",
              f"Receding horizon k = 8 at 0 ms (LeRobot's protocol), seeds 0-{len(adm) - 1}: "
              f"**{k}/{len(adm)} = {k / len(adm):.2f} [{lo:.2f}, {hi:.2f}]** against the "
              f"published {PUBLISHED}. {'Passes.' if admitted else 'FAILS.'}", ""]
    if not admitted:
        print("\n".join(lines))
        print("Admission failed: per the plan, no benchmark result is reported.")
        return 1

    rows = [r for r in read("pusht_*ms.csv") if not r.get("seed", "").startswith("#")]
    rows = [r for r in rows if 200 <= int(r["seed"]) <= 249]
    curve = cells(rows, cv=0.0)
    lats = sorted({lat for s in curve.values() for lat in s})

    lines += ["## Success by latency (n = 50 each, seeds 200-249)", "",
              "| strategy | " + " | ".join(f"{lat:g} ms" for lat in lats) + " |",
              "|---" * (len(lats) + 1) + "|"]
    order = [s for s in [*MAIN, "lerobot_aligned"] if s in curve]
    for s in order:
        lines.append(f"| {label(s)} | " + " | ".join(
            f"{np.mean(list(curve[s][lat].values())):.2f}" if lat in curve[s] else "-"
            for lat in lats) + " |")
    lines += ["", "Mean jerk and seam (pixel units), not tested:", "",
              "| strategy | " + " | ".join(f"{lat:g} ms" for lat in lats) + " |",
              "|---" * (len(lats) + 1) + "|"]
    for s in order:
        cell_txt = []
        for lat in lats:
            sel = [r for r in rows if r["strategy"] == s and float(r["latency_ms"]) == lat]
            cell_txt.append(f"{np.mean([float(r['jerk']) for r in sel]):.0f} / "
                            f"{np.mean([float(r['mean_boundary_jump']) for r in sel]):.2f}"
                            if sel else "-")
        lines.append(f"| {label(s)} | " + " | ".join(cell_txt) + " |")

    # Primary family.
    tests = []
    for lat in PRIMARY_LATENCIES:
        for a, b in combinations(MAIN, 2):
            if lat in curve.get(a, {}) and lat in curve.get(b, {}):
                a_only, b_only, p, n = paired(curve[a][lat], curve[b][lat])
                diff = (np.mean(list(curve[b][lat].values()))
                        - np.mean(list(curve[a][lat].values())))
                tests.append((lat, a, b, diff, a_only, b_only, p, n))
    lines += ["", "## Primary family: pairwise, exact McNemar, Holm over "
              f"{len(tests)}", "",
              "| latency | A | B | B - A | A only | B only | p | p (Holm) |",
              "|---|---|---|---|---|---|---|---|"]
    for t, p_adj in zip(tests, holm([t[6] for t in tests]), strict=True):
        mark = " **" if p_adj < 0.05 else ""
        lines.append(f"| {t[0]:g} ms | {label(t[1])} | {label(t[2])} | {t[3]:+.2f}{mark} | "
                     f"{t[4]} | {t[5]} | {t[6]:.4f} | {p_adj:.4f} |")

    # Secondary family.
    sec = []
    for lat in lats:
        for other in ("latency_aware_blend", "receding_horizon"):
            if lat in curve.get("lerobot_aligned", {}) and lat in curve.get(other, {}):
                a_only, b_only, p, n = paired(curve[other][lat], curve["lerobot_aligned"][lat])
                diff = (np.mean(list(curve["lerobot_aligned"][lat].values()))
                        - np.mean(list(curve[other][lat].values())))
                sec.append((lat, other, diff, a_only, b_only, p))
    if sec:
        lines += ["", f"## Secondary family: LeRobot's merge, Holm over {len(sec)}", "",
                  "| latency | against | LeRobot - other | other only | LeRobot only "
                  "| p | p (Holm) |",
                  "|---|---|---|---|---|---|---|"]
        for t, p_adj in zip(sec, holm([t[5] for t in sec]), strict=True):
            lines.append(f"| {t[0]:g} ms | {label(t[1])} | {t[2]:+.2f} | {t[3]} | {t[4]} | "
                         f"{t[5]:.4f} | {p_adj:.4f} |")

    # L_max.
    results = tolerance(curve, np.random.default_rng(0))
    lines += ["", "## L_max", "",
              "tau_rel = 0.9 x own 0 ms success is primary; tau = 0.80 is above the checkpoint's "
              "published 0.654 and reported only for completeness.", "",
              "| strategy | L_max (tau_rel) | 95% interval | L_max (0.80) |", "|---|---|---|---|"]
    for r in results:
        lines.append(f"| {label(r['strategy'])} | {fmt(r['rel'])} (tau_rel {r['tau_rel']:.2f}) | "
                     f"{r['rel_ci']} | {fmt(r['abs'])} |")

    out = HERE / "figures" / "pusht.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"wrote {out}")
    try:
        plot(results, HERE / "figures", "pusht_latency_tolerance",
             title="Diffusion Policy on Push-T, n = 50 per point", relative=True)
    except ImportError:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
