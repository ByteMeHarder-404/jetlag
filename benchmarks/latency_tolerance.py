"""How slow can inference be before the robot becomes unreliable?

    python benchmarks/latency_tolerance.py --curve 'results/aloha_curve_*.csv' \\
        [--jitter 'results/aloha_jitter_*.csv'] [--out-dir benchmarks/figures]

Thresholds and tests were fixed before the curve data were collected.
Nothing here is a free parameter:

* **tau = 0.80** absolute, and **tau_rel = 0.90 x the strategy's own success at
  0 ms**. Both always reported.
* **L_max** = the largest grid latency at which a monotone non-increasing
  (isotonic) fit of success is >= tau. Reported as "below tau at 0 ms" or
  ">= the largest latency tested" rather than extrapolated. No interpolation:
  the resolution is the grid.
* **Interval:** 2000 bootstrap resamples of episodes within each cell, refit,
  95% percentile interval.
* **Conservative L_max:** the largest L with the Wilson 95% lower bound >= tau
  at every grid latency up to L.
* **Jitter:** each jittered cell against its constant-latency twin on the same
  seeds, exact McNemar test on the paired outcomes, Holm-corrected.

Why isotonic: success is noisy and need not fall monotonically in a finite
sample (blending went 0.90 -> 0.95 -> 0.80 at n = 20), but the quantity being
estimated - success as a function of delay - should not rise with delay. The
fit pools adjacent cells that violate that, rather than letting one lucky cell
define the tolerance.
"""

from __future__ import annotations

import argparse
import csv
import glob
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

# Runnable as a plain script, like the other benchmarks, without installing.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from jetlag.analysis import (  # noqa: E402, F401 - re-exported for tests and callers
    BELOW,
    conservative_l_max,
    holm,
    isotonic_decreasing,
    l_max,
    mcnemar_exact,
    wilson,
)
from jetlag.analysis import format_interval as interval  # noqa: E402

TAU = 0.80
TAU_REL = 0.90
BOOTSTRAP = 2000
LABELS = {
    "open_loop": "open loop",
    "receding_horizon": "receding horizon",
    "temporal_ensemble": "temporal ensemble",
    "latency_aware_blend": "latency-aware blend",
    "lerobot_aligned": "LeRobot aligned merge",
}


# --------------------------------------------------------------------------- data


def read(patterns: list[str]) -> list[dict]:
    rows = []
    for pattern in patterns:
        for name in sorted(glob.glob(pattern)):
            with open(name, newline="", encoding="utf-8") as fh:
                rows += list(csv.DictReader(fh))
    return rows


def cells(rows: list[dict], cv: float | None = None) -> dict:
    """{strategy: {latency_ms: {seed: success}}}, optionally for one latency_cv."""
    out: dict = defaultdict(lambda: defaultdict(dict))
    for r in rows:
        if cv is not None and float(r.get("latency_cv") or 0.0) != cv:
            continue
        out[r["strategy"]][float(r["latency_ms"])][int(r["seed"])] = int(r["success"])
    return out


# --------------------------------------------------------------------------- analysis


def fmt(v) -> str:
    return v if isinstance(v, str) else f"{v:g} ms"


def tolerance(curve: dict, rng: np.random.Generator) -> list[dict]:
    results = []
    for strategy in [s for s in LABELS if s in curve] + sorted(set(curve) - set(LABELS)):
        by_lat = curve[strategy]
        lats = np.asarray(sorted(by_lat))
        n = np.asarray([len(by_lat[lat]) for lat in lats])
        k = np.asarray([sum(by_lat[lat].values()) for lat in lats])
        p = k / n
        fit = isotonic_decreasing(p, n)
        tau_rel = TAU_REL * p[0] if lats[0] == 0 else math.nan

        boot_abs, boot_rel = [], []
        for _ in range(BOOTSTRAP):
            kb = rng.binomial(n, p)
            pb = kb / n
            fb = isotonic_decreasing(pb, n)
            boot_abs.append(l_max(lats, fb, TAU))
            boot_rel.append(l_max(lats, fb, TAU_REL * pb[0]))

        results.append({
            "strategy": strategy, "lats": lats, "n": n, "k": k, "p": p, "fit": fit,
            "tau_rel": tau_rel,
            "abs": l_max(lats, fit, TAU), "abs_ci": interval(boot_abs),
            "abs_cons": conservative_l_max(lats, k, n, TAU),
            "rel": l_max(lats, fit, tau_rel), "rel_ci": interval(boot_rel),
            "rel_cons": conservative_l_max(lats, k, n, tau_rel),
        })
    return results


def jitter_tests(curve: dict, jitter_rows: list[dict]) -> list[dict]:
    tests = []
    cvs = sorted({float(r["latency_cv"]) for r in jitter_rows})
    for cv in cvs:
        jit = cells(jitter_rows, cv)
        for strategy in [s for s in LABELS if s in jit]:
            for lat in sorted(jit[strategy]):
                twin = curve.get(strategy, {}).get(lat, {})
                seeds = sorted(set(jit[strategy][lat]) & set(twin))
                if not seeds:
                    continue
                const = [twin[s] for s in seeds]
                jitt = [jit[strategy][lat][s] for s in seeds]
                b = sum(1 for c, j in zip(const, jitt, strict=True) if c == 1 and j == 0)
                c = sum(1 for cc, j in zip(const, jitt, strict=True) if cc == 0 and j == 1)
                tests.append({
                    "strategy": strategy, "lat": lat, "cv": cv, "n": len(seeds),
                    "const": float(np.mean(const)), "jitter": float(np.mean(jitt)),
                    "lost": b, "gained": c, "p": mcnemar_exact(b, c),
                })
    for t, adj in zip(tests, holm([t["p"] for t in tests]), strict=True):
        t["p_holm"] = adj
    return tests


# --------------------------------------------------------------------------- output


def write_markdown(results, tests, out: Path) -> None:
    lines = ["# Latency tolerance", "",
             f"tau = {TAU:.2f} absolute; tau_rel = {TAU_REL:.2f} x the strategy's own success "
             "at 0 ms, fixed before data collection.", "",
             "## L_max", "",
             "| strategy | L_max (tau 0.80) | 95% interval | conservative | "
             "L_max (tau_rel) | 95% interval | conservative |",
             "|---|---|---|---|---|---|---|"]
    for r in results:
        rel_label = f"{fmt(r['rel'])} (tau_rel {r['tau_rel']:.2f})"
        lines.append(f"| {LABELS.get(r['strategy'], r['strategy'])} | {fmt(r['abs'])} | "
                     f"{r['abs_ci']} | {fmt(r['abs_cons'])} | {rel_label} | "
                     f"{r['rel_ci']} | {fmt(r['rel_cons'])} |")
    lines += ["", "## Success by latency", "",
              "Observed success [Wilson 95%], and the isotonic fit used for L_max.", ""]
    lats = results[0]["lats"] if results else []
    lines.append("| strategy | " + " | ".join(f"{lat:g} ms" for lat in lats) + " |")
    lines.append("|---" * (len(lats) + 1) + "|")
    for r in results:
        cells_ = []
        for p_, k_, n_, f_ in zip(r["p"], r["k"], r["n"], r["fit"], strict=True):
            lo, hi = wilson(int(k_), int(n_))
            cells_.append(f"{p_:.2f} [{lo:.2f}, {hi:.2f}] fit {f_:.2f}")
        lines.append(f"| {LABELS.get(r['strategy'], r['strategy'])} | " + " | ".join(cells_) + " |")
    if tests:
        lines += ["", "## Jitter against constant latency, same seeds", "",
                  "Exact McNemar on paired outcomes; p Holm-corrected across all rows.", "",
                  "| strategy | mean | cv | n | constant | jittered | lost | gained "
                  "| p | p (Holm) |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for t in tests:
            lines.append(
                f"| {LABELS.get(t['strategy'], t['strategy'])} | {t['lat']:g} ms | {t['cv']:g} | "
                f"{t['n']} | {t['const']:.2f} | {t['jitter']:.2f} | {t['lost']} | {t['gained']} | "
                f"{t['p']:.4f} | {t['p_holm']:.4f} |")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out}")


def plot(results, out_dir: Path, name: str,
         title: str = "How slow can inference be? ACT on ALOHA, n = 50 per point",
         relative: bool = False) -> None:
    """``relative``: label each strategy with its L_max at tau_rel (0.9 x its own
    0 ms success) and draw no absolute tau line, for tasks where 0.80 is out of reach."""
    import matplotlib  # noqa: PLC0415

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415
    from plot import PALETTE  # noqa: PLC0415 - one palette for every figure

    for mode in ("light", "dark"):
        c = PALETTE[mode]
        fig, ax = plt.subplots(figsize=(8.5, 4.8), constrained_layout=True)
        fig.patch.set_facecolor(c["surface"])
        ax.set_facecolor(c["surface"])
        for r in results:
            colour = c.get(r["strategy"], c["text"])
            lo_hi = [wilson(int(k), int(n)) for k, n in zip(r["k"], r["n"], strict=True)]
            ax.fill_between(r["lats"], [a for a, _ in lo_hi], [b for _, b in lo_hi],
                            color=colour, alpha=0.12, linewidth=0)
            ax.plot(r["lats"], r["p"], "o", color=colour, markersize=4, alpha=0.8)
            ax.plot(r["lats"], r["fit"], "-", color=colour, linewidth=2,
                    label=(f"{LABELS.get(r['strategy'], r['strategy'])}: L_max "
                           + (f"{fmt(r['rel'])} (tau_rel {r['tau_rel']:.2f})" if relative
                              else fmt(r['abs']))))
        if not relative:
            ax.axhline(TAU, color=c["muted"], linestyle="--", linewidth=1)
            ax.annotate(f"tau = {TAU:.2f}", xy=(0.995, TAU), xycoords=("axes fraction", "data"),
                        ha="right", va="bottom", color=c["muted"], fontsize=9)
        ax.set_ylim(-0.03, 1.03)
        ax.set_xlabel("inference latency (ms)", color=c["muted"])
        ax.set_ylabel("task success (dots: observed; line: isotonic fit)", color=c["muted"])
        ax.set_title(title, color=c["text"], loc="left")
        ax.grid(True, color=c["grid"], linewidth=0.8)
        ax.tick_params(colors=c["muted"])
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(c["grid"])
        legend = ax.legend(frameon=False, fontsize=9, loc="lower left")
        for text in legend.get_texts():
            text.set_color(c["text"])
        suffix = "" if mode == "light" else "-dark"
        path = out_dir / f"{name}{suffix}.png"
        fig.savefig(path, dpi=200, facecolor=c["surface"])
        plt.close(fig)
        print(f"wrote {path}")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--curve", nargs="+", required=True, help="CSV paths or globs")
    p.add_argument("--jitter", nargs="*", default=[])
    p.add_argument("--out-dir", default="benchmarks/figures")
    p.add_argument("--name", default="aloha_latency_tolerance")
    p.add_argument("--seed", type=int, default=0, help="bootstrap seed")
    args = p.parse_args()

    curve_rows = read(args.curve)
    if not curve_rows:
        raise SystemExit("no curve rows found")
    curve = cells(curve_rows, cv=0.0)
    results = tolerance(curve, np.random.default_rng(args.seed))
    tests = jitter_tests(curve, read(args.jitter)) if args.jitter else []

    out_dir = Path(args.out_dir)
    write_markdown(results, tests, out_dir / f"{args.name}.md")
    try:
        plot(results, out_dir, args.name)
    except ImportError:
        print("matplotlib not installed; table only")
    for r in results:
        print(f"{r['strategy']:<20} L_max(0.80)={fmt(r['abs']):<20} {r['abs_ci']:<16} "
              f"conservative={fmt(r['abs_cons'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
