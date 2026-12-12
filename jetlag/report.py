"""The pre-specified analysis of a benchmark protocol, for any results on disk.

    jetlag report results/mine benchmarks/results/pusht --protocol pusht/v1 --out reports/

or from Python::

    from jetlag.report import analyze
    from jetlag.results import load_episodes
    report = analyze("pusht/v1", load_episodes(["results/mine", "benchmarks/results/pusht"]))
    print(report.to_markdown())

Only episodes run under the protocol's conditions are used (see
:meth:`jetlag.bench.Protocol.accepts`), so a results folder holding other
experiments can be passed whole. What is computed is fixed by the protocol, not
chosen after seeing the data:

* **Validation.** The admission cell's Wilson 95% interval must contain the
  published success. If it fails, the report says so and shows nothing else.
  If there is no admission data, every result is marked provisional.
* **Primary family.** Every pair of the protocol's main strategies at each
  primary latency: exact McNemar on paired seeds, Holm across the family.
* **Secondary families**, as the protocol lists them.
* **Challengers.** Each strategy that is not a jetlag baseline is compared with
  every main strategy at the primary latencies; Holm within each challenger.
* **L_max** at the absolute and relative thresholds, with bootstrap intervals.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path

import numpy as np

from .analysis import holm, mcnemar_exact, tolerance
from .bench import BASELINES, Protocol, get
from .results import Episode, load_episodes

__all__ = ["Comparison", "BenchReport", "analyze", "main"]

LABELS = {
    "open_loop": "open loop",
    "receding_horizon": "receding horizon",
    "temporal_ensemble": "temporal ensemble",
    "latency_aware_blend": "latency-aware blend",
    "lerobot_aligned": "LeRobot aligned merge",
}


def _label(s: str) -> str:
    return LABELS.get(s, s)


@dataclass
class Comparison:
    """B against A at one latency, on the seeds both ran."""

    family: str
    latency_ms: float
    a: str
    b: str
    diff: float
    """Success of B minus success of A."""
    a_only: int
    b_only: int
    n: int
    p: float
    p_holm: float = float("nan")

    @property
    def significant(self) -> bool:
        return self.p_holm < 0.05


@dataclass
class BenchReport:
    protocol: Protocol
    episodes: list[Episode]
    admission: dict | None
    cells: dict
    """``{strategy: {latency_ms: {seed: success}}}`` on the protocol's seeds."""
    comparisons: list[Comparison] = field(default_factory=list)
    tolerances: list[dict] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def admitted(self) -> bool | None:
        """True or False once checked; None if there was no admission data."""
        return None if self.admission is None else bool(self.admission["passed"])

    @property
    def strategies(self) -> list[str]:
        return list(self.cells)

    @property
    def challengers(self) -> list[str]:
        return [s for s in self.cells if s not in BASELINES]

    def success(self, strategy: str, latency_ms: float) -> float:
        cell = self.cells.get(strategy, {}).get(float(latency_ms), {})
        return float(np.mean(list(cell.values()))) if cell else float("nan")

    def overhead_ms(self, strategy: str) -> float:
        """Compute charged per request to ``strategy`` (its declared ``overhead_ms``)."""
        values = {e.overhead_ms for e in self.episodes if e.strategy == strategy}
        return max(values) if values else 0.0

    def mean(self, metric: str, strategy: str, latency_ms: float) -> float:
        values = [getattr(e, metric) for e in self.episodes
                  if e.strategy == strategy and e.latency_ms == latency_ms
                  and e.seed in self.protocol.seeds]
        return float(np.mean(values)) if values else float("nan")

    # -- output

    def to_dict(self) -> dict:
        """Everything in the report, as plain JSON-ready data."""
        lats = self._latencies()
        return {
            "protocol": self.protocol.name,
            "admission": self.admission,
            "admitted": self.admitted,
            "success": {s: {f"{lat:g}": {"k": int(sum(self.cells[s][lat].values())),
                                         "n": len(self.cells[s][lat])}
                            for lat in lats if lat in self.cells[s]}
                        for s in self.cells},
            "jerk": {s: {f"{lat:g}": self.mean("jerk", s, lat) for lat in lats
                         if lat in self.cells[s]} for s in self.cells},
            "seam": {s: {f"{lat:g}": self.mean("mean_boundary_jump", s, lat) for lat in lats
                         if lat in self.cells[s]} for s in self.cells},
            "overhead_ms": {s: self.overhead_ms(s) for s in self.cells},
            "comparisons": [c.__dict__ for c in self.comparisons],
            "l_max": [{k: (v.tolist() if isinstance(v, np.ndarray) else v)
                       for k, v in t.items()} for t in self.tolerances],
            "warnings": self.warnings,
        }

    def _latencies(self) -> list[float]:
        return sorted({lat for s in self.cells.values() for lat in s})

    def to_markdown(self) -> str:
        p = self.protocol
        lines = [f"# {p.name}", "", p.description, "",
                 f"`{p.policy}` @ `{p.policy_revision[:8]}`, k = {p.k}, blend window = "
                 f"{p.window}. Seeds {p.seeds.start}-{p.seeds.stop - 1}, paired across every "
                 "cell. Tests and thresholds are fixed by the protocol.", ""]
        lines += ["## Validation", ""]
        if self.admission is None:
            lines += ["**No admission data: every result below is provisional.** "
                      "The policy has not been shown to reproduce its published success "
                      "in this setup.", ""]
        else:
            a, adm = p.admission, self.admission
            assert a is not None
            lo, hi = adm["interval"]
            lines += [f"{_label(a.strategy)} at {a.latency_ms:g} ms, seeds "
                      f"{a.seeds.start}-{a.seeds.stop - 1}: **{adm['k']}/{adm['n']} = "
                      f"{adm['k'] / adm['n']:.2f} [{lo:.2f}, {hi:.2f}]** against the published "
                      f"{a.published}. {'Passes.' if adm['passed'] else 'FAILS.'}", ""]
            if not adm["passed"]:
                lines += ["Validation failed, so no comparison is reported.", ""]
                return "\n".join(lines)

        lats = self._latencies()
        head = "| strategy | " + " | ".join(f"{lat:g} ms" for lat in lats) + " |"
        rule = "|---" * (len(lats) + 1) + "|"
        sizes = {len(c) for s in self.cells.values() for c in s.values()}
        n_text = f"n = {sizes.pop()} each" if len(sizes) == 1 else "n varies; see warnings"
        lines += [f"## Success by latency ({n_text})", "", head, rule]
        for s in self.cells:
            lines.append(f"| {_label(s)} | " + " | ".join(
                f"{self.success(s, lat):.2f}" if lat in self.cells[s] else "-"
                for lat in lats) + " |")
        charged = {s: self.overhead_ms(s) for s in self.cells if self.overhead_ms(s) > 0}
        if charged:
            lines += ["", "Compute charged per request, added to every request's latency: "
                      + ", ".join(f"{_label(s)} {ms:g} ms" for s, ms in charged.items())
                      + ". Column latencies are before this charge."]
        lines += ["", "Mean jerk / seam jump (action units), not tested:", "", head, rule]
        for s in self.cells:
            lines.append(f"| {_label(s)} | " + " | ".join(
                f"{_num(self.mean('jerk', s, lat))} / "
                f"{_num(self.mean('mean_boundary_jump', s, lat))}"
                if lat in self.cells[s] else "-" for lat in lats) + " |")

        for family in dict.fromkeys(c.family for c in self.comparisons):
            rows = [c for c in self.comparisons if c.family == family]
            lines += ["", f"## {family}: exact McNemar, Holm over {len(rows)}", "",
                      "| latency | A | B | B - A | A only | B only | n | p | p (Holm) |",
                      "|---|---|---|---|---|---|---|---|---|"]
            for c in rows:
                mark = " **" if c.significant else ""
                lines.append(f"| {c.latency_ms:g} ms | {_label(c.a)} | {_label(c.b)} | "
                             f"{c.diff:+.2f}{mark} | {c.a_only} | {c.b_only} | {c.n} | "
                             f"{c.p:.4f} | {c.p_holm:.4f} |")

        primary = "tau_rel" if p.threshold == "tau_rel" else "tau"
        lines += ["", "## L_max", "",
                  f"Largest tested latency where a non-increasing fit of success stays at or "
                  f"above the threshold; 95% bootstrap intervals ({p.bootstrap} resamples). "
                  f"Primary: **{primary}** (tau = {p.tau:.2f}; tau_rel = {p.tau_rel:.2f} x the "
                  "strategy's own 0 ms success).", "",
                  "| strategy | L_max (primary) | 95% interval | L_max (other) | 95% interval |",
                  "|---|---|---|---|---|"]
        for t in self.tolerances:
            rel = f"{_fmt(t['rel'])} (tau_rel {t['tau_rel']:.2f})", t["rel_ci"]
            absolute = f"{_fmt(t['abs'])} (tau {p.tau:.2f})", t["abs_ci"]
            first, second = (rel, absolute) if primary == "tau_rel" else (absolute, rel)
            lines.append(f"| {_label(t['strategy'])} | {first[0]} | {first[1]} | "
                         f"{second[0]} | {second[1]} |")
        if self.warnings:
            lines += ["", "## Warnings", ""] + [f"- {w}" for w in self.warnings]
        return "\n".join(lines) + "\n"

    def plot(self, path: str | Path) -> Path:
        """Success against latency with isotonic fits, labelled with primary L_max."""
        import matplotlib  # noqa: PLC0415

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt  # noqa: PLC0415

        from .plot import series_colours  # noqa: PLC0415

        rel = self.protocol.threshold == "tau_rel"
        colours = series_colours(t["strategy"] for t in self.tolerances)
        fig, ax = plt.subplots(figsize=(8.5, 4.8), constrained_layout=True)
        for t in self.tolerances:
            lmax = (f"{_fmt(t['rel'])} (tau_rel {t['tau_rel']:.2f})" if rel
                    else _fmt(t["abs"]))
            colour = colours[t["strategy"]]
            ax.plot(t["lats"], t["fit"], "-", linewidth=2, color=colour,
                    label=f"{_label(t['strategy'])}: L_max {lmax}")
            ax.plot(t["lats"], t["p"], "o", color=colour, markersize=5,
                    markeredgecolor="white", markeredgewidth=1)
        if not rel:
            ax.axhline(self.protocol.tau, linestyle="--", color="grey", linewidth=1)
        ax.set_title(f"{self.protocol.name}", loc="left")
        ax.set_xlabel("inference latency (ms)")
        ax.set_ylabel("task success (dots observed, line fit)")
        ax.set_ylim(-0.03, 1.03)
        ax.grid(True, alpha=0.3)
        ax.legend(frameon=False, fontsize=9, loc="lower left")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150)
        plt.close(fig)
        return path


def _num(x: float) -> str:
    """Large values to the unit, small ones to three significant figures."""
    return f"{x:.0f}" if abs(x) >= 100 else f"{x:.3g}"


def _fmt(v) -> str:
    return v if isinstance(v, str) else f"{v:g} ms"


def _paired(a: dict, b: dict) -> tuple[int, int, float, int]:
    seeds = sorted(set(a) & set(b))
    a_only = sum(1 for s in seeds if a[s] and not b[s])
    b_only = sum(1 for s in seeds if b[s] and not a[s])
    return a_only, b_only, mcnemar_exact(a_only, b_only), len(seeds)


def _compare(family, cells, lat, a, b) -> Comparison | None:
    if lat not in cells.get(a, {}) or lat not in cells.get(b, {}):
        return None
    a_only, b_only, p, n = _paired(cells[a][lat], cells[b][lat])
    diff = float(np.mean(list(cells[b][lat].values())) - np.mean(list(cells[a][lat].values())))
    return Comparison(family, lat, a, b, diff, a_only, b_only, n, p)


def _holm_family(rows: list[Comparison]) -> list[Comparison]:
    for c, adj in zip(rows, holm([c.p for c in rows]), strict=True):
        c.p_holm = adj
    return rows


def analyze(protocol: str | Protocol, episodes: Sequence[Episode], *,
            seed: int = 0) -> BenchReport:
    """Run the protocol's fixed analysis on ``episodes`` (others are ignored)."""
    p = get(protocol)
    accepted = [e for e in episodes if p.accepts(e)]
    warnings: list[str] = []

    admission = None
    if p.admission:
        a = p.admission
        adm = {e.seed: e.success for e in accepted
               if e.strategy == a.strategy and e.latency_ms == a.latency_ms
               and e.seed in a.seeds}
        if adm:
            k, n = sum(adm.values()), len(adm)
            ok, interval = a.check(k, n)
            admission = {"k": k, "n": n, "interval": list(interval),
                         "published": a.published, "passed": ok}
            if n < len(a.seeds):
                warnings.append(f"admission cell has {n} of {len(a.seeds)} seeds")

    grid = [e for e in accepted if e.seed in p.seeds and e.latency_ms in p.latencies_ms]
    order = [s for s in p.strategies if any(e.strategy == s for e in grid)]
    order += sorted({e.strategy for e in grid} - set(order) - set(BASELINES))
    cells: dict = {}
    for s in order:
        cells[s] = {}
    for e in grid:
        if e.strategy in cells:
            cells[e.strategy].setdefault(e.latency_ms, {})[e.seed] = int(e.success)
    for s in cells:
        charged = {e.overhead_ms for e in grid if e.strategy == s}
        if len(charged) > 1:
            warnings.append(f"{s} was run with different compute charges "
                            f"({', '.join(f'{x:g}' for x in sorted(charged))} ms); "
                            "its cells mix runs that are not comparable")
        cells[s] = dict(sorted(cells[s].items()))
        for lat, by_seed in cells[s].items():
            if len(by_seed) < len(p.seeds):
                warnings.append(f"{s} at {lat:g} ms has {len(by_seed)} of {len(p.seeds)} seeds")
        missing = [lat for lat in p.latencies_ms if lat not in cells[s]]
        if missing:
            warnings.append(f"{s} has no episodes at {', '.join(f'{x:g}' for x in missing)} ms")

    report = BenchReport(p, grid, admission, cells, warnings=warnings)
    if report.admitted is False:
        return report

    primary = [c for lat in p.primary_latencies for a, b in combinations(p.main, 2)
               if (c := _compare("Primary family", cells, lat, a, b))]
    report.comparisons += _holm_family(primary)

    lats = sorted({lat for s in cells.values() for lat in s})
    for s, against in p.secondary:
        rows = [c for lat in lats for other in against
                if (c := _compare(f"Secondary family: {_label(s)}", cells, lat, other, s))]
        report.comparisons += _holm_family(rows)

    for challenger in report.challengers:
        rows = [c for lat in p.primary_latencies for m in p.main
                if (c := _compare(f"Challenger: {challenger}", cells, lat, m, challenger))]
        report.comparisons += _holm_family(rows)

    rng = np.random.default_rng(seed)
    for s in cells:
        if cells[s]:
            report.tolerances.append({"strategy": s, **tolerance(
                cells[s], p.tau, p.tau_rel, p.bootstrap, rng)})
    return report


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="jetlag report", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", help="results directories, CSV files or globs")
    ap.add_argument("--protocol", required=True, help="e.g. pusht/v1 (see: jetlag bench list)")
    ap.add_argument("--out", default=None, help="directory for <name>.md, .json and .png")
    ap.add_argument("--name", default=None, help="file stem; default the protocol name")
    ap.add_argument("--seed", type=int, default=0, help="bootstrap seed")
    args = ap.parse_args(argv)

    report = analyze(args.protocol, load_episodes(args.paths), seed=args.seed)
    text = report.to_markdown()
    print(text)
    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        stem = args.name or report.protocol.name.replace("/", "_")
        (out / f"{stem}.md").write_text(text, encoding="utf-8", newline="\n")
        (out / f"{stem}.json").write_text(json.dumps(report.to_dict(), indent=2, default=str)
                                          + "\n", encoding="utf-8", newline="\n")
        written = [f"{stem}.md", f"{stem}.json"]
        if report.tolerances:
            try:
                report.plot(out / f"{stem}.png")
                written.append(f"{stem}.png")
            except ImportError:
                pass
        print(f"wrote {', '.join(written)} to {out}")
    return 1 if report.admitted is False else 0
