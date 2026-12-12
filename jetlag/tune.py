"""How should I run my chunked policy at my latency? Measure it.

    from jetlag.tune import tune, Jitter
    report = tune(env, backend_for, target=Jitter(mean_ms=300, cv=0.5))
    print(report.to_markdown())

or from the command line, on a built-in preset::

    python -m jetlag.tune --preset gripper --target 300
    python -m jetlag.tune --preset gripper --target-trace my_latencies.csv

Two questions, answered on *your* policy and environment:

1. **How much latency does each strategy tolerate?** Success against constant
   latency from 0 to 1000 ms, a fit that may not rise with latency, and L_max:
   the largest latency at which success stays at or above a threshold, with a
   bootstrap interval.
2. **What should I use at my latency?** Every strategy is run on your target
   latency - a number, a jittered distribution, or a trace measured on your
   real system - on the same seeds, so the comparison is paired. The
   recommendation is the most successful strategy, unless others are not
   significantly worse, in which case the smoothest of those.

Every condition uses the same seeds, so differences are between strategies,
not between luck of the draw. The recommendation says when it was decided by
smoothness because success could not separate the candidates; it does not
pretend to more certainty than the episodes give.

Needs an environment with a notion of success (``env.success``), i.e. a
simulator. What it tells you about the real robot is as good as the simulator.
"""

from __future__ import annotations

import argparse
import csv
import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .analysis import (
    bootstrap_l_max,
    format_interval,
    holm,
    isotonic_decreasing,
    l_max,
    mcnemar_exact,
    wilson,
)
from .executor.core import INFLIGHT_POLICIES, Executor
from .executor.pose import EuclideanSpace
from .executor.strategies import (
    LatencyAwareBlend,
    OpenLoop,
    RecedingHorizon,
    TemporalEnsemble,
)
from .latency import LatencyModel, LognormalLatency, TraceLatency, load_trace, parse_model
from .metrics import summarize
from .sim.rollout import rollout_env

__all__ = ["tune", "TuneReport", "Constant", "Jitter", "Trace", "Model", "default_strategies"]


# --------------------------------------------------------------------------- targets


@dataclass(frozen=True)
class Constant:
    """A fixed latency, in milliseconds."""

    ms: float

    def model(self, seed: int, rate_hz: float):
        return float(self.ms)

    def describe(self) -> str:
        return f"constant {self.ms:g} ms"


@dataclass(frozen=True)
class Jitter:
    """Lognormal per-request latency with a mean and a spread (std / mean)."""

    mean_ms: float
    cv: float

    def model(self, seed: int, rate_hz: float):
        return LognormalLatency(self.mean_ms, self.cv, rate_hz, seed)

    def describe(self) -> str:
        return f"lognormal, mean {self.mean_ms:g} ms, spread {self.cv:g}"


@dataclass(frozen=True)
class Trace:
    """Latencies measured on a real system, replayed (see TraceLatency)."""

    samples_ms: tuple
    mode: str = "sequential"

    @classmethod
    def from_file(cls, path, mode: str = "sequential") -> Trace:
        return cls(tuple(load_trace(path)), mode)

    def model(self, seed: int, rate_hz: float):
        return TraceLatency(self.samples_ms, rate_hz, seed, mode=self.mode)

    def describe(self) -> str:
        values = np.asarray(self.samples_ms)
        return (f"measured trace, {len(values)} samples, median {np.median(values):.0f} ms, "
                f"p95 {np.percentile(values, 95):.0f} ms, {self.mode}")


@dataclass(frozen=True)
class Model:
    """Any latency model, from a spec such as ``"ar1:mean=300,cv=0.5,rho=0.8"``
    or ``"two_state:normal=200,slow=900"``; see :func:`jetlag.latency.parse_model`.
    Use it for correlated latency: slow requests that come in runs."""

    spec: str

    def model(self, seed: int, rate_hz: float) -> LatencyModel:
        return parse_model(self.spec, None, seed, rate_hz)

    def describe(self) -> str:
        return self.spec


Target = Constant | Jitter | Trace | Model


def _as_target(target):
    if target is None or isinstance(target, Constant | Jitter | Trace | Model):
        return target
    if isinstance(target, int | float):
        return Constant(float(target))
    if isinstance(target, str):
        return Model(target)
    raise TypeError("target must be a number of ms, a latency spec, Constant, Jitter, Trace "
                    "or Model")


# --------------------------------------------------------------------------- strategies


def default_strategies(k: int = 20, window: int = 20) -> dict[str, Callable[[int], object]]:
    """The four standard strategies, sharing one replan interval."""
    return {
        "open_loop": lambda seed: OpenLoop(),
        "receding_horizon": lambda seed: RecedingHorizon(k=k),
        "temporal_ensemble": lambda seed: TemporalEnsemble(k=k, m=0.1),
        "latency_aware_blend": lambda seed: LatencyAwareBlend(k=k, window=window),
    }


# --------------------------------------------------------------------------- report


@dataclass
class TuneReport:
    rows: list[dict]
    strategies: list[str]
    latencies_ms: list[float]
    target: Target | None
    tau: float
    tau_rel: float
    episodes: int
    bootstrap: int = 2000
    candidates: list[str] = field(default_factory=list)
    """What was compared at the target: strategy names, or ``"strategy [policy]"``
    when several in-flight policies were tried."""

    # -- curves

    def _cells(self, condition: str) -> dict:
        out: dict = {}
        for r in self.rows:
            if r["condition"] == condition:
                out.setdefault(r["strategy"], {}).setdefault(r["latency_ms"], {})[r["seed"]] = (
                    r["success"]
                )
        return out

    def curve(self, strategy: str) -> dict:
        """Observed and fitted success against constant latency."""
        cells = self._cells("curve").get(strategy, {})
        lats = np.asarray(sorted(cells), dtype=float)
        n = np.asarray([len(cells[lat]) for lat in lats])
        k = np.asarray([sum(cells[lat].values()) for lat in lats])
        p = k / n if len(n) else np.asarray([])
        fit = isotonic_decreasing(p, n) if len(n) else p
        return {"latencies_ms": lats, "k": k, "n": n, "success": p, "fit": fit}

    def _show_l_max(self, value, strategy: str, tau: float) -> str:
        """L_max as text. At the top of the tested range it is a lower bound."""
        if isinstance(value, str):
            return value
        c = self.curve(strategy)
        if len(c["fit"]) and value == c["latencies_ms"][-1] and c["fit"][-1] >= tau:
            return f">= {value:g} ms (never fell below tau in the range tested)"
        return f"{value:g} ms"

    def tolerance(self, strategy: str, seed: int = 0) -> dict:
        """L_max at tau and at tau_rel x own 0 ms success, with bootstrap intervals."""
        c = self.curve(strategy)
        lats, k, n, p, fit = c["latencies_ms"], c["k"], c["n"], c["success"], c["fit"]
        rng = np.random.default_rng(seed)
        out = {"l_max": l_max(lats, fit, self.tau),
               "l_max_ci": format_interval(
                   bootstrap_l_max(lats, k, n, tau=self.tau, reps=self.bootstrap, rng=rng))}
        if len(lats) and lats[0] == 0:
            tau_rel = self.tau_rel * p[0]
            out.update(
                tau_rel=tau_rel,
                l_max_rel=l_max(lats, fit, tau_rel),
                l_max_rel_ci=format_interval(bootstrap_l_max(
                    lats, k, n, tau_rel=self.tau_rel, reps=self.bootstrap, rng=rng)),
            )
        return out

    # -- target

    def at_target(self) -> dict[str, dict]:
        """Per strategy: success with an interval, and smoothness, at the target."""
        out = {}
        for s in self.candidates or self.strategies:
            rows = [r for r in self.rows if r["condition"] == "target"
                    and r.get("candidate", r["strategy"]) == s]
            if not rows:
                continue
            k = sum(r["success"] for r in rows)
            n = len(rows)
            out[s] = {
                "k": k, "n": n, "success": k / n, "ci": wilson(k, n),
                "jerk": float(np.mean([r["jerk"] for r in rows])),
                "seam": float(np.mean([r["seam"] for r in rows])),
                "stalls": float(np.mean([r["stalls"] for r in rows])),
                "wasted": float(np.mean([r.get("wasted", 0) for r in rows])),
                "by_seed": {r["seed"]: r["success"] for r in rows},
            }
        return out

    def recommend(self) -> dict | None:
        """The strategy to use at the target latency, and why.

        Highest success wins. Every other strategy is compared with it on the
        same seeds (exact McNemar, Holm-corrected); those not significantly
        worse are tied with it, and among a tie the lowest jerk is chosen.
        """
        stats = self.at_target()
        if not stats:
            return None
        best = max(stats, key=lambda s: (stats[s]["success"], -stats[s]["jerk"]))
        others = [s for s in stats if s != best]
        pvals = []
        for s in others:
            seeds = sorted(set(stats[best]["by_seed"]) & set(stats[s]["by_seed"]))
            lost = sum(1 for x in seeds if stats[best]["by_seed"][x] and not stats[s]["by_seed"][x])
            won = sum(1 for x in seeds if stats[s]["by_seed"][x] and not stats[best]["by_seed"][x])
            pvals.append(mcnemar_exact(lost, won))
        adjusted = holm(pvals) if pvals else []
        tied = [best] + [s for s, p in zip(others, adjusted, strict=True) if p >= 0.05]
        choice = min(tied, key=lambda s: stats[s]["jerk"])
        if len(tied) == 1:
            reason = (f"{choice} has the highest success, and every other strategy is "
                      "significantly worse on the same seeds.")
        elif choice == best:
            reason = (f"{choice} has the highest success and is also the smoothest of the "
                      f"strategies statistically tied with it ({', '.join(tied)}).")
        else:
            reason = (f"Success cannot separate {', '.join(tied)} at {self.episodes} episodes; "
                      f"{choice} is the smoothest of them (lowest jerk). {best} had the highest "
                      "observed success, but not significantly.")
        return {"strategy": choice, "tied": tied, "highest_success": best, "reason": reason,
                "p_vs_best": dict(zip(others, adjusted, strict=True))}

    # -- output

    def save_csv(self, path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fields = ["condition", "candidate", "strategy", "inflight", "latency_ms", "target", "seed",
                  "success", "jerk", "seam", "stalls", "wasted", "action_age_ms", "n_ticks",
                  "wall_s"]
        with path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(self.rows)
        return path

    def to_markdown(self) -> str:
        lines = ["# Latency tuning report", "",
                 f"{self.episodes} episodes per cell, the same seeds in every cell. "
                 f"tau = {self.tau:.2f}; tau_rel = {self.tau_rel:.2f} x own 0 ms success.", ""]
        rec = self.recommend()
        if rec and self.target is not None:
            lines += ["## Recommendation", "",
                      f"At **{self.target.describe()}**: use **{rec['strategy']}**.", "",
                      rec["reason"], "",
                      "| strategy | success [95%] | jerk | seam | stalls/episode "
                      "| wasted requests/episode |",
                      "|---|---|---|---|---|---|"]
            for s, st in self.at_target().items():
                lo, hi = st["ci"]
                mark = " **(recommended)**" if s == rec["strategy"] else ""
                lines.append(f"| {s}{mark} | {st['success']:.2f} [{lo:.2f}, {hi:.2f}] | "
                             f"{st['jerk']:.4g} | {st['seam']:.4g} | {st['stalls']:.1f} | "
                             f"{st.get('wasted', 0.0):.1f} |")
            lines.append("")
        if self.latencies_ms:
            lines += ["## Latency tolerance", "",
                      "| strategy | L_max (tau) | 95% interval | L_max (tau_rel) | 95% interval |",
                      "|---|---|---|---|---|"]
            for s in self.strategies:
                t = self.tolerance(s)
                rel = (f"{self._show_l_max(t['l_max_rel'], s, t['tau_rel'])} "
                       f"(tau_rel {t['tau_rel']:.2f})" if "l_max_rel" in t else "-")
                lines.append(f"| {s} | {self._show_l_max(t['l_max'], s, self.tau)} | "
                             f"{t['l_max_ci']} | {rel} | {t.get('l_max_rel_ci', '-')} |")
            lines += ["", "## Success by latency (observed, fit)", "",
                      "| strategy | "
                      + " | ".join(f"{lat:g} ms" for lat in self.latencies_ms) + " |",
                      "|---" * (len(self.latencies_ms) + 1) + "|"]
            for s in self.strategies:
                c = self.curve(s)
                cells = [f"{p:.2f} ({f:.2f})" for p, f in zip(c["success"], c["fit"], strict=True)]
                lines.append(f"| {s} | " + " | ".join(cells) + " |")
            lines.append("")
        lines += ["Statistics: Wilson intervals; L_max from a non-increasing (isotonic) fit, "
                  f"{self.bootstrap} bootstrap resamples; recommendation by exact McNemar on "
                  "paired seeds with Holm correction. A result from simulation is only as good "
                  "as the simulation.", ""]
        return "\n".join(lines)

    def plot(self, path) -> Path:
        import matplotlib  # noqa: PLC0415

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt  # noqa: PLC0415

        from .plot import series_colours  # noqa: PLC0415

        colours = series_colours(self.strategies)
        fig, ax = plt.subplots(figsize=(8.5, 4.8), constrained_layout=True)
        for s in self.strategies:
            c = self.curve(s)
            if not len(c["n"]):
                continue
            ax.plot(c["latencies_ms"], c["fit"], "-", linewidth=2, color=colours[s],
                    label=f"{s}: L_max {self.tolerance(s)['l_max']}")
            ax.plot(c["latencies_ms"], c["success"], "o", color=colours[s], markersize=5,
                    markeredgecolor="white", markeredgewidth=1)
        ax.axhline(self.tau, linestyle="--", color="grey", linewidth=1)
        ax.set_xlabel("inference latency (ms)")
        ax.set_ylabel("task success (dots observed, line fit)")
        ax.set_ylim(-0.03, 1.03)
        ax.grid(True, alpha=0.3)
        ax.legend(frameon=False, fontsize=9)
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150)
        plt.close(fig)
        return path


# --------------------------------------------------------------------------- runner


def _episode(env, backend, strategy, latency_ms, seed, metric_dims, max_ticks, rate, inflight):
    space = EuclideanSpace()
    executor = Executor(backend, strategy, latency_ms=latency_ms, rate_hz=rate, space=space,
                        inflight=inflight)
    t0 = time.perf_counter()
    result = rollout_env(executor, env, seed=seed, max_ticks=max_ticks)
    m = summarize(result.log, space, dims=metric_dims)
    return {
        "seed": seed, "success": int(result.success), "jerk": m.jerk,
        "seam": m.mean_boundary_jump, "stalls": m.n_stalls, "n_ticks": m.n_ticks,
        "wasted": m.n_wasted, "action_age_ms": m.mean_action_age_ms,
        "wall_s": round(time.perf_counter() - t0, 3),
    }


def tune(
    env,
    backend_for: Callable[[int], object],
    *,
    target=None,
    strategies: dict[str, Callable[[int], object]] | None = None,
    latencies_ms: Sequence[float] | None = tuple(range(0, 1001, 100)),
    episodes: int = 20,
    seed0: int = 0,
    tau: float = 0.80,
    tau_rel: float = 0.90,
    metric_dims: Sequence[int] | None = None,
    max_ticks: int | None = None,
    bootstrap: int = 2000,
    progress: Callable[[str], None] | None = print,
    inflight: Sequence[str] = ("wait",),
) -> TuneReport:
    """Measure each strategy's latency tolerance and recommend one for ``target``.

    Args:
        env: A :class:`~jetlag.sim.ChunkEnv` with ``success``.
        backend_for: ``seed -> Backend``. Called once per episode; return the
            same object every time if the policy is expensive to build.
        target: Your latency: a number of milliseconds, a latency spec such as
            ``"ar1:mean=300,cv=0.5,rho=0.8"``, or :class:`Constant`,
            :class:`Jitter`, :class:`Trace` or :class:`Model`. ``None`` skips the
            recommendation.
        strategies: ``name -> (seed -> Strategy)``. Default: the four standard
            ones at ``k = 20``.
        latencies_ms: Constant latencies for the tolerance curve. Must start at
            0 for the relative threshold. ``None`` or empty skips the curve.
        episodes: Seeds per cell. 20 resolves large differences only; the
            report's intervals say how much it resolved.
        seed0: First seed. Every cell uses ``seed0 .. seed0 + episodes - 1``.
        tau, tau_rel: Success thresholds for L_max: absolute, and a fraction of
            the strategy's own success at 0 ms.
        metric_dims: Action columns to measure smoothness on (all by default).
        max_ticks: Episode cap; default the environment's.
        bootstrap: Resamples for the L_max intervals.
        progress: Called with a line of text per finished cell; ``None`` for quiet.
        inflight: In-flight policies to compare at the target (``"wait"``,
            ``"supersede"``, ``"cancel"``; see :class:`~jetlag.Executor`). With
            more than one, every (strategy, policy) pair is a candidate and the
            recommendation names both. The tolerance curve uses the first. Open
            loop never overlaps requests, so it is run under ``"wait"`` only.
    """
    strategies = strategies or default_strategies()
    target = _as_target(target)
    latencies = [float(x) for x in (latencies_ms or [])]
    seeds = list(range(seed0, seed0 + episodes))
    rate = float(getattr(env, "rate_hz", 30.0))
    rows: list[dict] = []

    policies = list(dict.fromkeys(inflight))
    if not policies:
        raise ValueError("inflight needs at least one policy")
    unknown = [p for p in policies if p not in INFLIGHT_POLICIES]
    if unknown:
        raise ValueError(f"unknown inflight policy {unknown}; choose from {INFLIGHT_POLICIES}")

    def run_cell(condition, name, policy, latency_ms, make_latency, label, candidate):
        t0 = time.perf_counter()
        before = len(rows)
        for seed in seeds:
            row = _episode(env, backend_for(seed), strategies[name](seed),
                           make_latency(seed), seed, metric_dims, max_ticks, rate, policy)
            row.update(condition=condition, strategy=name, inflight=policy,
                       candidate=candidate, latency_ms=latency_ms, target=label)
            rows.append(row)
        if progress:
            cell = rows[before:]
            rate_ = sum(r["success"] for r in cell) / len(cell)
            progress(f"{condition:<6} {candidate:<34} {label:<36} success {rate_:.2f}  "
                     f"({time.perf_counter() - t0:.1f} s)")

    for lat in latencies:
        for name in strategies:
            run_cell("curve", name, policies[0], lat, lambda seed, ms=lat: ms, f"{lat:g} ms",
                     name)
    candidates: list[str] = []
    if target is not None:
        for policy in policies:
            for name in strategies:
                if policy != "wait" and name == "open_loop":
                    continue  # identical to "wait": open loop never overlaps requests
                candidate = name if len(policies) == 1 else f"{name} [{policy}]"
                candidates.append(candidate)
                run_cell("target", name, policy, math.nan,
                         lambda seed: target.model(seed, rate), target.describe(), candidate)

    return TuneReport(rows=rows, strategies=list(strategies), latencies_ms=latencies,
                      target=target, tau=tau, tau_rel=tau_rel, episodes=episodes,
                      bootstrap=bootstrap, candidates=candidates)


# --------------------------------------------------------------------------- CLI


def main(argv: Sequence[str] | None = None) -> int:
    from .presets import PRESETS, preset  # noqa: PLC0415

    p = argparse.ArgumentParser(prog="python -m jetlag.tune", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--preset", choices=PRESETS, default="gripper")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--target", type=float, help="your latency, constant, in ms")
    group.add_argument("--target-jitter", type=float, nargs=2, metavar=("MEAN_MS", "CV"))
    group.add_argument("--target-trace", help="file of measured latencies in ms")
    group.add_argument("--target-model", metavar="SPEC",
                       help='a latency model, e.g. "ar1:mean=300,cv=0.5,rho=0.8" or '
                            '"two_state:normal=200,slow=900"')
    p.add_argument("--trace-mode", choices=["sequential", "block", "bootstrap"],
                   default="sequential")
    p.add_argument("--inflight", nargs="+", default=["wait"],
                   choices=["wait", "supersede", "cancel"],
                   help="in-flight policies to compare at the target")
    p.add_argument("--latencies-ms", type=float, nargs="*",
                   default=[float(x) for x in range(0, 1001, 100)])
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--seed0", type=int, default=0)
    p.add_argument("--k", type=int, default=None, help="replan interval; preset default")
    p.add_argument("--window", type=int, default=None, help="blend window; preset default")
    p.add_argument("--tau", type=float, default=0.80)
    p.add_argument("--out", default="outputs/tune", help="directory for the report")
    args = p.parse_args(argv)

    built = preset(args.preset)
    k = args.k or built.defaults.get("k", 20)
    window = args.window or built.defaults.get("window", 20)
    target: Target | None
    if args.target is not None:
        target = Constant(args.target)
    elif args.target_jitter:
        target = Jitter(*args.target_jitter)
    elif args.target_trace:
        target = Trace.from_file(args.target_trace, args.trace_mode)
    elif args.target_model:
        target = Model(args.target_model)
    else:
        target = None

    report = tune(built.env, built.backend_for, target=target,
                  strategies=default_strategies(k, window), latencies_ms=args.latencies_ms,
                  episodes=args.episodes, seed0=args.seed0, tau=args.tau,
                  metric_dims=built.metric_dims, inflight=args.inflight)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.md").write_text(report.to_markdown(), encoding="utf-8")
    report.save_csv(out / "episodes.csv")
    try:
        report.plot(out / "tolerance.png")
    except ImportError:
        pass
    print()
    print(report.to_markdown())
    print(f"written to {out}")
    built.env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
