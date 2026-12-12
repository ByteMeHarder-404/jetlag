"""Graphs of results, latency and single episodes.

    from jetlag import plot
    plot.tolerance("results/", "tolerance.png")             # success against latency
    plot.tradeoff("results/", "tradeoff.png", latency_ms=500)   # success against jerk
    plot.compare("results/", "inflight.png", across="inflight", latency_ms=500)
    plot.latency("trace.csv", "latency.png")                 # a measured latency trace
    plot.timeline({"wait": log_a, "supersede": log_b}, "timeline.png")

Results can be anything :func:`jetlag.results.load_episodes` reads (CSV files,
directories, globs) or a list of :class:`~jetlag.results.Episode`. The same graphs
are on the command line as ``jetlag plot``. Every function returns the matplotlib
figure, and saves it too when given a path (PNG, SVG or PDF by extension).

Needs matplotlib (``pip install "jetlag[plot]"``).
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from .executor.core import ExecutionLog

__all__ = ["METRICS", "compare", "latency", "series_colours", "timeline", "tolerance",
           "tradeoff"]

# Roles, not decoration: one neutral for waiting, one hue for the chunk in use.
_COMPUTING = "#c8c8c8"   # request in flight
_AVAILABLE = "#b9d5f4"   # arrived, covering the tick, not driving it
_DRIVING = "#257de0"     # the chunk the executed action came from
_WASTED = "#f47230"      # cancelled or dropped (also told apart by marker shape)
_INK = "#191919"
_INK_2 = "#666666"
_GRID = "#e6e6e6"
_HATCH = "#b0b0b0"


def timeline(
    logs: ExecutionLog | Mapping[str, ExecutionLog],
    path: str | Path | None = None,
    *,
    start: int = 0,
    stop: int | None = None,
    title: str | None = None,
) -> Any:
    """One row per request: when it was computing, when it was usable, when it drove the robot.

    Args:
        logs: An :class:`~jetlag.ExecutionLog`, or several by name (one panel each, on a
            shared tick axis), for example the same episode under different in-flight
            policies.
        path: Save the figure here (PNG, SVG or PDF by extension). The figure is returned
            either way.
        start, stop: Tick range to show. Default: the whole episode.
        title: Figure title.

    Reading it: a grey bar is a request being computed (from its observation tick to
    arrival); light blue is a chunk that has arrived and still covers the tick; dark blue
    is the chunk the executed action came from. An x marks a cancelled request, a diamond
    a chunk dropped on arrival because a newer one had already arrived. Hatched spans are
    stalls (no chunk available); thin vertical lines are seams (a different chunk took
    over).
    """
    import matplotlib  # noqa: PLC0415

    if path is not None:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415
    from matplotlib.lines import Line2D  # noqa: PLC0415
    from matplotlib.patches import Patch  # noqa: PLC0415

    panels = {"": logs} if isinstance(logs, ExecutionLog) else dict(logs)
    if not panels:
        raise ValueError("no logs to plot")
    end = stop
    if end is None:
        end = max((r.t for log in panels.values() for r in log.records), default=0) + 1

    heights = [max(3, _n_rows(log, start, end)) for log in panels.values()]
    fig, axes = plt.subplots(
        len(panels), 1, sharex=True, squeeze=False, constrained_layout=True,
        figsize=(10, 0.9 + sum(0.18 * h + 0.6 for h in heights)),
        gridspec_kw={"height_ratios": heights},
    )
    for ax, (name, log) in zip(axes[:, 0], panels.items(), strict=True):
        _panel(ax, log, start, end, name)
    axes[-1, 0].set_xlabel(f"control tick ({_rate(panels)})")

    handles = [
        Patch(facecolor=_COMPUTING, label="computing"),
        Patch(facecolor=_AVAILABLE, label="arrived, not in use"),
        Patch(facecolor=_DRIVING, label="driving the robot"),
        Line2D([], [], marker="x", color=_WASTED, linestyle="none", markersize=8,
               markeredgewidth=2, label="cancelled"),
        Line2D([], [], marker="D", color=_WASTED, linestyle="none", markersize=7,
               label="dropped (overtaken)"),
        Patch(facecolor="none", edgecolor=_HATCH, hatch="///", label="stall"),
        Line2D([], [], color=_INK_2, linewidth=1, linestyle=":", label="seam"),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncol=7, frameon=False,
               fontsize=8, labelcolor=_INK)
    if title:
        fig.suptitle(title, color=_INK, fontsize=11)
    if path is not None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150)
        plt.close(fig)
    return fig


def _count(n: int, noun: str) -> str:
    return f"{n} {noun}" + ("" if n == 1 else "s")


def _rate(panels: Mapping[str, ExecutionLog]) -> str:
    rates = {log.rate_hz for log in panels.values()}
    return f"{rates.pop():g} Hz" if len(rates) == 1 else "rates differ"


def _shown(log: ExecutionLog, start: int, end: int) -> list:
    return [c for c in log.chunks if c.t_obs < end and c.t_end > start]


def _n_rows(log: ExecutionLog, start: int, end: int) -> int:
    return len(_shown(log, start, end))


def _runs(ticks: list[int]) -> list[tuple[int, int]]:
    """Consecutive ticks as (first, length) spans."""
    spans: list[tuple[int, int]] = []
    for t in sorted(ticks):
        if spans and t == spans[-1][0] + spans[-1][1]:
            spans[-1] = (spans[-1][0], spans[-1][1] + 1)
        else:
            spans.append((t, 1))
    return spans


def _panel(ax, log: ExecutionLog, start: int, end: int, name: str) -> None:
    chunks = _shown(log, start, end)
    cancelled = {c.cid: c.meta.get("cancelled_at") for c in log.cancelled}
    dropped = {c.cid for c in log.dropped}
    driving: dict[int, list[int]] = {}
    for r in log.records:
        if r.source is not None and not r.stalled and start <= r.t < end:
            driving.setdefault(r.source, []).append(r.t)

    for row, c in enumerate(chunks):
        y = len(chunks) - 1 - row  # first request on top
        if c.cid in cancelled:
            stop_at = cancelled[c.cid] if cancelled[c.cid] is not None else c.t_arrive
            ax.broken_barh([(c.t_obs, max(stop_at - c.t_obs, 0.4))], (y - 0.3, 0.6),
                           facecolors=_COMPUTING)
            ax.plot([stop_at], [y], marker="x", color=_WASTED, markersize=8,
                    markeredgewidth=2, zorder=3)
            continue
        if c.t_arrive > c.t_obs:
            ax.broken_barh([(c.t_obs, c.t_arrive - c.t_obs)], (y - 0.3, 0.6),
                           facecolors=_COMPUTING)
        if c.cid in dropped:
            ax.plot([c.t_arrive], [y], marker="D", color=_WASTED, markersize=7, zorder=3)
            continue
        usable = c.t_end - c.t_arrive
        if usable > 0:
            ax.broken_barh([(c.t_arrive, usable)], (y - 0.3, 0.6), facecolors=_AVAILABLE)
        spans = _runs(driving.get(c.cid, []))
        if spans:
            # A 1-px surface gap keeps adjacent driving spans readable as separate marks.
            ax.broken_barh(spans, (y - 0.3, 0.6), facecolors=_DRIVING,
                           edgecolors="white", linewidth=0.5)

    top = max(len(chunks), 1) - 0.5
    stalls = _runs([r.t for r in log.records if r.stalled and start <= r.t < end])
    if stalls:
        ax.broken_barh(stalls, (-0.5, top + 0.5), facecolors="none", edgecolors=_HATCH,
                       hatch="///", linewidth=0, zorder=0)
    for t in log.switch_ticks:
        if start <= t < end:
            ax.axvline(t, color=_INK_2, linewidth=0.8, linestyle=":", zorder=0)

    ax.set_xlim(start, end)
    ax.set_ylim(-0.6, top + 0.1)
    ax.set_yticks([])
    ax.set_ylabel("requests", color=_INK_2, fontsize=9)
    # Counts for the range shown, so the title matches the bars.
    shown = {c.cid for c in chunks}
    wasted = sum(c.cid in shown for c in log.cancelled + log.dropped)
    n_stall = sum(r.stalled and start <= r.t < end for r in log.records)
    n_seam = sum(start <= t < end for t in log.switch_ticks)
    label = f"{name}: " if name else ""
    ax.set_title(f"{label}{_count(len(chunks), 'request')}, {wasted} wasted, "
                 f"{_count(n_stall, 'stall tick')}, {_count(n_seam, 'seam')}",
                 loc="left", fontsize=9, color=_INK)
    ax.grid(True, axis="x", color=_GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(_INK_2)
    ax.tick_params(colors=_INK_2, labelsize=8)


# --------------------------------------------------------------------------- results graphs

# Categorical colours in a fixed order, chosen so neighbouring slots stay apart for
# colour-blind readers. The baselines always get the same colour, so a strategy looks
# the same in every graph; other series take the free slots in name order.
_SLOTS = ("#257de0", "#f47230", "#00b894", "#f2a600",
          "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
_PINNED = {"open_loop": 0, "receding_horizon": 1, "temporal_ensemble": 2,
           "latency_aware_blend": 3}
# In `compare` every dot of a row sits beside every other, and only the first three
# slots stay distinguishable as a set, so at most three values go across.
_PINNED_ACROSS = {"wait": 0, "supersede": 1, "cancel": 2}

# name -> (Episode attribute, axis label, higher is better)
METRICS: dict[str, tuple[str, str, bool]] = {
    "success": ("success", "task success", True),
    "jerk": ("jerk", "jerk (lower is smoother)", False),
    "seam": ("mean_boundary_jump", "seam size (mean jump at chunk switches)", False),
    "stalls": ("n_stalls", "stall ticks per episode", False),
    "wasted": ("n_wasted", "wasted requests per episode", False),
    "action_age_ms": ("mean_action_age_ms", "mean action age (ms)", False),
    "effective_latency_ms": ("effective_latency_ms", "effective latency (ms)", False),
    "requests": ("n_requests", "requests per episode", False),
}

# Columns that define the conditions an episode ran under. When one varies within the
# data, it splits the series so different conditions are never averaged together.
_CONDITIONS = ("backend", "k", "window", "latency_cv", "latency_model", "request_delay",
               "blend_steps", "blend_weight", "inflight", "max_inflight", "servers",
               "overhead_ms")

Where = Mapping[str, Any] | None


def tolerance(
    results: Any,
    path: str | Path | None = None,
    *,
    metric: str = "success",
    by: str = "strategy",
    where: Where = None,
    title: str | None = None,
) -> Any:
    """A metric against latency, one line per strategy, with 95% intervals.

    Args:
        results: CSV files, directories or globs of episodes, or a list of
            :class:`~jetlag.results.Episode`.
        path: Save the figure here. The figure is returned either way.
        metric: One of :data:`METRICS` (default ``"success"``).
        by: The column that names a line (default ``"strategy"``). Any condition that
            varies in the data (in-flight policy, jitter, ``k``, ...) splits lines further.
        where: Keep only episodes matching these columns, e.g.
            ``{"inflight": "wait"}``; a list value matches any of its items.
        title: Figure title.

    Reading it: dots are the observed values, the shaded band the 95% interval
    (Wilson for success, normal for the other metrics).
    """
    plt = _pyplot(path)
    attr, ylabel, _ = _metric(metric)
    groups = _series(_episodes(results, where), by, skip=())
    colours = _colours(groups)
    fig, ax = plt.subplots(figsize=(8.5, 4.8), constrained_layout=True)
    ends: list[tuple[float, float, str]] = []
    ns: set[int] = set()
    for name, (_, eps) in groups.items():
        by_lat: dict[float, list] = {}
        for ep in eps:
            by_lat.setdefault(ep.latency_ms, []).append(ep)
        xs = sorted(by_lat)
        stats = [_stat(by_lat[x], attr, metric) for x in xs]
        keep = [(x, s) for x, s in zip(xs, stats, strict=True) if s is not None]
        if not keep:
            continue
        xs = [x for x, _ in keep]
        mid = [s[0] for _, s in keep]
        ns.update(s[3] for _, s in keep)
        if len(xs) > 1:
            ax.fill_between(xs, [s[1] for _, s in keep], [s[2] for _, s in keep],
                            color=colours[name], alpha=0.13, linewidth=0)
        ax.plot(xs, mid, color=colours[name], linewidth=2, marker="o", markersize=5.5,
                markeredgecolor="white", markeredgewidth=1, label=name, zorder=3)
        ends.append((xs[-1], mid[-1], name))
    if not ends:
        raise ValueError(f"no {metric!r} values to plot")
    if metric == "success":
        ax.set_ylim(-0.02, 1.02)
    if len(ends) <= 4:
        _end_labels(ax, ends)
    ax.set_xlabel("inference latency (ms)")
    ax.set_ylabel(ylabel)
    band = "Wilson" if metric == "success" else "normal"
    _titles(ax, title or f"{ylabel[0].upper()}{ylabel[1:]} against latency",
            f"{_n_text(ns)} per point; shaded: 95% interval ({band})")
    _style(ax)
    if len(groups) > 1:
        _legend(fig, ax)
    return _finish(fig, path)


def tradeoff(
    results: Any,
    path: str | Path | None = None,
    *,
    latency_ms: float | None = None,
    x: str = "jerk",
    y: str = "success",
    by: str = "strategy",
    where: Where = None,
    title: str | None = None,
) -> Any:
    """One point per strategy at one latency: success against smoothness.

    The point of a chunk-execution strategy is a trade: reacting sooner usually costs
    smoothness. This puts both on one graph. Whiskers are 95% intervals.

    Args:
        results, by, where, title: As for :func:`tolerance`.
        latency_ms: The latency to show. Needed when the data holds more than one.
        x, y: Metrics from :data:`METRICS` (default jerk and success).
    """
    plt = _pyplot(path)
    xattr, xlabel, x_up = _metric(x)
    yattr, ylabel, y_up = _metric(y)
    eps, lat = _at_latency(_episodes(results, where), latency_ms)
    groups = _series(eps, by, skip=())
    # Every point can sit next to every other, and more than three colours cannot all
    # be told apart, so beyond three the points are labelled and drawn in one ink.
    colours = _colours(groups) if len(groups) <= 3 else {k: _INK_2 for k in groups}
    fig, ax = plt.subplots(figsize=(7.5, 5.2), constrained_layout=True)
    xs_all, ns = [], set()
    points: list[tuple[float, float, str]] = []
    for name, (_, group) in groups.items():
        sx, sy = _stat(group, xattr, x), _stat(group, yattr, y)
        if sx is None or sy is None:
            continue
        ns.add(sy[3])
        xs_all.append(sx[0])
        ax.errorbar(sx[0], sy[0], xerr=[[sx[0] - sx[1]], [sx[2] - sx[0]]],
                    yerr=[[sy[0] - sy[1]], [sy[2] - sy[0]]], fmt="o", markersize=8,
                    color=colours[name], ecolor=colours[name], elinewidth=1.5,
                    capsize=0, markeredgecolor="white", markeredgewidth=1, zorder=3)
        points.append((sx[0], sy[0], name))
    if not xs_all:
        raise ValueError(f"no episodes with both {x!r} and {y!r}")
    if min(xs_all) > 0 and max(xs_all) / min(xs_all) > 8:
        ax.set_xscale("log")
    if y == "success":
        ax.set_ylim(-0.02, 1.08)
    arrow = {(False, True): "\u2196", (True, True): "\u2197",
             (False, False): "\u2199", (True, False): "\u2198"}[(x_up, y_up)]
    ax.text(0.02 if not x_up else 0.98, 1.0, f"{arrow} better" if not x_up else f"better {arrow}",
            transform=ax.transAxes, ha="left" if not x_up else "right", va="top",
            fontsize=8.5, color=_INK_2)
    _point_labels(fig, ax, points)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    _titles(ax, title or f"Trade-off at {lat:g} ms",
            f"{_n_text(ns)} per point; whiskers: 95% interval")
    _style(ax, grid="both")
    return _finish(fig, path)


def compare(
    results: Any,
    path: str | Path | None = None,
    *,
    metric: str = "success",
    across: str = "inflight",
    by: str = "strategy",
    latency_ms: float | None = None,
    where: Where = None,
    title: str | None = None,
) -> Any:
    """A dot per value of ``across`` for each strategy, at one latency.

    For example ``across="inflight"`` shows wait, supersede and cancel side by side
    for every strategy. Lines are 95% intervals. At most three values go across.

    Args:
        results, by, where, title: As for :func:`tolerance`.
        metric: One of :data:`METRICS`.
        across: The column whose values are compared within each row.
        latency_ms: The latency to show. Needed when the data holds more than one.
    """
    plt = _pyplot(path)
    attr, xlabel, _ = _metric(metric)
    eps, lat = _at_latency(_episodes(results, where), latency_ms)
    _check_column(across)
    values = sorted({_key(getattr(e, across)) for e in eps},
                    key=lambda v: (_PINNED_ACROSS.get(str(v), 99), str(v)))
    if len(values) > 3:
        raise ValueError(f"{across!r} has {len(values)} values ({', '.join(map(str, values))}); "
                         "at most 3 can be told apart in one row. Narrow with where=.")
    # The in-flight limit is blank for wait runs and set for the others, so comparing
    # policies must not split rows on it.
    skip = (across, "max_inflight") if across == "inflight" else (across,)
    rows = _series(eps, by, skip=skip)
    colours = _across_colours(values)
    fig, ax = plt.subplots(figsize=(8.5, 1.3 + 0.62 * len(rows)), constrained_layout=True)
    ns: set[int] = set()
    named: set = set()
    labels: list = []
    step = 0.22
    for i, (_name, (_, group)) in enumerate(rows.items()):
        for j, v in enumerate(values):
            cell = [e for e in group if _key(getattr(e, across)) == v]
            s = _stat(cell, attr, metric) if cell else None
            if s is None:
                continue
            ns.add(s[3])
            yy = i + (j - (len(values) - 1) / 2) * step
            ax.plot([s[1], s[2]], [yy, yy], color=colours[v], linewidth=1.5,
                    solid_capstyle="round", zorder=2)
            ax.plot(s[0], yy, "o", markersize=7.5, color=colours[v],
                    markeredgecolor="white", markeredgewidth=1, zorder=3,
                    label=None if v in named else f"{across}: {v}")
            if v not in named:
                named.add(v)
                labels.append((s, yy, str(v)))
    if not ns:
        raise ValueError(f"no {metric!r} values to plot")
    ax.set_yticks(range(len(rows)), list(rows))
    ax.set_ylim(len(rows) - 0.5, -0.5)
    if metric == "success":
        ax.set_xlim(-0.02, 1.02)
    # Name each value once, after its interval, or before it when there is no room.
    x_lo, x_hi = ax.get_xlim()
    for (_, lo, hi, _n), yy, text in labels:
        right = hi < x_hi - 0.15 * (x_hi - x_lo)
        ax.annotate(text, (hi if right else lo, yy), xytext=(5 if right else -5, 0),
                    textcoords="offset points", va="center", ha="left" if right else "right",
                    fontsize=7.5, color=_INK)
    ax.set_xlabel(xlabel)
    _titles(ax, title or f"{xlabel[0].upper()}{xlabel[1:]} by {across}, at {lat:g} ms",
            f"{_n_text(ns)} per dot; lines: 95% interval")
    _style(ax, grid="x")
    ax.tick_params(axis="y", length=0, labelsize=9, labelcolor=_INK)
    if len(values) > 1:
        _legend(fig, ax, order=[f"{across}: {v}" for v in values])
    return _finish(fig, path)


def latency(
    trace: Any,
    path: str | Path | None = None,
    *,
    title: str | None = None,
) -> Any:
    """A measured latency trace: its distribution, the fitted model, and its order.

    Args:
        trace: A :class:`~jetlag.measure.Measurement`, a file written by
            ``jetlag measure --out`` (or any file :func:`jetlag.latency.load_trace`
            reads), or a sequence of milliseconds.
        path: Save the figure here.
        title: Figure title.

    The left panel is the histogram with the lognormal of the same mean and spread;
    the right one is the calls in order, where runs of slow calls show up as
    correlation (the AR(1) model's ``rho``). The footer gives the specs to simulate it.
    """
    import numpy as np  # noqa: PLC0415

    from .latency import _lognormal_params, load_trace  # noqa: PLC0415
    from .measure import Measurement  # noqa: PLC0415

    plt = _pyplot(path)
    if isinstance(trace, Measurement):
        m = trace
    elif isinstance(trace, str | Path):
        m = Measurement(load_trace(trace), label=Path(trace).name)
    else:
        m = Measurement([float(v) for v in trace])
    ms = np.asarray(m.samples_ms, dtype=float)
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4.2), constrained_layout=True,
                                      gridspec_kw={"width_ratios": [3, 2]})
    left.hist(ms, bins=min(40, max(8, m.n // 6)), density=True, color=_SLOTS[0], alpha=0.55,
              edgecolor="white", linewidth=1, label=f"{m.n} calls")
    if m.mean_ms > 0 and m.cv > 0:
        mu, sigma = _lognormal_params(m.mean_ms, m.cv)
        grid = np.linspace(max(ms.min() * 0.8, 1e-3), ms.max() * 1.15, 300)
        pdf = np.exp(-((np.log(grid) - mu) ** 2) / (2 * sigma**2)) / (
            grid * sigma * math.sqrt(2 * math.pi))
        left.plot(grid, pdf, color=_INK, linewidth=2, label="lognormal, same mean and cv")
    for row, (value, name) in enumerate(((m.mean_ms, "mean"), (m.percentile(95), "p95"))):
        left.axvline(value, color=_INK_2, linewidth=1, linestyle="--")
        left.annotate(f"{name} {_ms(value)}", (value, 1.0),
                      xycoords=("data", "axes fraction"), xytext=(3, -2 - 11 * row),
                      textcoords="offset points", va="top", fontsize=8, color=_INK_2)
    left.set_xlabel("latency (ms)")
    left.set_ylabel("density")
    left.legend(frameon=False, fontsize=8, loc="center right")
    _titles(left, "Distribution", f"cv {m.cv:.2f}")
    _style(left)
    right.plot(range(1, m.n + 1), ms, color=_SLOTS[0], linewidth=1.2)
    right.axhline(m.mean_ms, color=_INK_2, linewidth=1, linestyle="--")
    right.set_xlabel("call number")
    right.set_ylabel("latency (ms)")
    _titles(right, "In call order", f"lag-1 correlation {m.lag1:.2f}")
    _style(right)
    specs = m.fit()
    fig.suptitle(title or (f"{m.label + ': ' if m.label else ''}{m.n} calls, mean "
                           f"{_ms(m.mean_ms)} ms, p95 {_ms(m.percentile(95))} ms"),
                 color=_INK, fontsize=11, x=0.01, ha="left")
    fig.text(0.01, 0.0, f"simulate it:  {specs['lognormal']}   or, with the correlation,  "
             f"{specs['ar1']}", fontsize=8, color=_INK_2, ha="left", va="bottom",
             family="monospace")
    fig.get_layout_engine().set(rect=(0, 0.05, 1, 0.95))
    return _finish(fig, path)


# --------------------------------------------------------------------------- helpers


def _pyplot(path):
    import matplotlib  # noqa: PLC0415

    if path is not None:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    return plt


def _finish(fig, path):
    if path is not None:
        import matplotlib.pyplot as plt  # noqa: PLC0415

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150)
        plt.close(fig)
    return fig


def _metric(name: str) -> tuple[str, str, bool]:
    if name not in METRICS:
        raise ValueError(f"unknown metric {name!r}; choose from {', '.join(METRICS)}")
    return METRICS[name]


def _episodes(results: Any, where: Where) -> list:
    from .results import Episode, load_episodes  # noqa: PLC0415

    if isinstance(results, Episode):
        eps = [results]
    elif isinstance(results, Iterable) and not isinstance(results, str | Path):
        items = list(results)
        eps = items if all(isinstance(e, Episode) for e in items) else load_episodes(items)
    else:
        eps = load_episodes(results)
    for column, wanted in (where or {}).items():
        _check_column(column)
        options = (list(wanted) if isinstance(wanted, list | tuple | set | frozenset)
                   else [wanted])
        eps = [e for e in eps if any(_matches(getattr(e, column), w) for w in options)]
    if not eps:
        raise ValueError("no episodes to plot" + (f" match {dict(where)}" if where else ""))
    return eps


def _check_column(column: str) -> None:
    from .results import Episode  # noqa: PLC0415

    if column not in Episode.__dataclass_fields__:
        raise ValueError(f"unknown column {column!r}")


def _matches(value: Any, wanted: Any) -> bool:
    if value == wanted or str(_key(value)) == str(wanted):
        return True
    try:
        return float(value) == float(wanted)
    except (TypeError, ValueError):
        return False


def _key(value: Any) -> Any:
    """A hashable, display-ready form: NaN and None read as empty, 500.0 as 500."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def _at_latency(eps: list, latency_ms: float | None) -> tuple[list, float]:
    lats = sorted({e.latency_ms for e in eps})
    if latency_ms is None:
        if len(lats) > 1:
            raise ValueError("the data holds several latencies "
                             f"({', '.join(f'{v:g}' for v in lats)} ms); pass latency_ms")
        return eps, lats[0]
    kept = [e for e in eps if math.isclose(e.latency_ms, float(latency_ms))]
    if not kept:
        raise ValueError(f"no episodes at {latency_ms:g} ms; the data has "
                         f"{', '.join(f'{v:g}' for v in lats)} ms")
    return kept, float(latency_ms)


def _condition_text(column: str, value: Any) -> str:
    if column == "latency_cv":
        return "constant" if value in (0, "") else f"cv {value}"
    if column == "latency_model":
        return value or "independent"
    if column == "inflight":
        return str(value)
    return f"{column} {value if value != '' else '-'}"


def _series(eps: list, by: str, skip: Sequence[str]) -> dict[str, tuple[str, list]]:
    """Episodes per line or row, ordered baselines first: label -> (by value, episodes)."""
    from .report import _label  # noqa: PLC0415

    _check_column(by)
    varying = [c for c in _CONDITIONS if c not in skip and c != by
               and len({_key(getattr(e, c)) for e in eps}) > 1]
    groups: dict[tuple, list] = {}
    for e in eps:
        key = (str(getattr(e, by)),) + tuple(_key(getattr(e, c)) for c in varying)
        groups.setdefault(key, []).append(e)
    order = sorted(groups, key=lambda k: (_PINNED.get(k[0], 99), tuple(map(str, k))))
    out: dict[str, tuple[str, list]] = {}
    for key in order:
        parts = [_condition_text(c, v) for c, v in zip(varying, key[1:], strict=True)]
        label = _label(key[0]) + (f" \u00b7 {', '.join(parts)}" if parts else "")
        out[label] = (key[0], groups[key])
    if len(out) > len(_SLOTS):
        raise ValueError(f"{len(out)} series; at most {len(_SLOTS)} fit in one graph. "
                         "Narrow with where=, e.g. where={'inflight': 'wait'}.")
    return out


def _colours(groups: Mapping[str, tuple[str, list]]) -> dict[str, str]:
    """Colour follows the entity: a baseline keeps its slot whatever else is shown."""
    by_values = [v for v, _ in groups.values()]
    unique = len(set(by_values)) == len(by_values)
    keys = {label: (v if unique else label) for label, (v, _) in groups.items()}
    taken = {_PINNED[k] for k in keys.values() if k in _PINNED}
    free = iter(i for i in range(len(_SLOTS)) if i not in taken)
    colour = {}
    for k in sorted(set(keys.values()), key=lambda k: (_PINNED.get(k, 99), str(k))):
        i = _PINNED[k] if k in _PINNED else next(free, None)
        # Past eight there is no ninth distinguishable hue; extra series go neutral
        # (only the report graphs get here; the others refuse more than eight).
        colour[k] = _INK_2 if i is None else _SLOTS[i]
    return {label: colour[k] for label, k in keys.items()}


def series_colours(names: Iterable[str]) -> dict[str, str]:
    """The colour each strategy name gets in jetlag's graphs (baselines are fixed)."""
    names = list(names)
    base = {n: n.split(" [")[0] for n in names}
    groups: dict[str, tuple[str, list]] = {n: (base[n], []) for n in names}
    return _colours(groups)


def _across_colours(values: list) -> dict:
    """wait, supersede and cancel keep their colours whichever of them are shown."""
    taken = {_PINNED_ACROSS[str(v)] for v in values if str(v) in _PINNED_ACROSS}
    free = iter(i for i in range(3) if i not in taken)
    return {v: _SLOTS[_PINNED_ACROSS[str(v)] if str(v) in _PINNED_ACROSS else next(free)]
            for v in values}


def _stat(eps: list, attr: str, metric: str) -> tuple[float, float, float, int] | None:
    """(value, low, high, n): Wilson for success, normal interval for the rest."""
    vals = [getattr(e, attr) for e in eps]
    vals = [float(v) for v in vals if v is not None and not (isinstance(v, float)
                                                              and math.isnan(v))]
    n = len(vals)
    if n == 0:
        return None
    mean = sum(vals) / n
    if metric == "success":
        z = 1.96
        centre = (mean + z * z / (2 * n)) / (1 + z * z / n)
        half = z * math.sqrt(mean * (1 - mean) / n + z * z / (4 * n * n)) / (1 + z * z / n)
        return mean, max(0.0, centre - half), min(1.0, centre + half), n
    if n == 1:
        return mean, mean, mean, n
    sd = math.sqrt(sum((v - mean) ** 2 for v in vals) / (n - 1))
    half = 1.96 * sd / math.sqrt(n)
    return mean, mean - half, mean + half, n


def _ms(value: float) -> str:
    """Milliseconds to a sensible precision: 512, 48.2, 0.149."""
    return f"{value:.0f}" if abs(value) >= 100 else f"{value:.3g}"


def _n_text(ns: set[int]) -> str:
    if len(ns) == 1:
        n = next(iter(ns))
        return f"n = {n} episode{'s' if n != 1 else ''}"
    return f"n = {min(ns)}-{max(ns)} episodes"


def _end_labels(ax, ends: list[tuple[float, float, str]]) -> None:
    """Name each line at its right end, nudged apart so names never overlap."""
    x_lo, x_hi = ax.get_xlim()
    span = (x_hi - x_lo) or 1.0
    x_data = max(e[0] for e in ends)
    ticks = [t for t in ax.get_xticks() if x_lo <= t <= x_data + 1e-9]
    ax.set_xlim(x_lo, x_hi + 0.24 * span)
    ax.set_xticks(ticks)
    ax.spines["bottom"].set_bounds(x_lo, x_hi)
    y_lo, y_hi = ax.get_ylim()
    gap = 0.055 * (y_hi - y_lo)
    last: float | None = None
    for x, y, name in sorted(ends, key=lambda e: e[1]):
        y_text = y if last is None else max(y, last + gap)
        last = y_text
        ax.text(x + 0.02 * span, y_text, name, fontsize=8.5, color=_INK, va="center",
                ha="left")


def _point_labels(fig, ax, points: list[tuple[float, float, str]]) -> None:
    """Name each point, trying four spots around it until the name overlaps nothing."""
    spots = [((7, 6), "left", "bottom"), ((7, -6), "left", "top"),
             ((-7, 6), "right", "bottom"), ((-7, -6), "right", "top")]
    renderer = fig.canvas.get_renderer()
    placed: list = []
    for x, y, name in sorted(points, key=lambda p: (p[0], -p[1])):
        for offset, ha, va in spots:
            text = ax.annotate(name, (x, y), xytext=offset, textcoords="offset points",
                               ha=ha, va=va, fontsize=8.5, color=_INK)
            box = text.get_window_extent(renderer).expanded(1.04, 1.1)
            if not any(box.overlaps(other) for other in placed):
                placed.append(box)
                break
            text.remove()
        else:  # nowhere free: keep the first spot
            text = ax.annotate(name, (x, y), xytext=spots[0][0], textcoords="offset points",
                               fontsize=8.5, color=_INK)
            placed.append(text.get_window_extent(renderer))


def _titles(ax, title: str, subtitle: str) -> None:
    ax.set_title(f"{title}\n", loc="left", fontsize=11, color=_INK)
    ax.text(0, 1.015, subtitle, transform=ax.transAxes, fontsize=8, color=_INK_2,
            ha="left", va="bottom")


def _style(ax, grid: str = "y") -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(_INK_2)
    ax.tick_params(colors=_INK_2, labelsize=8)
    ax.xaxis.label.set_color(_INK)
    ax.yaxis.label.set_color(_INK)
    if grid in ("y", "both"):
        ax.grid(True, axis="y", color=_GRID, linewidth=0.6)
    if grid in ("x", "both"):
        ax.grid(True, axis="x", color=_GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def _legend(fig, ax, order: Sequence[str] | None = None) -> None:
    handles, labels = ax.get_legend_handles_labels()
    if order:
        pairs = sorted(zip(handles, labels, strict=True),
                       key=lambda hl: order.index(hl[1]) if hl[1] in order else len(order))
        handles, labels = [h for h, _ in pairs], [lab for _, lab in pairs]
    if handles:
        fig.legend(handles, labels, loc="outside lower center", ncol=min(len(labels), 4),
                   frameon=False, fontsize=8, labelcolor=_INK)


# --------------------------------------------------------------------------- command line


def main(argv: Sequence[str] | None = None) -> int:
    """``jetlag plot``: graphs from results files or a latency trace."""
    import argparse  # noqa: PLC0415

    ap = argparse.ArgumentParser(
        prog="jetlag plot", description="Draw a graph from results files or a latency trace.")
    sub = ap.add_subparsers(dest="kind", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("results", nargs="+", help="CSV files, directories or globs")
    common.add_argument("--by", default="strategy", help="column naming a line (default strategy)")
    common.add_argument("--where", action="append", default=[], metavar="COLUMN=VALUE",
                        help="keep matching episodes; repeatable; VALUE may be a,b,c")
    common.add_argument("--title", default=None)
    common.add_argument("--out", default=None, help="image file (default KIND.png)")
    metrics = ", ".join(METRICS)
    p = sub.add_parser("tolerance", parents=[common], help="a metric against latency")
    p.add_argument("--metric", default="success", help=f"one of: {metrics}")
    p = sub.add_parser("tradeoff", parents=[common], help="success against jerk at one latency")
    p.add_argument("--latency-ms", type=float, default=None)
    p.add_argument("--x", default="jerk", help=f"one of: {metrics}")
    p.add_argument("--y", default="success")
    p = sub.add_parser("compare", parents=[common],
                       help="dots per value of a column (e.g. inflight) for each strategy")
    p.add_argument("--across", default="inflight")
    p.add_argument("--metric", default="success", help=f"one of: {metrics}")
    p.add_argument("--latency-ms", type=float, default=None)
    p = sub.add_parser("latency", help="a latency trace from jetlag measure --out")
    p.add_argument("trace")
    p.add_argument("--title", default=None)
    p.add_argument("--out", default=None, help="image file (default latency.png)")
    args = ap.parse_args(argv)

    out = args.out or f"{args.kind}.png"
    try:
        if args.kind == "latency":
            latency(args.trace, out, title=args.title)
        else:
            where = {}
            for item in args.where:
                column, sep, value = item.partition("=")
                if not sep:
                    ap.error(f"--where {item!r}: expected COLUMN=VALUE")
                where[column] = value.split(",") if "," in value else value
            common_kw = {"by": args.by, "where": where or None, "title": args.title}
            if args.kind == "tolerance":
                tolerance(args.results, out, metric=args.metric, **common_kw)
            elif args.kind == "tradeoff":
                tradeoff(args.results, out, latency_ms=args.latency_ms, x=args.x, y=args.y,
                         **common_kw)
            else:
                compare(args.results, out, metric=args.metric, across=args.across,
                        latency_ms=args.latency_ms, **common_kw)
    except (ValueError, OSError) as exc:
        print(f"jetlag plot: {exc}")
        return 2
    print(out)
    return 0
