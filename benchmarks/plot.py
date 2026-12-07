"""Turn a sweep CSV into the headline figure and a table view.

Three panels, one measure each, sharing a latency axis: task success, overall
smoothness, and the seam discontinuity. Deliberately never two y-scales on one
panel — the measures have different units and a dual axis would let the reader
infer a relationship from whatever scaling was chosen.

Writes a light and a dark PNG (GitHub serves the matching one through a
``<picture>`` element) plus a Markdown table, which is also what makes the
figure accessible: two of the four series sit below 3:1 contrast on a light
surface, so the numbers have to be readable as text somewhere.
"""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Fixed hue order. Colour follows the strategy, never its rank, so filtering
# the sweep down to fewer strategies never repaints the survivors.
PALETTE = {
    "light": {
        "open_loop": "#2a78d6",
        "receding_horizon": "#eb6834",
        "temporal_ensemble": "#1baf7a",
        "latency_aware_blend": "#eda100",
        "lerobot_aligned": "#8a5cc7",
        "surface": "#fcfcfb",
        "text": "#1a1a19",
        "muted": "#5f5e56",
        "grid": "#e4e3dd",
    },
    "dark": {
        "open_loop": "#3987e5",
        "receding_horizon": "#d95926",
        "temporal_ensemble": "#199e70",
        "latency_aware_blend": "#c98500",
        "lerobot_aligned": "#a07ad9",
        "surface": "#1a1a19",
        "text": "#f0efec",
        "muted": "#c3c2b7",
        "grid": "#333330",
    },
}

LABELS = {
    "open_loop": "open loop",
    "receding_horizon": "receding horizon",
    "temporal_ensemble": "temporal ensemble",
    "latency_aware_blend": "latency-aware blend",
}
ORDER = list(LABELS)

PANELS = [
    ("success", "Task success", "fraction of episodes", False),
    ("jerk", "Smoothness", "jerk (lower is better, log)", True),
    ("mean_boundary_jump", "Seam discontinuity", "jump at takeover (log)", True),
]


def read_rows(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as fh:
        return [row for row in csv.DictReader(fh)]


def mean_ci(values: list[float]) -> tuple[float, float]:
    """Mean and a 95% half-width. Returns (mean, 0) for a single sample."""
    n = len(values)
    if n == 0:
        return math.nan, 0.0
    mean = sum(values) / n
    if n < 2:
        return mean, 0.0
    var = sum((v - mean) ** 2 for v in values) / (n - 1)
    return mean, 1.96 * math.sqrt(var / n)


def aggregate(rows: list[dict]) -> dict:
    """{(strategy, metric): [(latency_ms, mean, ci), ...]} sorted by latency."""
    cells: dict = defaultdict(list)
    for row in rows:
        key = (row["strategy"], float(row["latency_ms"]))
        cells[key].append(row)

    out: dict = defaultdict(list)
    for (strategy, latency), group in sorted(cells.items(), key=lambda kv: kv[0][1]):
        for metric, _, _, _ in PANELS:
            values = [float(r[metric]) for r in group if r.get(metric) not in (None, "")]
            mean, ci = mean_ci(values)
            out[(strategy, metric)].append((latency, mean, ci))
    for key in out:
        out[key].sort()
    return out


def draw(agg: dict, strategies: list[str], mode: str, title: str, out_path: Path) -> None:
    colors = PALETTE[mode]
    fig, axes = plt.subplots(1, len(PANELS), figsize=(14.5, 4.6), constrained_layout=True)
    fig.patch.set_facecolor(colors["surface"])

    for ax, (metric, panel_title, ylabel, log) in zip(axes, PANELS, strict=False):
        ax.set_facecolor(colors["surface"])
        for strategy in strategies:
            series = agg.get((strategy, metric))
            if not series:
                continue
            xs = [p[0] for p in series]
            ys = [p[1] for p in series]
            cis = [p[2] for p in series]
            color = colors[strategy]
            if log:
                ys = [max(y, 1e-9) for y in ys]
            ax.plot(
                xs, ys, color=color, linewidth=2.0, marker="o", markersize=5,
                markeredgecolor=colors["surface"], markeredgewidth=1.2,
                label=LABELS[strategy], zorder=3,
            )
            if not log and any(cis):
                lower = [y - c for y, c in zip(ys, cis, strict=True)]
                upper = [y + c for y, c in zip(ys, cis, strict=True)]
                ax.fill_between(
                    xs, lower, upper,
                    color=color, alpha=0.15, linewidth=0, zorder=2,
                )

        # Series that coincide exactly hide one another: only the last drawn is
        # visible, and the panel silently looks like a single strategy. Say so
        # rather than letting the reader assume the others are missing.
        drawn = [agg.get((s, metric)) for s in strategies]
        values = [p[1] for series in drawn if series for p in series]
        if values and (max(values) - min(values)) < 1e-9:
            ax.annotate(
                "all strategies identical here",
                xy=(0.5, 0.5), xycoords="axes fraction", ha="center",
                color=colors["muted"], fontsize=9, style="italic",
            )

        ax.set_title(panel_title, color=colors["text"], fontsize=12, loc="left", pad=10)
        ax.set_xlabel("inference latency (ms)", color=colors["muted"], fontsize=10)
        ax.set_ylabel(ylabel, color=colors["muted"], fontsize=10)
        if log:
            ax.set_yscale("log")
        else:
            ax.set_ylim(-0.03, 1.03)
        ax.grid(True, color=colors["grid"], linewidth=0.8, alpha=0.9, zorder=0)
        ax.set_axisbelow(True)
        ax.tick_params(colors=colors["muted"], labelsize=9)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(colors["grid"])

    # Direct labels on the last panel: identity must not rest on colour alone,
    # and two hues fall below 3:1 against the light surface.
    last = axes[-1]
    metric = PANELS[-1][0]

    # Place the labels in display space and push apart any that would collide.
    # Two strategies converging at the right edge is exactly the case where a
    # direct label is most needed and most likely to be unreadable, so the
    # separation is computed rather than hoped for. The leader offset keeps a
    # nudged label visibly attached to its own line.
    last.figure.canvas.draw()  # settle the limits, or the transform is stale
    placed: list[tuple[str, float, float, float]] = []
    for strategy in strategies:
        series = agg.get((strategy, metric))
        if not series:
            continue
        x, y, _ = series[-1]
        _, display_y = last.transData.transform((x, max(y, 1e-9)))
        placed.append((strategy, x, max(y, 1e-9), display_y))

    placed.sort(key=lambda item: item[3])
    min_gap = 11.0  # points; fontsize 8.5 plus breathing room
    for i in range(1, len(placed)):
        gap = placed[i][3] - placed[i - 1][3]
        if gap < min_gap:
            strategy, x, y, _ = placed[i]
            placed[i] = (strategy, x, y, placed[i - 1][3] + min_gap)

    for strategy, x, y, display_y in placed:
        _, anchor_y = last.transData.transform((x, y))
        shift = display_y - anchor_y
        last.annotate(
            LABELS[strategy],
            xy=(x, y),
            xytext=(6, shift),
            textcoords="offset points",
            color=colors["text"],
            fontsize=8.5,
            va="center",
            ha="left",
            arrowprops=(
                None
                if abs(shift) < 1.0
                else {
                    "arrowstyle": "-",
                    "color": colors["grid"],
                    "linewidth": 0.8,
                    "shrinkA": 1,
                    "shrinkB": 1,
                }
            ),
        )
    last.margins(x=0.42)  # room for the direct labels outside the last point
    # Margins can push the axis below zero, implying negative latency exists.
    left, right = last.get_xlim()
    if left < 0:
        last.set_xlim(0 - 0.02 * (right - 0), right)

    handles, labels = axes[0].get_legend_handles_labels()
    legend = fig.legend(
        handles, labels, loc="outside lower center", ncols=len(labels),
        frameon=False, fontsize=10,
    )
    for text in legend.get_texts():
        text.set_color(colors["text"])
    fig.suptitle(title, color=colors["text"], fontsize=13, x=0.006, ha="left")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, facecolor=colors["surface"])
    plt.close(fig)
    print(f"wrote {out_path}")


def write_table(agg: dict, strategies: list[str], out_path: Path, title: str) -> None:
    """The table view. Required relief for the low-contrast hues, and it makes
    the exact numbers quotable without reading them off a plot."""
    latencies = sorted({p[0] for key, series in agg.items() for p in series})
    lines = [f"# {title}", "", "Mean over seeds; +- is a 95% interval.", ""]
    for metric, panel_title, _, _ in PANELS:
        lines += [f"## {panel_title}", "", "| strategy | " + " | ".join(
            f"{lat:g} ms" for lat in latencies) + " |",
            "|---" * (len(latencies) + 1) + "|"]
        for strategy in strategies:
            series = {p[0]: (p[1], p[2]) for p in agg.get((strategy, metric), [])}
            cells = []
            for lat in latencies:
                if lat not in series:
                    cells.append("—")
                    continue
                mean, ci = series[lat]
                fmt = f"{mean:.3f}" if abs(mean) < 100 else f"{mean:.0f}"
                cells.append(f"{fmt} ± {ci:.3f}" if ci else fmt)
            lines.append(f"| {LABELS[strategy]} | " + " | ".join(cells) + " |")
        lines.append("")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {out_path}")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv", default="benchmarks/results/sweep.csv")
    p.add_argument("--out-dir", default="benchmarks/figures")
    p.add_argument("--name", default="latency_sweep")
    p.add_argument("--title", default=None)
    args = p.parse_args()

    csv_path = Path(args.csv)
    rows = read_rows(csv_path)
    if not rows:
        raise SystemExit(f"no rows in {csv_path}")

    agg = aggregate(rows)
    present = {row["strategy"] for row in rows}
    strategies = [s for s in ORDER if s in present] + sorted(present - set(ORDER))

    backend = rows[0].get("backend", "?")
    n_seeds = len({row["seed"] for row in rows})
    title = args.title or (
        f"Chunk stitching under inference latency — {backend} backend, {n_seeds} seeds"
    )

    out_dir = Path(args.out_dir)
    for mode in ("light", "dark"):
        suffix = "" if mode == "light" else "-dark"
        draw(agg, strategies, mode, title, out_dir / f"{args.name}{suffix}.png")
    write_table(agg, strategies, out_dir / f"{args.name}.md", title)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
