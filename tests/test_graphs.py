"""Graphs of results and latency traces (jetlag.plot and ``jetlag plot``)."""

from __future__ import annotations

import pytest

pytest.importorskip("matplotlib")

import matplotlib  # noqa: E402

matplotlib.use("Agg")

from jetlag import plot  # noqa: E402
from jetlag.cli import main  # noqa: E402
from jetlag.measure import Measurement  # noqa: E402
from jetlag.results import Episode, EpisodeWriter  # noqa: E402

STRATS = ("open_loop", "receding_horizon", "temporal_ensemble", "latency_aware_blend")


def episodes(latencies=(0, 200, 400), inflight=("wait",), n=6):
    out = []
    for s_i, s in enumerate(STRATS):
        for lat in latencies:
            for pol in inflight:
                for seed in range(n):
                    out.append(Episode(
                        backend="mock", strategy=s, latency_ms=float(lat), seed=seed,
                        success=(seed + s_i + int(lat) // 200) % 3 != 0, k=10,
                        jerk=1000.0 * (s_i + 1) + seed, mean_boundary_jump=0.1 * s_i,
                        n_stalls=seed, inflight=pol,
                        max_inflight=None if pol == "wait" else 2))
    return out


def write(path, eps):
    with EpisodeWriter(path) as w:
        for e in eps:
            w.write(e)
    return path


def test_tolerance_draws_a_line_per_strategy_and_saves(tmp_path):
    fig = plot.tolerance(episodes(), tmp_path / "t.png")
    assert (tmp_path / "t.png").stat().st_size > 1000
    ax = fig.axes[0]
    lines = [ln for ln in ax.get_lines() if ln.get_label() in
             ("open loop", "receding horizon", "temporal ensemble", "latency-aware blend")]
    assert len(lines) == 4
    assert all(len(ln.get_xdata()) == 3 for ln in lines)
    names = {t.get_text() for t in ax.texts}
    assert "receding horizon" in names  # direct labels at the line ends


def test_baselines_keep_their_colour_whatever_else_is_shown():
    full = plot.tolerance(episodes()).axes[0]
    only = plot.tolerance(episodes(), where={"strategy": "temporal_ensemble"}).axes[0]

    def colour(ax, name):
        return next(ln.get_color() for ln in ax.get_lines() if ln.get_label() == name)

    assert colour(full, "temporal ensemble") == colour(only, "temporal ensemble")


def test_conditions_that_vary_split_lines_instead_of_averaging():
    eps = episodes(inflight=("wait", "supersede"))
    ax = plot.tolerance(eps).axes[0]
    labels = {ln.get_label() for ln in ax.get_lines()}
    assert "receding horizon \u00b7 supersede, max_inflight 2" in labels
    assert "receding horizon \u00b7 wait, max_inflight -" in labels


def test_other_metrics_and_bad_metric():
    plot.tolerance(episodes(), metric="jerk")
    with pytest.raises(ValueError, match="unknown metric"):
        plot.tolerance(episodes(), metric="speed")


def test_too_many_series_asks_to_narrow():
    eps = [e for e in episodes()] + [
        Episode(backend="mock", strategy=f"m{i}", latency_ms=0.0, seed=0, success=True)
        for i in range(6)]
    with pytest.raises(ValueError, match="where="):
        plot.tolerance(eps)


def test_tradeoff_needs_one_latency_and_labels_points(tmp_path):
    with pytest.raises(ValueError, match="pass latency_ms"):
        plot.tradeoff(episodes())
    with pytest.raises(ValueError, match="no episodes at 300"):
        plot.tradeoff(episodes(), latency_ms=300)
    fig = plot.tradeoff(episodes(), tmp_path / "x.png", latency_ms=200)
    names = {t.get_text() for t in fig.axes[0].texts}
    assert {"open loop", "latency-aware blend"} <= names


def test_compare_one_dot_per_policy_and_rows_not_split_by_inflight_limit():
    eps = episodes(latencies=(500,), inflight=("wait", "supersede", "cancel"))
    fig = plot.compare(eps, across="inflight")
    ax = fig.axes[0]
    assert [t.get_text() for t in ax.get_yticklabels()] == [
        "open loop", "receding horizon", "temporal ensemble", "latency-aware blend"]
    dots = [ln for ln in ax.get_lines() if ln.get_marker() == "o"]
    assert len(dots) == 12


def test_compare_colours_follow_the_policy_not_its_position():
    both = plot.compare(episodes(latencies=(500,), inflight=("wait", "cancel")))
    colours = {ln.get_label(): ln.get_color() for ln in both.axes[0].get_lines()
               if ln.get_label().startswith("inflight")}
    assert colours["inflight: cancel"] == plot._SLOTS[2]


def test_compare_refuses_more_than_three_values():
    import dataclasses

    eps = [dataclasses.replace(e, k=i % 4) for i, e in enumerate(episodes(latencies=(500,)))]
    with pytest.raises(ValueError, match="at most 3"):
        plot.compare(eps, across="k")


def test_latency_from_measurement_samples_and_file(tmp_path):
    m = Measurement([100.0, 120.0, 90.0, 300.0, 110.0, 105.0, 98.0, 130.0], label="gpu")
    fig = plot.latency(m, tmp_path / "l.png")
    assert "gpu: 8 calls" in fig._suptitle.get_text()
    path = m.save(tmp_path / "trace.csv")
    plot.latency(path)
    plot.latency([0.12, 0.15, 0.2, 0.11])


def test_cli_plot_commands(tmp_path, capsys):
    res = write(tmp_path / "r.csv", episodes(latencies=(0, 500), inflight=("wait", "supersede")))
    out = tmp_path / "g.png"
    assert main(["plot", "tolerance", str(res), "--where", "inflight=wait",
                 "--out", str(out)]) == 0
    assert out.stat().st_size > 1000
    assert main(["plot", "tradeoff", str(res), "--latency-ms", "500",
                 "--where", "inflight=wait", "--out", str(out)]) == 0
    assert main(["plot", "compare", str(res), "--latency-ms", "500", "--out", str(out)]) == 0
    m = Measurement([100.0, 120.0, 90.0, 300.0])
    trace = m.save(tmp_path / "trace.csv")
    assert main(["plot", "latency", str(trace), "--out", str(out)]) == 0
    assert main(["plot", "tradeoff", str(res), "--out", str(out)]) == 2
    assert "pass latency_ms" in capsys.readouterr().out


def test_measure_can_draw_its_trace(tmp_path, capsys):
    out = tmp_path / "lat.png"
    assert main(["measure", "--n", "20", "--warmup", "2", "--plot", str(out)]) == 0
    assert out.stat().st_size > 1000
    assert "graph:" in capsys.readouterr().out
