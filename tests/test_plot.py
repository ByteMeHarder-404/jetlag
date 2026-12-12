"""The timeline figure."""

from __future__ import annotations

import pytest

pytest.importorskip("matplotlib")

import matplotlib  # noqa: E402

matplotlib.use("Agg")

from jetlag import Executor, RecedingHorizon  # noqa: E402
from jetlag.backends.scripted import ScriptedBackend, circle_path  # noqa: E402
from jetlag.plot import timeline  # noqa: E402
from jetlag.sim import rollout  # noqa: E402


def log(inflight="wait", ms=600):
    b = ScriptedBackend(circle_path([0, 0], radius=1.0), horizon=40, noise=0.0, rate_hz=50.0)
    return rollout(Executor(b, RecedingHorizon(k=10), latency_ms=ms, inflight=inflight), 150)


def test_one_log_is_one_panel_with_counts(tmp_path):
    fig = timeline(log("cancel"), tmp_path / "t.png")
    assert (tmp_path / "t.png").stat().st_size > 1000
    (ax,) = fig.axes
    title = ax.get_title(loc="left")
    assert "wasted" in title and "stall tick" in title


def test_several_logs_share_the_tick_axis(tmp_path):
    fig = timeline({p: log(p) for p in ("wait", "supersede", "cancel")}, tmp_path / "t.svg",
                   start=20, stop=120, title="three policies")
    assert len(fig.axes) == 3
    assert [ax.get_title(loc="left").split(":")[0] for ax in fig.axes] == [
        "wait", "supersede", "cancel"]
    assert all(ax.get_xlim() == (20, 120) for ax in fig.axes)
    assert (tmp_path / "t.svg").read_text(encoding="utf-8").lstrip().startswith("<?xml")


def test_wasted_requests_are_marked():
    fig = timeline(log("cancel"))
    markers = [line for line in fig.axes[0].lines if line.get_marker() == "x"]
    assert markers, "cancelled requests should be marked"


def test_nothing_to_plot():
    with pytest.raises(ValueError):
        timeline({})
