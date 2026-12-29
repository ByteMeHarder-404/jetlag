"""Built-in latency traces: the catalog, and the trace:builtin spec."""

from __future__ import annotations

import numpy as np
import pytest

from jetlag.latency import TraceLatency, parse_model
from jetlag.traces import available, catalog, load_builtin, write_trace


def test_the_shipped_catalog_loads_and_names_nothing_it_does_not_contain():
    # Every listed trace loads and matches the mean its catalog entry records;
    # a name that is not shipped says so instead of inventing a latency.
    names = available()
    assert isinstance(names, list)
    entries = catalog()
    for name in names:
        samples = load_builtin(name)
        assert len(samples) == entries[name]["n"] >= 100
        assert all(s > 0 for s in samples)
        assert np.mean(samples) == pytest.approx(entries[name]["mean_ms"], rel=1e-3)
    with pytest.raises(ValueError, match="no built-in trace"):
        load_builtin("no-such-policy-on-no-such-machine")


def test_a_written_trace_replays_through_the_spec(tmp_path):
    write_trace(
        "act-aloha-t4",
        [10.0, 12.0, 11.0, 40.0],
        {"policy": "lerobot/act_aloha_sim_transfer_cube_human", "hardware": "NVIDIA T4",
         "device": "cuda"},
        root=tmp_path,
    )
    assert available(tmp_path) == ["act-aloha-t4"]
    samples = load_builtin("act-aloha-t4", root=tmp_path)
    assert samples == [10.0, 12.0, 11.0, 40.0]

    from jetlag import traces

    original = traces._DIR
    traces._DIR = tmp_path
    try:
        model = parse_model("trace:builtin=act-aloha-t4,mode=sequential", seed=1)
        with pytest.raises(ValueError, match="not both"):
            parse_model("trace:builtin=act-aloha-t4,path=other.csv")
    finally:
        traces._DIR = original
    assert isinstance(model, TraceLatency)
    drawn = [model.draw_ms(t) for t in range(8)]
    assert set(drawn) <= {10.0, 12.0, 11.0, 40.0}
    assert np.mean(drawn) > 0
