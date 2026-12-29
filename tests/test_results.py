"""The on-disk results format: episodes, legacy layouts, manifests."""

from __future__ import annotations

import csv
import json
import math

import pytest

from jetlag.results import (
    EPISODE_FIELDS,
    SCHEMA,
    Episode,
    EpisodeWriter,
    Manifest,
    ResultsError,
    load_episodes,
    read_manifest,
    write_manifest,
)

# The three layouts benchmarks/run.py has written since 0.1.0, oldest first.
OLD = ["backend", "strategy", "k", "window", "latency_ms", "latency_ticks", "seed", "success",
       "n_ticks", "n_requests", "n_switches", "n_stalls", "jerk", "mean_boundary_jump",
       "max_boundary_jump", "wall_s"]
MID = OLD[:6] + ["latency_cv", "realized_latency_ms"] + OLD[6:]


def write(path, header, rows):
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=header, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    return path


def row(**kw):
    base = {"backend": "mock", "strategy": "open_loop", "k": 20, "window": 20,
            "latency_ms": 0.0, "latency_ticks": 0, "latency_cv": 0.0, "realized_latency_ms": 0.0,
            "request_delay": "0", "blend_steps": "", "blend_weight": "", "seed": 0, "success": 1,
            "n_ticks": 300, "n_requests": 3, "n_switches": 2, "n_stalls": 0, "jerk": 1.5,
            "mean_boundary_jump": 0.1, "max_boundary_jump": 0.2, "wall_s": 0.5}
    base.update(kw)
    return base


def test_round_trip():
    ep = Episode.from_row(row(strategy="lerobot_aligned", blend_steps=8, blend_weight=0.5))
    assert ep.blend_steps == 8 and ep.blend_weight == 0.5 and ep.success is True
    again = Episode.from_row(ep.to_row())
    assert again == ep
    assert list(ep.to_row()) == EPISODE_FIELDS
    assert ep.seam == ep.mean_boundary_jump


@pytest.mark.parametrize("header", [OLD, MID, EPISODE_FIELDS])
def test_every_historical_layout_reads(tmp_path, header):
    f = write(tmp_path / "x.csv", header, [row(latency_ms=200.0, realized_latency_ms=200.0)])
    (ep,) = load_episodes(f)
    assert ep.latency_ms == 200.0
    assert ep.latency_cv == 0.0
    assert ep.request_delay == "0"
    assert ep.realized_latency_ms == 200.0  # implied when the column did not exist
    assert ep.blend_steps is None


def test_notes_and_partial_lines_are_skipped(tmp_path):
    f = write(tmp_path / "x.csv", EPISODE_FIELDS, [row(seed=0), row(seed="# rerun below")])
    with f.open("a", encoding="utf-8") as fh:
        fh.write("mock,open_loop,20,20,0.0,0")  # killed mid-row
    assert [e.seed for e in load_episodes(f)] == [0]


def test_directories_globs_and_missing(tmp_path):
    (tmp_path / "a").mkdir()
    write(tmp_path / "a" / "one.csv", EPISODE_FIELDS, [row(seed=1)])
    write(tmp_path / "two.csv", EPISODE_FIELDS, [row(seed=2)])
    assert sorted(e.seed for e in load_episodes(tmp_path)) == [1, 2]
    assert [e.seed for e in load_episodes(str(tmp_path / "t*.csv"))] == [2]
    with pytest.raises(ResultsError):
        load_episodes(tmp_path / "nothing_here_*.csv")


def test_not_an_episode_file(tmp_path):
    f = tmp_path / "x.csv"
    f.write_text("a,b\n1,2\n", encoding="utf-8")
    with pytest.raises(ResultsError, match="missing columns"):
        load_episodes(f)


def test_duplicates_kept_once_conflicts_refused(tmp_path):
    write(tmp_path / "a.csv", EPISODE_FIELDS, [row(seed=3)])
    write(tmp_path / "b.csv", EPISODE_FIELDS, [row(seed=3)])
    assert len(load_episodes(tmp_path)) == 1
    assert len(load_episodes(tmp_path, dedupe=False)) == 2
    write(tmp_path / "c.csv", EPISODE_FIELDS, [row(seed=3, success=0)])
    with pytest.raises(ResultsError, match="different runs"):
        load_episodes(tmp_path)


def test_writer_flushes_rows(tmp_path):
    path = tmp_path / "w.csv"
    with EpisodeWriter(path) as w:
        w.write(Episode.from_row(row(seed=7)))
        assert [e.seed for e in load_episodes(path)] == [7]  # readable before close


def test_manifest_round_trip(tmp_path):
    m = Manifest(protocol="mock/v1", preset="mock", seeds=[0, 1],
                 strategies={"open_loop": {"class": "OpenLoop"}}).stamp()
    assert m.jetlag and m.created_utc and "python" in m.machine
    path = write_manifest(tmp_path / "manifest.json", m)
    back = read_manifest(path)
    assert back == m and back.schema == SCHEMA


def test_legacy_meta_is_read(tmp_path):
    path = tmp_path / "x.meta.json"
    path.write_text(json.dumps({"backend": "pusht", "episodes": 3, "seed0": 200,
                                "strategies": ["open_loop"], "latencies_ms": [0.0],
                                "machine": {"python": "3.13"}}), encoding="utf-8")
    m = read_manifest(path)
    assert m.schema == "legacy" and m.preset == "pusht"
    assert m.seeds == [200, 201, 202] and m.extra["episodes"] == 3


def test_committed_results_all_load():
    """Every committed result file must stay readable by the current loader."""
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent / "benchmarks" / "results"
    for sub in ("aloha_curve", "pusht", "lerobot", "receding_horizon", "aloha_jitter",
                "libero", "libero_trace"):
        episodes = load_episodes(root / sub, dedupe=False)
        assert episodes, sub
        assert all(not math.isnan(e.latency_ms) for e in episodes)


def test_old_files_read_as_the_default_scheduling(tmp_path):
    (ep,) = load_episodes(write(tmp_path / "x.csv", MID, [row()]))
    assert ep.inflight == "wait" and ep.max_inflight is None and ep.servers is None
    assert ep.latency_model == "" and ep.overhead_ms == 0.0
    assert ep.n_wasted is None  # not recorded before 0.3.0
    assert math.isnan(ep.effective_latency_ms) and math.isnan(ep.mean_action_age_ms)


def test_scheduling_columns_round_trip_and_separate_runs(tmp_path):
    sup = row(seed=3, inflight="supersede", max_inflight=2, servers=1,
              latency_model="ar1(mean=300,cv=0.5,rho=0.8)", overhead_ms=25.0,
              effective_latency_ms=330.0, mean_action_age_ms=410.0, n_wasted=4)
    ep = Episode.from_row(sup)
    assert Episode.from_row(ep.to_row()) == ep
    assert (ep.inflight, ep.max_inflight, ep.servers, ep.n_wasted) == ("supersede", 2, 1, 4)
    # The same seed under another policy is another run, not a conflict.
    write(tmp_path / "a.csv", EPISODE_FIELDS, [row(seed=3)])
    write(tmp_path / "b.csv", EPISODE_FIELDS, [row(seed=3, success=0, inflight="cancel")])
    assert len(load_episodes(tmp_path)) == 2


def test_v1_protocols_refuse_other_scheduling():
    from jetlag.bench import get

    protocol = get("mock/v1")
    base = row(backend=protocol.preset, k=protocol.k, window=protocol.window)
    assert protocol.accepts(Episode.from_row(base))
    for change in ({"inflight": "supersede"}, {"servers": 1},
                   {"latency_model": "ar1(mean=300,cv=0.5,rho=0.8)"}):
        assert not protocol.accepts(Episode.from_row({**base, **change}))
