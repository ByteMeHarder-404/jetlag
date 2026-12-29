"""Benchmark videos: frames saved by benchmarks/run.py, and scripts/make_video.py's checks."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from jetlag import EuclideanSpace, RecedingHorizon
from jetlag.results import Episode
from jetlag.sim import MockAlohaEnv

ROOT = Path(__file__).resolve().parents[1]


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


run = load("bench_run", ROOT / "benchmarks" / "run.py")
Shared = load("batch_fakes", ROOT / "tests" / "test_batch.py").Shared
video = load("make_video", ROOT / "scripts" / "make_video.py")
STRATEGIES = list(video.LABELS)


def batched(tmp_path, frames_for):
    built = SimpleNamespace(shared=Shared(), make_env=lambda: MockAlohaEnv(max_steps=60))
    return run.run_cell_batched(
        built, lambda seed: RecedingHorizon(k=6), [3, 4, 5], lambda seed: 100.0,
        EuclideanSpace(), {"rate_hz": 50.0}, frames_for, "obs", 64)


def test_saving_frames_leaves_a_batched_cell_unchanged(tmp_path):
    pytest.importorskip("PIL")  # frames are shrunk as they are taken
    plain = batched(tmp_path, lambda seed: None)
    path = tmp_path / "receding_horizon_100ms_s4.npz"
    framed = batched(tmp_path, lambda seed: path if seed == 4 else None)
    for (a, _), (b, _) in zip(plain, framed, strict=True):
        assert a.success == b.success and a.n_ticks == b.n_ticks
        assert np.array_equal(a.log.actions, b.log.actions)
    saved = np.load(path)
    assert saved["frames"].shape[0] == framed[1][0].n_ticks + 1  # reset, then every tick
    assert max(saved["frames"].shape[1:3]) <= 64
    assert int(saved["success"]) == int(framed[1][0].success) and int(saved["seed"]) == 4


def test_render_source_uses_the_environments_own_view():
    pytest.importorskip("PIL")

    class Env(MockAlohaEnv):
        def render(self):
            return np.full((300, 200, 3), 7, dtype=np.uint8)

    tap = run.FrameTap(Env(max_steps=5), source="render", size=150)
    tap.reset(seed=0)
    assert tap.frames[0].shape == (150, 100, 3) and tap.frames[0].max() == 7


def episodes(outcomes: dict[int, tuple[int, ...]], jerk: dict[int, float]) -> dict:
    out = {}
    for seed, row in outcomes.items():
        for strategy, ok in zip(STRATEGIES, row, strict=True):
            out[(strategy, seed)] = Episode(backend="x", strategy=strategy, latency_ms=500.0,
                                            seed=seed, success=ok, k=10, window=10,
                                            jerk=jerk[seed], mean_boundary_jump=0.0)
    return out


def test_the_rule_takes_the_most_common_pattern_and_the_median_episode():
    common, other = (0, 1, 1, 1), (1, 1, 1, 1)
    outcomes = {1: common, 2: common, 3: common, 4: other, 5: other}
    jerk = {1: 10.0, 2: 50.0, 3: 30.0, 4: 30.0, 5: 30.0}
    c = video.candidates(episodes(outcomes, jerk), STRATEGIES)
    assert c["count"] == 3 and c["total"] == 5
    assert c["seeds"] == [3, 1, 2]  # median 30, then 10 before 50 (equal distance, lower seed)


def test_a_tie_goes_to_the_pattern_the_success_rates_make_likelier():
    a, b = (0, 1, 0, 1), (1, 0, 1, 0)
    outcomes = {1: a, 2: a, 3: b, 4: b, 5: (0, 1, 1, 1), 6: (0, 1, 1, 1), 7: (0, 1, 0, 1)}
    c = video.candidates(episodes(outcomes, dict.fromkeys(outcomes, 1.0)), STRATEGIES)
    assert tuple(c["pattern"].values()) == a


def write_frames(directory: Path, seed: int, success: dict[str, int]):
    directory.mkdir(parents=True, exist_ok=True)
    for strategy, ok in success.items():
        np.savez_compressed(directory / f"{strategy}_500ms_s{seed}.npz",
                            frames=np.zeros((4, 32, 32, 3), np.uint8), success=ok, n_ticks=3,
                            rate_hz=20.0, seed=seed)


def test_a_video_is_only_written_for_the_published_episode(tmp_path):
    pytest.importorskip("PIL")
    published = episodes({7: (0, 1, 1, 1), 8: (0, 1, 1, 1)}, {7: 1.0, 8: 1.0})
    write_frames(tmp_path / "f", 7, dict(zip(STRATEGIES, (1, 1, 1, 1), strict=True)))  # differs
    write_frames(tmp_path / "f", 8, dict(zip(STRATEGIES, (0, 1, 1, 1), strict=True)))
    args = SimpleNamespace(from_frames=str(tmp_path / "f"), seeds=[7, 8], rerun=None,
                           latency_ms=500.0, name=None, backend="libero", every=1,
                           panel=(32, 32), out_dir=str(tmp_path / "out"))
    assert video.from_frames(args, STRATEGIES, published) == 0
    assert [p.name for p in (tmp_path / "out").glob("*.gif")] == ["libero_500ms_seed8.gif"]

    args.seeds, args.out_dir = [7], str(tmp_path / "none")
    assert video.from_frames(args, STRATEGIES, published) == 1
    assert not (tmp_path / "none").exists()


def test_the_outcome_labels_keep_their_colours_on_a_busy_scene():
    pytest.importorskip("PIL")
    rng = np.random.default_rng(0)
    runs = [{"title": t, "frames": list(rng.integers(0, 256, (4, 64, 64, 3), np.uint8)),
             "success": ok, "n_ticks": 3} for t, ok in (("a", True), ("b", False))]
    frames = video.compose(runs, (64, 64), every=1)
    last = np.asarray(video.gif_images(frames)[-1].convert("RGB"))
    for colour in (video.GREEN, video.ORANGE):
        assert (last == colour).all(axis=-1).any(), colour
