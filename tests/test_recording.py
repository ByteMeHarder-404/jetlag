"""Recording, replay and the call budget — the machinery that protects a
metered API from careless development.

Every test here runs with no network. That is the point: the whole PokeBot
integration has to be rehearsable offline, or the first real call is also the
first test of the code around it.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from jetlag import Executor, Observation, RecedingHorizon
from jetlag.backends.base import Backend
from jetlag.backends.recording import (
    BudgetExhausted,
    CallBudget,
    RecordedBackend,
    ReplayMiss,
    observation_key,
)
from jetlag.sim import MockAlohaEnv, rollout_env

HORIZON, DIM = 8, 4


class CountingBackend(Backend):
    """Stands in for a metered API: counts calls and returns something unique."""

    def __init__(self, horizon: int = HORIZON, action_dim: int = DIM):
        self.horizon = horizon
        self.action_dim = action_dim
        self.rate_hz = 30.0
        self.n_calls = 0

    def predict(self, obs: Observation) -> np.ndarray:
        self.n_calls += 1
        base = float(obs.tick) + 100.0 * self.n_calls
        return np.full((self.horizon, self.action_dim), base) + np.arange(self.horizon)[:, None]


def observations(n: int = 5, dim: int = DIM):
    return [Observation(tick=t, state=np.full(dim, float(t))) for t in range(n)]


# --- the budget --------------------------------------------------------------


def test_budget_refuses_calls_past_the_limit(tmp_path):
    budget = CallBudget(limit=3, path=tmp_path / "b.json")
    for _ in range(3):
        budget.check()
        budget.record()
    with pytest.raises(BudgetExhausted, match="3/3 calls used"):
        budget.check()


def test_budget_survives_the_process(tmp_path):
    """A budget that resets on restart is not a budget."""
    path = tmp_path / "b.json"
    first = CallBudget(limit=5, path=path)
    first.record(purpose="one")
    first.record(purpose="two")

    second = CallBudget(limit=5, path=path)
    assert second.used == 2
    assert second.remaining == 3


def test_budget_file_cannot_silently_widen_the_cap(tmp_path):
    """Reopening with a larger limit must not grant extra calls."""
    path = tmp_path / "b.json"
    CallBudget(limit=5, path=path).record()
    assert CallBudget(limit=500, path=path).limit == 5


def test_corrupt_budget_file_is_not_treated_as_empty(tmp_path):
    """Failing open on an unreadable budget would reset the cap to zero used."""
    path = tmp_path / "b.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(RuntimeError, match="unreadable"):
        CallBudget(limit=5, path=path)


def test_budget_records_an_audit_trail(tmp_path):
    path = tmp_path / "b.json"
    budget = CallBudget(limit=5, path=path, name="pokebot")
    budget.record(status="ok", tick=3)
    saved = json.loads(path.read_text(encoding="utf-8"))

    assert saved["used"] == 1 and saved["remaining"] == 4
    assert saved["log"][0]["status"] == "ok" and saved["log"][0]["tick"] == 3
    assert "at" in saved["log"][0]


def test_budget_counts_failed_calls(tmp_path):
    """A failed request may still have been metered; assume it was."""

    class Failing(Backend):
        horizon, action_dim, rate_hz = HORIZON, DIM, 30.0

        def predict(self, obs):
            raise RuntimeError("500 from the far side")

    budget = CallBudget(limit=2, path=tmp_path / "b.json")
    backend = RecordedBackend(Failing(), tmp_path / "rec", mode="record", budget=budget)
    with pytest.raises(RuntimeError, match="500"):
        backend.predict(observations(1)[0])
    assert budget.used == 1


def test_budget_stops_a_runaway_loop(tmp_path):
    budget = CallBudget(limit=3, path=tmp_path / "b.json")
    inner = CountingBackend()
    backend = RecordedBackend(inner, tmp_path / "rec", mode="record", budget=budget)

    with pytest.raises(BudgetExhausted):
        for obs in observations(10):
            backend.predict(obs)
    assert inner.n_calls == 3, "the cap must bind the inner backend, not just the counter"


# --- recording and replay ----------------------------------------------------


def test_record_then_replay_reproduces_the_answers(tmp_path):
    inner = CountingBackend()
    recorder = RecordedBackend(inner, tmp_path / "rec", mode="record")
    recorded = [recorder.predict(obs) for obs in observations()]
    assert inner.n_calls == 5

    replay = RecordedBackend(None, tmp_path / "rec", mode="replay")
    replayed = [replay.predict(obs) for obs in observations()]

    for a, b in zip(recorded, replayed, strict=False):
        np.testing.assert_array_equal(a, b)
    assert replay.n_served == 5


def test_replay_needs_no_inner_backend_or_key(tmp_path):
    """The demo has to keep working after the preview ends."""
    RecordedBackend(CountingBackend(), tmp_path / "rec", mode="record").predict(observations(1)[0])
    replay = RecordedBackend(None, tmp_path / "rec", mode="replay")
    assert replay.predict(observations(1)[0]).shape == (HORIZON, DIM)


def test_replay_reports_a_miss_clearly(tmp_path):
    RecordedBackend(CountingBackend(), tmp_path / "rec", mode="record").predict(observations(1)[0])
    replay = RecordedBackend(None, tmp_path / "rec", mode="replay")

    unseen = Observation(tick=99, state=np.full(DIM, 42.0))
    with pytest.raises(ReplayMiss, match="no recorded answer"):
        replay.predict(unseen)


def test_replay_by_sequence_ignores_the_observation(tmp_path):
    """Sequence matching reproduces an episode even when the world is not
    bit-identical — the robust choice for a demo."""
    recorder = RecordedBackend(CountingBackend(), tmp_path / "rec", mode="record")
    expected = [recorder.predict(obs) for obs in observations(3)]

    replay = RecordedBackend(None, tmp_path / "rec", mode="replay", match="sequence")
    drifted = [Observation(tick=t, state=np.full(DIM, t + 0.5)) for t in range(3)]
    for want, obs in zip(expected, drifted, strict=False):
        np.testing.assert_array_equal(replay.predict(obs), want)


def test_replay_by_sequence_restarts_on_reset(tmp_path):
    recorder = RecordedBackend(CountingBackend(), tmp_path / "rec", mode="record")
    first = recorder.predict(observations(1)[0])

    replay = RecordedBackend(None, tmp_path / "rec", mode="replay", match="sequence")
    replay.predict(observations(1)[0])
    replay.reset()
    np.testing.assert_array_equal(replay.predict(observations(1)[0]), first)


def test_cache_mode_calls_once_per_distinct_observation(tmp_path):
    inner = CountingBackend()
    cache = RecordedBackend(inner, tmp_path / "rec", mode="cache")

    for _ in range(4):
        for obs in observations(3):
            cache.predict(obs)

    assert inner.n_calls == 3, "repeat observations must be served from disk"
    assert cache.n_served == 9


def test_cache_survives_a_restart(tmp_path):
    inner = CountingBackend()
    RecordedBackend(inner, tmp_path / "rec", mode="cache").predict(observations(1)[0])

    second_inner = CountingBackend()
    again = RecordedBackend(second_inner, tmp_path / "rec", mode="cache")
    again.predict(observations(1)[0])
    assert second_inner.n_calls == 0


def test_observation_key_is_stable_and_discriminating():
    a = Observation(tick=1, state=np.array([1.0, 2.0]))
    same_state_other_tick = Observation(tick=9, state=np.array([1.0, 2.0]))
    different = Observation(tick=1, state=np.array([1.0, 2.5]))

    assert observation_key(a) == observation_key(same_state_other_tick)
    assert observation_key(a) != observation_key(different)


def test_observation_key_tolerates_tiny_float_noise():
    """Hashing exact float bytes makes the cache miss for invisible reasons."""
    a = Observation(tick=0, state=np.array([1.0, 2.0]))
    b = Observation(tick=0, state=np.array([1.0 + 1e-12, 2.0]))
    assert observation_key(a) == observation_key(b)


def test_observation_key_includes_image_and_instruction():
    state = np.array([1.0, 2.0])
    plain = Observation(tick=0, state=state)
    with_image = Observation(tick=0, state=state, image=np.ones((4, 4, 3), dtype=np.uint8))
    with_text = Observation(tick=0, state=state, instruction="pick up the cube")

    keys = {observation_key(plain), observation_key(with_image), observation_key(with_text)}
    assert len(keys) == 3


def test_recording_stores_measured_latency(tmp_path):
    recorder = RecordedBackend(CountingBackend(), tmp_path / "rec", mode="record")
    for obs in observations(3):
        recorder.predict(obs)

    latencies = recorder.latencies_ms()
    assert latencies.shape == (3,)
    assert (latencies >= 0).all()


def test_manifest_is_readable_and_complete(tmp_path):
    recorder = RecordedBackend(CountingBackend(), tmp_path / "rec", mode="record")
    for obs in observations(2):
        recorder.predict(obs)

    manifest = json.loads((tmp_path / "rec" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["horizon"] == HORIZON and manifest["action_dim"] == DIM
    assert len(manifest["entries"]) == 2
    assert all((tmp_path / "rec" / e["file"]).exists() for e in manifest["entries"])


# --- end to end through the executor ----------------------------------------


def test_a_recorded_episode_replays_through_the_executor(tmp_path):
    """The thing the PokeBot demo depends on: record once, replay for ever."""
    env = MockAlohaEnv(action_dim=DIM, max_steps=60)

    recorder = RecordedBackend(CountingBackend(), tmp_path / "rec", mode="record")
    live = rollout_env(Executor(recorder, RecedingHorizon(k=4), latency=2), env, seed=0)

    replay = RecordedBackend(None, tmp_path / "rec", mode="replay", match="sequence")
    offline = rollout_env(Executor(replay, RecedingHorizon(k=4), latency=2), env, seed=0)

    np.testing.assert_allclose(live.log.actions, offline.log.actions)
    assert replay.n_served == live.log.n_requests


def test_replay_mode_refuses_to_start_without_a_recording(tmp_path):
    with pytest.raises(FileNotFoundError, match="no recording"):
        RecordedBackend(None, tmp_path / "missing", mode="replay")


def test_record_mode_requires_an_inner_backend(tmp_path):
    with pytest.raises(ValueError, match="needs an inner backend"):
        RecordedBackend(None, tmp_path / "rec", mode="record")
