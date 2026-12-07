"""Request delay and the port of LeRobot's aligned merge."""

from __future__ import annotations

import numpy as np
import pytest

from jetlag import (
    Executor,
    LatencyAwareBlend,
    LeRobotAlignedMerge,
    RecedingHorizon,
    TemporalEnsemble,
)
from jetlag.backends.scripted import ScriptedBackend, circle_path
from jetlag.sim import rollout


def run(strategy, latency=0, n_ticks=400, noise=0.05, horizon=40):
    backend = ScriptedBackend(circle_path([0, 0], radius=1.0), horizon=horizon, noise=noise, seed=3)
    executor = Executor(backend, strategy, latency=latency)
    return rollout(executor, n_ticks=n_ticks)


def request_ticks(log):
    return [r.t for r in log.records if r.requested]


# ---------------------------------------------------------------- request delay


def test_zero_delay_is_the_plain_rule():
    plain = run(RecedingHorizon(k=10), latency=4)
    explicit = run(RecedingHorizon(k=10, request_delay=0, seed=7), latency=4)
    assert np.array_equal(plain.actions, explicit.actions)
    assert request_ticks(plain) == request_ticks(explicit)


def test_fixed_delay_spaces_requests_by_k_plus_delay():
    log = run(RecedingHorizon(k=10, request_delay=3), latency=0)
    gaps = np.diff(request_ticks(log))
    assert set(gaps.tolist()) == {13}


def test_random_delay_varies_within_bounds_and_is_reproducible():
    a = request_ticks(run(RecedingHorizon(k=10, request_delay=(0, 6), seed=5), latency=0))
    b = request_ticks(run(RecedingHorizon(k=10, request_delay=(0, 6), seed=5), latency=0))
    c = request_ticks(run(RecedingHorizon(k=10, request_delay=(0, 6), seed=6), latency=0))
    assert a == b, "same seed must give the same schedule"
    assert a != c
    gaps = set(np.diff(a).tolist())
    assert gaps <= set(range(10, 17)) and len(gaps) > 3


def test_delay_applies_after_a_late_chunk_too():
    """When latency exceeds k the request is due the tick the chunk lands; the
    wait must still be added, or the delay does nothing exactly where it matters most."""
    log = run(RecedingHorizon(k=10, request_delay=5), latency=20)
    gaps = np.diff(request_ticks(log))[1:]
    assert set(gaps.tolist()) == {25}


@pytest.mark.parametrize("make", [
    lambda: TemporalEnsemble(k=10, request_delay=(0, 6), seed=1),
    lambda: LatencyAwareBlend(k=10, window=8, request_delay=(0, 6), seed=1),
    lambda: LeRobotAlignedMerge(k=10, blend_steps=5, request_delay=(0, 6), seed=1),
])
def test_subclass_reset_restarts_the_delay_sequence(make):
    """Subclasses override reset(); it must still reset the base's random state,
    or the second episode silently differs from the first."""
    strategy = make()
    first = request_ticks(run(strategy, latency=3))
    second = request_ticks(run(strategy, latency=3))  # same object, reset by the executor
    assert first == second


# ---------------------------------------------------------------- LeRobot aligned merge


@pytest.mark.parametrize("latency", [0, 6, 25])
def test_lerobot_default_is_receding_horizon(latency):
    """LeRobot's default for plain chunks is aligned with blend_steps=0: a
    time-aligned hard switch, which is RecedingHorizon."""
    rh = run(RecedingHorizon(k=10), latency=latency)
    lr = run(LeRobotAlignedMerge(k=10, blend_steps=0), latency=latency)
    assert np.array_equal(rh.actions, lr.actions)


def test_lerobot_blend_is_a_constant_weight_then_a_switch():
    k, steps, w, latency = 10, 4, 0.25, 3
    strategy = LeRobotAlignedMerge(k=k, blend_steps=steps, blend_weight=w)
    plain = run(RecedingHorizon(k=k), latency=latency)  # the incoming chunk, unblended
    log = run(strategy, latency=latency)
    switches = log.switch_ticks
    assert switches, "need at least one takeover to check"
    t = switches[2]
    # Before the takeover both runs are on the same plan.
    assert np.allclose(log.actions[t - 1], plain.actions[t - 1])
    # During the blend: never equal to the incoming chunk alone (w < 1)...
    for j in range(steps):
        assert not np.allclose(log.actions[t + j], plain.actions[t + j])
    # ...and after it, exactly the incoming chunk.
    assert np.allclose(log.actions[t + steps], plain.actions[t + steps])


def test_lerobot_blend_weight_one_is_a_hard_switch():
    a = run(LeRobotAlignedMerge(k=10, blend_steps=8, blend_weight=1.0), latency=4)
    b = run(RecedingHorizon(k=10), latency=4)
    assert np.array_equal(a.actions, b.actions)


def test_lerobot_blend_components_leaves_other_dims_alone():
    plain = run(RecedingHorizon(k=10), latency=3)
    log = run(LeRobotAlignedMerge(k=10, blend_steps=5, components=[0]), latency=3)
    assert np.array_equal(log.actions[:, 1], plain.actions[:, 1])
    assert not np.array_equal(log.actions[:, 0], plain.actions[:, 0])


def test_lerobot_validation():
    with pytest.raises(ValueError):
        LeRobotAlignedMerge(blend_weight=0)
    with pytest.raises(ValueError):
        LeRobotAlignedMerge(blend_steps=-1)
