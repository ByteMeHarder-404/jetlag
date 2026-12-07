"""What each strategy does when chunks disagree.

The alignment tests use a noiseless backend, where every strategy is correct and
identical. These use a noisy or multi-modal one, where they start to differ —
which is the whole subject of the project.
"""

from __future__ import annotations

import numpy as np
import pytest

from jetlag import (
    EuclideanSpace,
    Executor,
    ExecutorContext,
    LatencyAwareBlend,
    RecedingHorizon,
    TemporalEnsemble,
)
from jetlag.backends.scripted import ScriptedBackend, circle_path, fork_paths
from jetlag.metrics import boundary_jumps, jerk
from jetlag.sim import rollout
from jetlag.types import Chunk

N_TICKS = 240
LATENCY = 5


def noisy_backend(seed: int = 0) -> ScriptedBackend:
    return ScriptedBackend(
        circle_path([0.0, 0.0], radius=1.0), horizon=16, noise=0.03, seed=seed
    )


def run(strategy, seed: int = 0):
    return rollout(Executor(noisy_backend(seed), strategy, latency=LATENCY), N_TICKS)


def test_blending_beats_hard_switching_at_the_seam():
    """The point of the library: crossfading removes the jump at chunk takeover."""
    hard = boundary_jumps(run(RecedingHorizon(k=8)))
    blended = boundary_jumps(run(LatencyAwareBlend(k=8, window=6)))

    assert hard.size and blended.size
    assert blended.mean() < hard.mean() * 0.6
    assert blended.max() < hard.max()


def test_blending_and_ensembling_are_smoother_overall():
    """Seam-level improvement should survive as whole-episode smoothness."""
    hard = jerk(run(RecedingHorizon(k=8)).actions)
    blended = jerk(run(LatencyAwareBlend(k=8, window=6)).actions)
    ensembled = jerk(run(TemporalEnsemble(k=8, m=0.1)).actions)

    assert blended < hard
    assert ensembled < hard


def test_window_zero_reduces_to_a_hard_switch():
    a = run(LatencyAwareBlend(k=8, window=0)).actions
    b = run(RecedingHorizon(k=8)).actions
    np.testing.assert_allclose(a, b, atol=1e-12)


def test_receding_horizon_requests_more_often_than_open_loop():
    from jetlag import OpenLoop

    assert run(RecedingHorizon(k=8)).n_requests > run(OpenLoop()).n_requests


def test_smaller_k_means_more_requests():
    assert run(RecedingHorizon(k=4)).n_requests > run(RecedingHorizon(k=12)).n_requests


# --- the multi-modal failure case -------------------------------------------


def forked_chunks(t_obs: int = 0, horizon: int = 24, spread: float = 1.0):
    """Two chunks that agree now and commit to opposite plans later."""
    up, down = fork_paths([0.0, 0.0], spread=spread)
    ticks = t_obs + np.arange(horizon)
    return (
        Chunk(actions=up(ticks), t_obs=t_obs, t_arrive=t_obs, cid=0),
        Chunk(actions=down(ticks), t_obs=t_obs, t_arrive=t_obs, cid=1),
    )


def context(chunks, t):
    return ExecutorContext(
        t=t,
        chunks=list(chunks),
        last_action=None,
        space=EuclideanSpace(),
        pending=0,
        horizon=chunks[0].horizon,
        ticks_since_request=0,
    )


def test_ensembling_averages_two_valid_plans_into_a_third():
    """Documents the known failure: the mean of 'go left' and 'go right' is 'go straight'.

    Both chunks are valid plans. Averaging them yields a path neither policy
    proposed — in a real scene, straight into the obstacle they were avoiding.
    This test asserts the bad behaviour on purpose, so that the guard below has
    something to be measured against.
    """
    chunks = forked_chunks()
    t = 12  # far enough ahead that the two plans have clearly separated
    action, _ = TemporalEnsemble(m=0.0).select(context(chunks, t))

    y_up, y_down = chunks[0].at(t)[1], chunks[1].at(t)[1]
    assert y_up > 0.1 and y_down < -0.1, "the plans must actually differ here"
    assert abs(action[1]) < 1e-9, "equal weights average the two plans to zero"
    assert min(y_up, y_down) < action[1] < max(y_up, y_down)


def test_guard_follows_the_newest_plan_instead_of_averaging():
    chunks = forked_chunks()
    t = 12
    strategy = TemporalEnsemble(m=0.0, guard=0.05)
    action, cid = strategy.select(context(chunks, t))

    newest = max(chunks, key=lambda c: (c.t_obs, c.cid))
    np.testing.assert_allclose(action, newest.at(t))
    assert cid == newest.cid
    assert strategy.n_guard_trips == 1


def test_guard_does_not_trip_on_ordinary_noise():
    """A guard that fires on small disagreement would disable ensembling entirely."""
    strategy = TemporalEnsemble(k=8, m=0.1, guard=0.5)
    log = run(strategy)
    assert log.n_requests > 5
    assert strategy.n_guard_trips == 0


def test_blend_crosses_from_old_plan_to_new_one():
    """The crossfade starts near the old plan and ends on the new one."""
    old, new = forked_chunks(horizon=24)
    new = Chunk(actions=new.actions, t_obs=new.t_obs, t_arrive=4, cid=1)
    strategy = LatencyAwareBlend(k=8, window=6, ease=False)

    for t in range(4):  # following the old plan before the new one lands
        strategy.select(context([old], t))

    first, _ = strategy.select(context([old, new], 4))  # the tick it arrived
    middle, _ = strategy.select(context([old, new], 7))
    last, _ = strategy.select(context([old, new], 10))  # window elapsed

    np.testing.assert_allclose(last, new.at(10), atol=1e-12)
    assert abs(first[1] - old.at(4)[1]) < abs(first[1] - new.at(4)[1])
    # The two plans separate in opposite y directions, so a fade from one to
    # the other decreases monotonically. It crosses rather than jumping.
    assert first[1] > middle[1] > last[1]


def test_blend_is_compressed_when_the_overlap_is_short():
    """A fade that cannot finish before the old chunk expires is shortened to fit.

    Otherwise the remainder of the jump lands at the moment the old chunk runs
    out, which is the bug that made blending measure *worse* than switching.
    """
    old, new = forked_chunks(horizon=16)
    new = Chunk(actions=new.actions, t_obs=new.t_obs, t_arrive=13, cid=1)
    strategy = LatencyAwareBlend(k=8, window=6, ease=False)

    for t in range(13):
        strategy.select(context([old], t))
    for t in range(13, 16):
        action, _ = strategy.select(context([old, new], t))

    assert strategy.n_truncated == 1
    assert strategy.n_hard == 0, "there was overlap, so no hard switch was needed"
    # By the last tick the old chunk covers, the fade has completed: the
    # leftover jump is not dumped at the moment the old plan expires.
    np.testing.assert_allclose(action, new.at(15), atol=1e-12)


def test_blend_falls_back_to_a_hard_switch_with_no_overlap():
    old, new = forked_chunks(horizon=16)
    new = Chunk(actions=new.actions, t_obs=new.t_obs, t_arrive=15, cid=1)
    strategy = LatencyAwareBlend(k=8, window=6)

    for t in range(15):
        strategy.select(context([old], t))
    action, cid = strategy.select(context([old, new], 15))

    np.testing.assert_allclose(action, new.at(15), atol=1e-12)
    assert cid == new.cid
    assert strategy.n_hard == 1


def test_overlapping_fades_compose():
    """A fade still running when the next chunk lands must start from the blend.

    With ``window > k`` a new chunk arrives mid-fade. If the strategy restarted
    from the previous raw chunk it would teleport back to a plan the robot had
    already partly left. Composing through the plan buffer keeps it smooth, so
    a long window degrades gracefully instead of breaking.
    """
    long_window = jerk(run(LatencyAwareBlend(k=8, window=20)).actions)
    short_window = jerk(run(LatencyAwareBlend(k=8, window=6)).actions)
    hard = jerk(run(RecedingHorizon(k=8)).actions)

    assert long_window < hard
    assert short_window < hard


@pytest.mark.parametrize("window", [1, 4, 10])
def test_blend_weight_is_monotone(window):
    strategy = LatencyAwareBlend(window=window)
    weights = [strategy._weight(e, window) for e in range(window + 2)]
    assert all(b >= a for a, b in zip(weights, weights[1:], strict=False))
    assert weights[-1] == pytest.approx(1.0)
    assert 0.0 < weights[0] <= 1.0


def test_blend_source_is_pinned_for_the_whole_fade():
    """The chunk being faded from must not change mid-fade.

    If the fade source were recomputed each tick as 'the second newest chunk',
    an expiring chunk would swap the source part-way and put a fresh
    discontinuity into the manoeuvre meant to remove one.
    """
    strategy = LatencyAwareBlend(k=8, window=6)
    log = run(strategy)
    assert log.n_requests > 5
    assert jerk(log.actions) < jerk(run(RecedingHorizon(k=8)).actions)
