"""The closed-loop harness, tested without MuJoCo.

`MockAlohaEnv` has ALOHA's shapes and a first-order tracker instead of physics.
That is enough to check everything the benchmark depends on — feedback through
the environment, latency costing real ground, success accounting, video frames —
so the only untested piece before a Kaggle run is the policy itself.
"""

from __future__ import annotations

import numpy as np
import pytest

from jetlag import Executor, LatencyAwareBlend, OpenLoop, RecedingHorizon
from jetlag.backends.scripted import GoalReachingBackend
from jetlag.sim import MockAlohaEnv, rollout_env, ticks_for_ms

ACTION_DIM = 14


def make(seed: int = 0, noise: float = 0.1, horizon: int = 100):
    env = MockAlohaEnv(action_dim=ACTION_DIM, max_steps=300)
    backend = GoalReachingBackend(
        goal=MockAlohaEnv.target_for(seed, ACTION_DIM),
        horizon=horizon,
        approach_ticks=horizon // 2,
        noise=noise,
        seed=seed,
        rate_hz=env.rate_hz,
    )
    return env, backend


# --- tick/ms conversion ------------------------------------------------------


@pytest.mark.parametrize(
    ("ms", "rate", "expected"),
    [(0, 50, 0), (20, 50, 1), (100, 50, 5), (500, 50, 25), (100, 30, 3), (33, 30, 1)],
)
def test_ticks_for_ms(ms, rate, expected):
    """Latency is physical; the executor counts ticks. The control rate is the
    only thing that connects them, and getting it wrong silently rescales the
    entire benchmark."""
    assert ticks_for_ms(ms, rate) == expected


# --- the mock environment ----------------------------------------------------


def test_mock_env_tracks_commanded_actions():
    env = MockAlohaEnv(action_dim=ACTION_DIM)
    env.reset(seed=0)
    target = np.ones(ACTION_DIM)
    for _ in range(100):
        obs, _, _ = env.step(target)
    np.testing.assert_allclose(obs.state, target, atol=1e-3)


def test_mock_env_target_depends_on_seed():
    a = MockAlohaEnv.target_for(1, ACTION_DIM)
    b = MockAlohaEnv.target_for(2, ACTION_DIM)
    assert not np.allclose(a, b)
    np.testing.assert_array_equal(a, MockAlohaEnv.target_for(1, ACTION_DIM))


def test_mock_env_reset_redraws_the_target_for_that_seed():
    env = MockAlohaEnv(action_dim=ACTION_DIM)
    env.reset(seed=5)
    np.testing.assert_array_equal(env.target, MockAlohaEnv.target_for(5, ACTION_DIM))


def test_mock_env_rejects_wrong_shaped_actions():
    env = MockAlohaEnv(action_dim=ACTION_DIM)
    env.reset(seed=0)
    with pytest.raises(ValueError, match="expected action of shape"):
        env.step(np.zeros(3))


def test_mock_env_provides_an_image():
    env = MockAlohaEnv(action_dim=ACTION_DIM, image_size=(64, 64))
    obs = env.reset(seed=0)
    assert obs.image is not None and obs.image.shape == (64, 64, 3)
    assert obs.image.dtype == np.uint8


# --- closed loop -------------------------------------------------------------


def test_closed_loop_reaches_the_goal_and_reports_success():
    env, backend = make(seed=0, noise=0.0)
    result = rollout_env(Executor(backend, RecedingHorizon(k=20), latency=0), env, seed=0)

    assert result.success
    assert result.n_ticks == env.max_steps
    assert result.log.n_requests > 1
    np.testing.assert_allclose(result.log.actions[-1], env.target, atol=0.1)


def test_failure_is_reported_when_the_goal_is_never_reached():
    """The success path must be able to say no, or it is not measuring anything."""
    env = MockAlohaEnv(action_dim=ACTION_DIM, max_steps=300)
    backend = GoalReachingBackend(
        goal=np.zeros(ACTION_DIM),  # deliberately the wrong goal
        horizon=100,
        rate_hz=env.rate_hz,
    )
    result = rollout_env(Executor(backend, RecedingHorizon(k=20), latency=0), env, seed=3)
    assert not result.success


def test_the_backend_actually_sees_feedback():
    """GoalReachingBackend reads obs.state, so its chunks must change as the
    robot moves. A backend wired to a stale observation would look fine on the
    scripted tests and be useless in closed loop."""
    env, backend = make(seed=0, noise=0.0)
    rollout_env(Executor(backend, RecedingHorizon(k=20), latency=0), env, seed=0)

    first, last = backend_chunks(env, seed=0)
    assert not np.allclose(first, last)


def backend_chunks(env, seed):
    env2, backend = make(seed=seed, noise=0.0)
    executor = Executor(backend, RecedingHorizon(k=20), latency=0)
    rollout_env(executor, env2, seed=seed)
    return executor.log.chunks[0].actions, executor.log.chunks[-1].actions


def test_the_world_does_not_pause_for_inference():
    """Latency is not a pause button: the episode is the same length either way.

    (An earlier version of this test asserted that latency leaves the robot
    further from the goal at a fixed tick. It does not, because
    ``GoalReachingBackend`` restarts its approach curve from the current state
    on every replan, so replanning *more often* slows the approach down. That
    is a property of this stand-in policy, not of the harness, and it is a
    reason not to read the mock's success numbers as meaningful.)
    """
    lengths = set()
    for latency in (0, 5, 10, 20):
        env, backend = make(seed=1, noise=0.0)
        result = rollout_env(
            Executor(backend, RecedingHorizon(k=20), latency=latency), env, seed=1
        )
        lengths.add(result.n_ticks)
    assert lengths == {300}


def test_chunks_arrive_exactly_one_latency_after_the_observation():
    """The delay the benchmark sweeps has to be the delay the executor applies."""
    latency = 7
    env, backend = make(seed=1, noise=0.0)
    executor = Executor(backend, RecedingHorizon(k=20), latency=latency)
    result = rollout_env(executor, env, seed=1)

    chunks = result.log.chunks
    assert len(chunks) > 3
    assert chunks[0].t_arrive == chunks[0].t_obs, "the warm start is immediate"
    for chunk in chunks[1:]:
        assert chunk.t_arrive - chunk.t_obs == latency


def test_open_loop_stalls_in_the_environment_too():
    env, backend = make(seed=0, noise=0.05)
    result = rollout_env(Executor(backend, OpenLoop(), latency=5), env, seed=0)
    assert result.log.stall_ticks


def test_blending_is_smoother_in_closed_loop():
    """The headline claim, measured through an environment rather than on a
    bare trajectory: feedback could in principle undo the benefit."""
    from jetlag.metrics import jerk

    def jerk_for(strategy):
        env, backend = make(seed=2, noise=0.15)
        result = rollout_env(Executor(backend, strategy, latency=5), env, seed=2)
        return jerk(result.log.actions, env.rate_hz)

    assert jerk_for(LatencyAwareBlend(k=20, window=20)) < jerk_for(RecedingHorizon(k=20))


def test_video_frames_are_collected_only_when_asked():
    env, backend = make(seed=0)
    with_video = rollout_env(
        Executor(backend, RecedingHorizon(k=20), latency=0), env, seed=0, record_video=True
    )
    assert len(with_video.frames) == with_video.n_ticks

    env2, backend2 = make(seed=0)
    without = rollout_env(Executor(backend2, RecedingHorizon(k=20), latency=0), env2, seed=0)
    assert without.frames == []


def test_stop_on_success_shortens_the_episode():
    env, backend = make(seed=0, noise=0.0)
    early = rollout_env(
        Executor(backend, RecedingHorizon(k=20), latency=0), env, seed=0, stop_on_success=True
    )
    assert early.success
    assert early.n_ticks < env.max_steps


def test_episodes_are_reproducible():
    def run():
        env, backend = make(seed=4, noise=0.1)
        return rollout_env(
            Executor(backend, LatencyAwareBlend(k=20, window=20), latency=5), env, seed=4
        ).log.actions

    np.testing.assert_array_equal(run(), run())
