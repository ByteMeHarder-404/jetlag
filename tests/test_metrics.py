"""Metrics, checked against cases whose answers are known by hand."""

from __future__ import annotations

import numpy as np
import pytest

from jetlag import EuclideanSpace, Executor, Observation, RecedingHorizon
from jetlag.backends.scripted import ScriptedBackend, circle_path, fork_paths, line_path
from jetlag.metrics import (
    boundary_jumps,
    chunk_disagreement,
    jerk,
    summarize,
    tracking_error,
)
from jetlag.sim import rollout
from jetlag.types import Chunk


def test_jerk_of_a_straight_constant_speed_path_is_zero():
    actions = np.stack([np.array([t * 0.1, 0.0]) for t in range(50)])
    assert jerk(actions, rate_hz=30.0) == pytest.approx(0.0, abs=1e-9)


def test_jerk_of_a_quadratic_path_is_zero():
    """Third derivative of a quadratic is zero: catches an off-by-one in the diff order."""
    actions = np.stack([np.array([t**2 * 0.01, 0.0]) for t in range(50)])
    assert jerk(actions, rate_hz=30.0) == pytest.approx(0.0, abs=1e-6)


def test_jerk_detects_a_single_discontinuity():
    smooth = np.stack([np.array([t * 0.1, 0.0]) for t in range(50)])
    jumped = smooth.copy()
    jumped[25:, 0] += 1.0
    assert jerk(jumped) > jerk(smooth) + 1.0


def test_jerk_needs_four_ticks():
    assert np.isnan(jerk(np.zeros((3, 2))))


def test_tracking_error_is_mean_distance():
    actions = np.zeros((10, 2))
    reference = np.ones((10, 2)) * np.array([3.0, 4.0])
    assert tracking_error(actions, reference) == pytest.approx(5.0)


def test_boundary_jumps_counts_one_value_per_switch():
    backend = ScriptedBackend(circle_path([0.0, 0.0], 1.0), horizon=16, noise=0.05, seed=3)
    ex = Executor(backend, RecedingHorizon(k=8), latency=4)
    log = rollout(ex, 200)

    jumps = boundary_jumps(log)
    switches = [t for t in log.switch_ticks if t > log.records[0].t]
    assert jumps.size == len(switches)
    assert (jumps > 0).all()


def test_boundary_jumps_are_zero_when_chunks_agree():
    backend = ScriptedBackend(circle_path([0.0, 0.0], 1.0), horizon=16, noise=0.0)
    log = rollout(Executor(backend, RecedingHorizon(k=8), latency=4), 200)
    jumps = boundary_jumps(log)
    # Switches still happen; they are just invisible, because both chunks agree.
    assert log.switch_ticks
    # The only movement at a seam is the reference path's own step between two
    # ticks, so no seam is larger than the largest ordinary step.
    steps = np.linalg.norm(np.diff(log.actions, axis=0), axis=1)
    assert jumps.max() <= steps.max() + 1e-12


def test_chunk_disagreement_grows_with_lead_time():
    """Two chunks that fork apart must disagree more the further ahead you look."""
    up, down = fork_paths([0.0, 0.0], spread=1.0)
    ticks = np.arange(16)
    chunks = [
        Chunk(actions=up(ticks), t_obs=0, t_arrive=0, cid=0),
        Chunk(actions=down(ticks), t_obs=0, t_arrive=0, cid=1),
    ]
    curve = chunk_disagreement(chunks, EuclideanSpace())

    assert curve.shape == (16,)
    assert curve[0] == pytest.approx(0.0, abs=1e-12)  # they agree at the fork
    finite = curve[np.isfinite(curve)]
    assert np.all(np.diff(finite) > 0)


def test_chunk_disagreement_is_zero_for_a_deterministic_backend():
    backend = ScriptedBackend(circle_path([0.0, 0.0], 1.0), horizon=16, noise=0.0)
    log = rollout(Executor(backend, RecedingHorizon(k=8), latency=3), 120)
    curve = chunk_disagreement(log.chunks)
    assert np.nanmax(curve) == pytest.approx(0.0, abs=1e-9)


def test_chunk_disagreement_is_larger_for_a_noisier_backend():
    def curve_for(noise: float) -> float:
        backend = ScriptedBackend(
            circle_path([0.0, 0.0], 1.0), horizon=16, noise=noise, seed=1
        )
        log = rollout(Executor(backend, RecedingHorizon(k=8), latency=3), 200)
        return float(np.nanmean(chunk_disagreement(log.chunks)))

    assert curve_for(0.08) > curve_for(0.01)


def test_summarize_reports_a_consistent_picture():
    backend = ScriptedBackend(line_path([0.0, 0.0], [1.0, 0.0]), horizon=16, noise=0.02, seed=5)
    ex = Executor(backend, RecedingHorizon(k=8), latency=4)
    log = rollout(ex, 150)
    reference = backend.reference(np.arange(150))
    m = summarize(log, EuclideanSpace(), reference=reference)

    assert m.n_ticks == 150
    assert m.n_requests == log.n_requests > 1
    assert m.n_switches == len(log.switch_ticks)
    assert m.n_stalls == 0
    assert m.max_boundary_jump >= m.mean_boundary_jump > 0
    assert m.tracking_error is not None and m.tracking_error < 0.1
    assert set(m.as_dict()) >= {"jerk", "n_requests", "tracking_error"}


# --- restricting metrics to some action columns ------------------------------


def test_jerk_can_ignore_a_stepping_gripper_channel():
    """An 8-D pose action mixes quantities of different character.

    The gripper steps from open to closed exactly once. That single step is an
    enormous third difference, and it buries every difference in how the arm
    moved — which is the thing under study. Selecting the position columns is
    not cosmetic; without it the strategies were indistinguishable.
    """
    ticks = np.arange(60)
    smooth = np.zeros((60, 8))
    smooth[:, 0] = ticks * 0.001
    smooth[:, 6] = 1.0
    stepped = smooth.copy()
    stepped[30:, 7] = 1.0  # the gripper closes

    assert jerk(stepped) > 100 * jerk(smooth) + 1
    assert jerk(stepped, dims=[0, 1, 2]) == pytest.approx(jerk(smooth, dims=[0, 1, 2]))


def test_boundary_jumps_honour_dims():
    backend = ScriptedBackend(circle_path([0.0, 0.0], 1.0), horizon=16, noise=0.05, seed=2)
    log = rollout(Executor(backend, RecedingHorizon(k=8), latency=3), 120)

    both = boundary_jumps(log)
    first_only = boundary_jumps(log, dims=[0])
    assert first_only.shape == both.shape
    assert (first_only <= both + 1e-12).all(), "a subset of dimensions cannot be further apart"


def test_summarize_passes_dims_through():
    backend = ScriptedBackend(circle_path([0.0, 0.0], 1.0), horizon=16, noise=0.05, seed=2)
    log = rollout(Executor(backend, RecedingHorizon(k=8), latency=3), 120)

    full = summarize(log)
    narrowed = summarize(log, dims=[0])
    assert narrowed.jerk < full.jerk
    assert narrowed.n_requests == full.n_requests


def test_scripted_backend_can_restrict_noise_to_some_columns():
    """Noise on a gripper channel would open and close it at random."""
    backend = ScriptedBackend(
        lambda t: np.zeros((len(t), 8)), horizon=12, noise=0.5, seed=1, noise_dims=[0, 1, 2]
    )
    chunk = backend.predict(Observation(tick=0, state=np.zeros(8)))
    assert np.abs(chunk[:, 0:3]).max() > 0.0
    np.testing.assert_allclose(chunk[:, 3:], 0.0, atol=1e-12)
