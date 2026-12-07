"""Pose actions: why averaging quaternions componentwise is wrong, and what to do.

A chunk of 6-DoF poses cannot be blended like a vector. These tests pin the two
properties that matter: a blend of rotations is itself a rotation, and the
double cover (``q`` and ``-q`` are the same rotation) never leaks into the
result.
"""

from __future__ import annotations

import numpy as np
import pytest

from jetlag import EuclideanSpace, PoseSpace
from jetlag.executor.pose import quat_mean, slerp

# xyzw, matching PokeBot's state layout
IDENTITY = np.array([0.0, 0.0, 0.0, 1.0])


def rot_z(angle: float) -> np.ndarray:
    return np.array([0.0, 0.0, np.sin(angle / 2.0), np.cos(angle / 2.0)])


def angle_between(a: np.ndarray, b: np.ndarray) -> float:
    return 2.0 * np.arccos(np.clip(abs(float(np.dot(a, b))), -1.0, 1.0))


def test_slerp_hits_both_endpoints():
    q1 = rot_z(1.2)
    np.testing.assert_allclose(slerp(IDENTITY, q1, 0.0), IDENTITY, atol=1e-12)
    np.testing.assert_allclose(slerp(IDENTITY, q1, 1.0), q1, atol=1e-12)


def test_slerp_halfway_is_half_the_rotation():
    q1 = rot_z(1.2)
    half = slerp(IDENTITY, q1, 0.5)
    assert angle_between(IDENTITY, half) == pytest.approx(0.6, abs=1e-9)
    assert np.linalg.norm(half) == pytest.approx(1.0)


def test_slerp_takes_the_short_way_round():
    """With a flipped sign the naive interpolation goes the long way; slerp must not."""
    q1 = rot_z(0.5)
    direct = slerp(IDENTITY, q1, 0.5)
    flipped = slerp(IDENTITY, -q1, 0.5)
    assert angle_between(direct, flipped) == pytest.approx(0.0, abs=1e-9)


def test_componentwise_average_is_not_a_rotation():
    """The thing PoseSpace exists to prevent, stated as a test."""
    q0, q1 = rot_z(0.0), rot_z(2.5)
    naive = (q0 + q1) / 2.0
    assert np.linalg.norm(naive) < 0.99, "a componentwise mean is not unit-norm"

    # And with the double cover it is worse: equivalent inputs cancel.
    assert np.linalg.norm((q1 + -q1) / 2.0) == pytest.approx(0.0)
    assert np.linalg.norm(quat_mean(np.stack([q1, -q1]), np.ones(2))) == pytest.approx(1.0)


def test_quat_mean_of_identical_rotations_is_that_rotation():
    q = rot_z(0.9)
    out = quat_mean(np.stack([q, q, q]), np.ones(3))
    assert angle_between(out, q) == pytest.approx(0.0, abs=1e-9)


def test_quat_mean_is_sign_invariant():
    q0, q1 = rot_z(0.3), rot_z(0.9)
    a = quat_mean(np.stack([q0, q1]), np.ones(2))
    b = quat_mean(np.stack([q0, -q1]), np.ones(2))
    assert angle_between(a, b) == pytest.approx(0.0, abs=1e-9)


def test_quat_mean_respects_weights():
    q0, q1 = rot_z(0.0), rot_z(1.0)
    heavy_on_q0 = quat_mean(np.stack([q0, q1]), np.array([0.9, 0.1]))
    assert angle_between(heavy_on_q0, q0) < angle_between(heavy_on_q0, q1)


# --- PoseSpace as used by the strategies ------------------------------------


def pose(x: float, angle: float, grip: float = 0.0) -> np.ndarray:
    return np.concatenate([[x, 0.0, 0.0], rot_z(angle), [grip]])


def test_pose_blend_keeps_the_quaternion_normalized():
    space = PoseSpace()
    out = space.blend(pose(0.0, 0.0), pose(1.0, 2.0, 1.0), 0.5)
    assert np.linalg.norm(out[3:7]) == pytest.approx(1.0)
    assert out[0] == pytest.approx(0.5)  # position still interpolates linearly
    assert out[7] == pytest.approx(0.5)  # and so does the gripper


def test_pose_mean_keeps_the_quaternion_normalized():
    space = PoseSpace()
    actions = np.stack([pose(0.0, 0.0), pose(2.0, 1.0), pose(4.0, 2.0)])
    out = space.mean(actions, np.ones(3))
    assert np.linalg.norm(out[3:7]) == pytest.approx(1.0)
    assert out[0] == pytest.approx(2.0)


def test_euclidean_space_would_break_the_quaternion():
    """Shows what using the wrong space costs, so the choice is not cosmetic."""
    actions = np.stack([pose(0.0, 0.0), pose(0.0, 2.5)])
    out = EuclideanSpace().mean(actions, np.ones(2))
    assert np.linalg.norm(out[3:7]) < 0.99


def test_pose_distance_combines_position_and_rotation():
    space = PoseSpace(rot_weight=0.1)
    assert space.distance(pose(0.0, 0.0), pose(0.0, 0.0)) == pytest.approx(0.0)
    pure_translation = space.distance(pose(0.0, 0.0), pose(0.3, 0.0))
    assert pure_translation == pytest.approx(0.3)
    pure_rotation = space.distance(pose(0.0, 0.0), pose(0.0, 1.0))
    assert pure_rotation == pytest.approx(0.1)  # 1 rad * rot_weight
    assert space.distance(pose(0.0, 0.0), pose(0.3, 1.0)) > pure_translation


def test_pose_distance_ignores_quaternion_sign():
    space = PoseSpace()
    a = pose(0.0, 1.0)
    b = a.copy()
    b[3:7] *= -1.0
    assert space.distance(a, b) == pytest.approx(0.0, abs=1e-9)
