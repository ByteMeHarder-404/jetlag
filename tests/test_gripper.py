"""The floating-gripper scene and the frame adapter.

These need MuJoCo and are skipped without it, so the rest of the suite still
runs anywhere. They are the first tests in this project that touch real
physics rather than a stand-in.
"""

from __future__ import annotations

import os

import numpy as np
import pytest

from jetlag.backends.adapters import RebaseToState, quat_conj, quat_mul
from jetlag.types import Observation

mujoco = pytest.importorskip("mujoco")

from jetlag.sim.gripper import (  # noqa: E402
    FloatingGripperEnv,
    quat_wxyz_to_xyzw,
    quat_xyzw_to_wxyz,
)

IDENT = np.array([0.0, 0.0, 0.0, 1.0])  # xyzw


@pytest.fixture(scope="module")
def env():
    e = FloatingGripperEnv(max_steps=400)
    yield e
    e.close()


# --- quaternion order --------------------------------------------------------


def test_quaternion_order_round_trips():
    q = np.array([0.1, 0.2, 0.3, 0.927])
    np.testing.assert_allclose(quat_wxyz_to_xyzw(quat_xyzw_to_wxyz(q)), q)


def test_quaternion_conversion_moves_the_scalar_part():
    """xyzw -> wxyz must move w to the front, not merely reorder xyz.

    Getting this wrong yields a rotation that looks plausible and is wrong,
    which is the kind of bug that survives a long time.
    """
    np.testing.assert_allclose(quat_xyzw_to_wxyz(np.array([1.0, 2.0, 3.0, 4.0])),
                               np.array([4.0, 1.0, 2.0, 3.0]))
    np.testing.assert_allclose(quat_wxyz_to_xyzw(np.array([4.0, 1.0, 2.0, 3.0])),
                               np.array([1.0, 2.0, 3.0, 4.0]))


@pytest.mark.parametrize("bad", [np.zeros(3), np.zeros(5)])
def test_quaternion_conversion_rejects_wrong_width(bad):
    with pytest.raises(ValueError, match="4 quaternion components"):
        quat_xyzw_to_wxyz(bad)


# --- the scene ---------------------------------------------------------------


def test_reset_places_the_hand_above_the_table(env):
    obs = env.reset(seed=0)
    pos, quat, grip = obs.state[:3], obs.state[3:7], obs.state[7]

    np.testing.assert_allclose(pos, [0.0, 0.0, 0.45], atol=5e-3)
    np.testing.assert_allclose(quat, IDENT, atol=1e-2)
    assert grip > 0.95, "the gripper should start open"
    assert env.cube_height == pytest.approx(0.22, abs=0.01)


def test_reset_does_not_drag_the_hand_to_the_floor(env):
    """mj_resetData leaves the Cartesian poses stale; without an mj_forward the
    mocap target is set to the origin and the weld pulls the hand down. That
    happened, so it has a test."""
    obs = env.reset(seed=3)
    assert obs.state[2] > 0.4


def test_the_hand_tracks_a_commanded_pose(env):
    env.reset(seed=0)
    target = np.concatenate([[0.05, -0.03, 0.40], IDENT, [1.0]])
    for _ in range(40):
        obs, _, _ = env.step(target)
    np.testing.assert_allclose(obs.state[:3], target[:3], atol=5e-3)


def test_a_commanded_rotation_is_applied(env):
    """Guards the xyzw/wxyz conversion end to end, through MuJoCo."""
    env.reset(seed=0)
    angle = 0.6
    quat = np.array([0.0, 0.0, np.sin(angle / 2), np.cos(angle / 2)])  # about +z
    target = np.concatenate([[0.0, 0.0, 0.45], quat, [1.0]])
    for _ in range(60):
        obs, _, _ = env.step(target)

    dot = abs(float(np.dot(obs.state[3:7] / np.linalg.norm(obs.state[3:7]), quat)))
    assert 2 * np.arccos(np.clip(dot, -1, 1)) < 0.08, "hand did not reach the commanded rotation"


def test_the_gripper_opens_and_closes(env):
    env.reset(seed=0)
    high = np.concatenate([[0.0, 0.0, 0.42], IDENT, [0.0]])
    for _ in range(40):
        closed, _, _ = env.step(high)
    assert closed.state[7] < 0.1

    high[7] = 1.0
    for _ in range(40):
        opened, _, _ = env.step(high)
    assert opened.state[7] > 0.9


def test_step_rejects_a_wrong_shaped_action(env):
    env.reset(seed=0)
    with pytest.raises(ValueError, match=r"expected an 8-D pose"):
        env.step(np.zeros(7))


def test_step_rejects_a_zero_quaternion(env):
    env.reset(seed=0)
    with pytest.raises(ValueError, match="zero norm"):
        env.step(np.array([0, 0, 0.45, 0, 0, 0, 0, 1.0]))


@pytest.mark.skipif(
    not os.environ.get("MUJOCO_GL") and not os.environ.get("JETLAG_TEST_RENDER"),
    reason=(
        "no GL backend chosen. MuJoCo then falls back to GLFW, which on a host without a "
        "usable context dies inside create_window with a native access violation - not a "
        "Python exception, so render()'s try/except cannot catch it and the process is at "
        "risk. Set MUJOCO_GL (egl/osmesa/glfw) or JETLAG_TEST_RENDER=1 to run it."
    ),
)
def test_render_returns_a_frame_or_none(env):
    env.reset(seed=0)
    frame = env.render()
    if frame is not None:  # a chosen backend can still be unusable; that is allowed
        assert frame.shape == (*env.render_size, 3)
        assert frame.dtype == np.uint8


# --- the point of the whole project, in physics ------------------------------


def _scripted_pick(env, lift_ticks: int, smooth: bool, seed: int = 0) -> bool:
    """Grasp the cube, then raise it either smoothly or in one jump."""
    env.reset(seed=seed)
    cx = float(env.data.qpos[env._cube_qpos + 0])
    cy = float(env.data.qpos[env._cube_qpos + 1])

    def go(z, grip, n):
        for _ in range(n):
            env.step(np.concatenate([[cx, cy, z], IDENT, [grip]]))

    go(0.34, 1.0, 20)
    for a in np.linspace(0, 1, 25):  # descend
        env.step(np.concatenate([[cx, cy, 0.34 + (0.283 - 0.34) * a], IDENT, [1.0]]))
    go(0.283, 0.0, 30)  # close

    if smooth:
        for a in np.linspace(0, 1, lift_ticks):
            env.step(np.concatenate([[cx, cy, 0.283 + (0.40 - 0.283) * a], IDENT, [0.0]]))
    else:
        go(0.40, 0.0, lift_ticks)
    return env.success


def test_a_smooth_lift_succeeds(env):
    assert _scripted_pick(env, lift_ticks=60, smooth=True)


def test_an_abrupt_lift_drops_the_cube(env):
    """A step change in the commanded pose rips the cube out of the gripper.

    This is what a hard switch between disagreeing chunks does, shown in
    physics rather than in a smoothness metric: the discontinuity is not
    merely inelegant, it loses the object.
    """
    assert not _scripted_pick(env, lift_ticks=60, smooth=False)


def test_success_requires_holding_not_flicking(env):
    """A cube knocked upward by a closing finger must not count as a lift.

    The first version of this scene reported success with a final lift of
    zero, because it tracked the best height ever reached.
    """
    env.reset(seed=0)
    env._best_lift = 10.0  # as if the cube had been flicked high for one tick
    assert not env.success


# --- the frame adapter -------------------------------------------------------


def pose(x, y, z, grip=0.5):
    return np.concatenate([[x, y, z], IDENT, [grip]])


class FixedChunkBackend:
    """Returns a known chunk in its own arbitrary frame."""

    horizon, action_dim, rate_hz = 4, 8, 30.0

    def __init__(self, chunk):
        self.chunk = np.asarray(chunk, dtype=float)

    def predict(self, obs):
        return self.chunk.copy()

    def reset(self):
        pass

    def close(self):
        pass


def test_rebase_pins_the_chunk_to_the_current_state():
    chunk = np.stack([pose(10.0, 10.0, 10.0), pose(10.1, 10.0, 10.0),
                      pose(10.2, 10.0, 10.0), pose(10.3, 10.0, 10.0)])
    backend = RebaseToState(FixedChunkBackend(chunk))
    obs = Observation(tick=0, state=pose(0.0, 0.0, 0.45))

    out = backend.predict(obs)
    np.testing.assert_allclose(out[0][:3], [0.0, 0.0, 0.45], atol=1e-9)
    # displacements survive; the far-away origin does not
    np.testing.assert_allclose(np.diff(out[:, :3], axis=0), np.diff(chunk[:, :3], axis=0),
                               atol=1e-9)


def test_rebase_leaves_the_gripper_alone():
    """The gripper is absolute and has no frame to be wrong about."""
    chunk = np.stack([pose(10, 10, 10, grip=g) for g in (1.0, 0.6, 0.0, 0.0)])
    backend = RebaseToState(FixedChunkBackend(chunk))
    out = backend.predict(Observation(tick=0, state=pose(0, 0, 0.45, grip=0.2)))
    np.testing.assert_allclose(out[:, 7], [1.0, 0.6, 0.0, 0.0])


def test_rebase_rotates_the_chunk_to_the_current_orientation():
    angle = 0.9
    q_state = np.array([0.0, 0.0, np.sin(angle / 2), np.cos(angle / 2)])
    chunk = np.stack([np.concatenate([[0, 0, 0], IDENT, [0.0]]) for _ in range(4)])
    state = np.concatenate([[0.0, 0.0, 0.45], q_state, [0.0]])

    out = RebaseToState(FixedChunkBackend(chunk)).predict(Observation(tick=0, state=state))
    np.testing.assert_allclose(out[0][3:7], q_state, atol=1e-9)
    assert np.allclose(np.linalg.norm(out[:, 3:7], axis=1), 1.0)


def test_rebase_preserves_relative_rotation():
    angle = 0.5
    q_turn = np.array([0.0, 0.0, np.sin(angle / 2), np.cos(angle / 2)])
    chunk = np.stack([
        np.concatenate([[0, 0, 0], IDENT, [0.0]]),
        np.concatenate([[0, 0, 0], q_turn, [0.0]]),
    ])
    backend = RebaseToState(FixedChunkBackend(chunk))
    backend.inner.horizon = 2

    q_state = np.array([np.sin(0.3), 0.0, 0.0, np.cos(0.3)])
    state = np.concatenate([[0, 0, 0.45], q_state, [0.0]])
    out = backend.predict(Observation(tick=0, state=state))

    # Rebasing left-multiplies by a fixed transform, so what it preserves is
    # the chunk's motion *in its own frame*, inv(q0) * q1. The world-frame
    # difference q1 * inv(q0) is conjugated by the transform instead, which is
    # correct: the same wrist motion performed at a new orientation does sweep
    # through different world-frame rotations.
    before = quat_mul(quat_conj(chunk[0][3:7]), chunk[1][3:7])
    after = quat_mul(quat_conj(out[0][3:7]), out[1][3:7])
    assert abs(abs(float(np.dot(before, after))) - 1.0) < 1e-9


def test_rebase_rejects_a_layout_mismatch():
    """A 6-wide chunk against an 8-wide state is a wiring error, not a pose."""
    backend = RebaseToState(FixedChunkBackend(np.zeros((4, 6))))
    with pytest.raises(ValueError, match="does not match action width"):
        backend.predict(Observation(tick=0, state=np.zeros(8)))


def test_quat_mul_identity_and_inverse():
    q = np.array([0.1, 0.2, 0.3, 0.927])
    q = q / np.linalg.norm(q)
    np.testing.assert_allclose(quat_mul(q, IDENT), q, atol=1e-12)
    np.testing.assert_allclose(quat_mul(q, quat_conj(q)), IDENT, atol=1e-9)


# --- the reference pick trajectory -------------------------------------------


def test_pick_path_has_the_right_shape_and_layout():
    from jetlag.sim.gripper import pick_path

    path = pick_path(0.01, -0.02)
    out = path(np.arange(200))
    assert out.shape == (200, 8)
    np.testing.assert_allclose(out[:, 0], 0.01)
    np.testing.assert_allclose(out[:, 1], -0.02)
    np.testing.assert_allclose(out[:, 3:7], np.tile(IDENT, (200, 1)))


def test_pick_path_descends_then_lifts():
    from jetlag.sim.gripper import pick_path

    z = pick_path(0.0, 0.0)(np.arange(200))[:, 2]
    assert z[0] > z[45], "it must come down before closing"
    assert z[135] > z[45], "and go back up after"
    assert z[45] == pytest.approx(0.283, abs=1e-6)


def test_pick_path_gripper_steps_rather_than_fading():
    """A half-closed command during the descent would shove the cube away."""
    from jetlag.sim.gripper import pick_path

    grip = pick_path(0.0, 0.0)(np.arange(200))[:, 7]
    assert set(np.unique(grip)) <= {0.0, 1.0}
    assert grip[44] == 1.0 and grip[80] == 0.0


def test_pick_path_clamps_outside_the_plan():
    from jetlag.sim.gripper import pick_path

    path = pick_path(0.0, 0.0)
    np.testing.assert_allclose(path(np.array([500]))[0], path(np.array([200]))[0])


def test_the_reference_pick_actually_succeeds(env):
    """The stand-in policy must be able to do the task, or a benchmark built on
    it measures nothing but its own incompetence."""
    from jetlag.sim.gripper import pick_path

    env.reset(seed=1)
    cx = float(env.data.qpos[env._cube_qpos + 0])
    cy = float(env.data.qpos[env._cube_qpos + 1])
    path = pick_path(cx, cy)
    for t in range(200):
        env.step(path(np.array([t]))[0])
    assert env.success
