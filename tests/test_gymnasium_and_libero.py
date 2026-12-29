"""GymnasiumEnv and the LIBERO wrapper, with no simulator installed."""

from __future__ import annotations

import math

import numpy as np
import pytest

from jetlag.sim.gymnasium import GymnasiumEnv
from jetlag.sim.libero import (
    LIBERO_SUITES,
    LiberoEnv,
    libero_observation,
    quat_xyzw_to_axis_angle,
    suite_index,
)


class _Space:
    def __init__(self, shape):
        self.shape = shape


class _Toy:
    def __init__(self):
        self.action_space = _Space((2,))
        self.seeds: list = []
        self.pos = np.zeros(2)
        self.closed = False

    def reset(self, seed=None):
        self.seeds.append(seed)
        self.pos = np.zeros(2)
        return {"pos": self.pos.copy()}, {}

    def step(self, action):
        self.pos = self.pos + np.asarray(action, dtype=float).ravel()
        info = {"is_success": bool(self.pos[0] >= 1.0)}
        return {"pos": self.pos.copy()}, 0.0, False, False, info

    def close(self):
        self.closed = True


def _observe(raw):
    return {"state": raw["pos"], "instruction": "go right"}


def test_gymnasium_env_stamps_ticks_latches_success_and_caps_the_episode():
    raw = _Toy()
    env = GymnasiumEnv(raw, rate_hz=20, observe=_observe, max_steps=3)
    obs = env.reset(seed=4)
    assert raw.seeds == [4]
    assert obs.tick == 0 and obs.instruction == "go right"
    assert env.action_dim == 2 and env.rate_hz == 20

    first, done, _ = env.step(np.array([1.0, 0.0]))
    assert first.tick == 1 and env.success and not done
    _second, done, _ = env.step(np.zeros(2))
    assert env.success  # latched, even though this step did not succeed
    _third, done, _ = env.step(np.zeros(2))
    assert done and env._tick == 3
    env.close()
    assert raw.closed


def test_gymnasium_env_uses_a_success_function():
    raw = _Toy()

    def succeeded(info):
        return False  # the info flag says yes; the function is what counts

    env = GymnasiumEnv(raw, rate_hz=10, observe=_observe, success_fn=succeeded, max_steps=2)
    env.reset(seed=0)
    env.step(np.array([1.0, 0.0]))
    assert not env.success


def test_suite_index_covers_every_task_equally():
    counts = [0] * 10
    trials = set()
    for seed in range(100):
        task, trial = suite_index(seed, 10)
        counts[task] += 1
        if task == 0:
            trials.add(trial)
    assert counts == [10] * 10
    assert trials == set(range(10))
    # The benchmark seeds are later trials of the same tasks, not a new draw.
    assert suite_index(200, 10) == (0, 20)
    assert suite_index(209, 10) == (9, 20)


def test_axis_angle_of_a_zero_rotation_is_zero_and_a_quarter_turn_is_half_pi():
    assert np.allclose(quat_xyzw_to_axis_angle([0, 0, 0, 1]), 0)
    quarter = [0, 0, math.sin(math.pi / 4), math.cos(math.pi / 4)]
    assert np.allclose(quat_xyzw_to_axis_angle(quarter), [0, 0, math.pi / 2], atol=1e-6)


def test_libero_observation_reads_the_flat_form_and_the_robot_state_form():
    image = np.zeros((4, 5, 3), dtype=np.uint8)
    wrist = np.full((4, 5, 3), 9, dtype=np.uint8)
    flat = libero_observation(
        {
            "observation.state": np.arange(8),
            "observation.images.image": image,
            "observation.images.image2": wrist,
            "task": "put the bowl on the plate",
        },
        tick=3,
    )
    assert flat.tick == 3 and flat.state.shape == (8,)
    assert flat.instruction == "put the bowl on the plate"
    assert flat.image is not None and flat.image.shape == (4, 5, 3)
    assert set(flat.extra["images"]) == {
        "observation.images.image", "observation.images.image2",
    }

    robot = libero_observation(
        {
            "pixels": {"agentview_image": image, "robot0_eye_in_hand_image": wrist},
            "robot_state": {
                "eef": {"pos": np.array([0.1, 0.2, 0.3]), "quat": np.array([0, 0, 0, 1.0])},
                "gripper": {"qpos": np.array([0.04, -0.04])},
            },
        },
        tick=0,
        instruction="from the suite",
    )
    assert robot.state.shape == (8,)
    assert np.allclose(robot.state[:3], [0.1, 0.2, 0.3])
    assert np.allclose(robot.state[3:6], 0)
    assert robot.instruction == "from the suite"


class _FakeLibero:
    def __init__(self, task_id):
        self.task_id = task_id
        self.init_state_id = 0
        self.resets: list[tuple] = []
        self.closed = False

    def reset(self, seed=None):
        self.resets.append((seed, self.init_state_id))
        obs = {
            "observation.state": np.zeros(8),
            "observation.images.image": np.zeros((2, 2, 3), dtype=np.uint8),
            "observation.images.image2": np.ones((2, 2, 3), dtype=np.uint8),
        }
        return obs, {"is_success": False, "task": f"task {self.task_id}"}

    def step(self, action):
        assert action.shape == (7,)
        obs = {
            "observation.state": np.ones(8),
            "observation.images.image": np.zeros((2, 2, 3), dtype=np.uint8),
            "observation.images.image2": np.ones((2, 2, 3), dtype=np.uint8),
        }
        return obs, 0.0, False, False, {"is_success": True, "task": f"task {self.task_id}"}

    def close(self):
        self.closed = True


def test_libero_env_picks_the_task_and_the_trial_from_the_seed():
    made: list[_FakeLibero] = []

    def factory(suite, task_id, **kwargs):
        assert suite == "libero_spatial"
        assert kwargs["control_mode"] == "relative"
        env = _FakeLibero(task_id)
        made.append(env)
        return env

    env = LiberoEnv("libero_spatial", max_steps=2, factory=factory)
    assert env.n_tasks == LIBERO_SUITES["libero_spatial"]
    assert env.rate_hz == 20 and env.max_steps == 2

    obs = env.reset(seed=12)  # task 2, trial 1
    assert obs.instruction == "task 2"
    assert made[0].task_id == 2
    assert made[0].resets == [(1, 1)]  # trial was written onto init_state_id before reset

    env.reset(seed=2)  # same task, trial 0: the env is reused
    assert len(made) == 1
    assert made[0].resets[-1] == (0, 0)

    _step, done, _info = env.step(np.zeros(7))
    assert env.success and not done
    _step, done, _info = env.step(np.zeros(7))
    assert done
    env.close()
    assert made[0].closed


class _InnerLibero:
    """LeRobot 0.7's LiberoEnv: uses init_states[init_state_id], then advances it."""

    def __init__(self, n_states=50):
        self._init_states = list(range(n_states))
        self._reset_stride = 1
        self.init_state_id = 0  # episode_index
        self.used: list[int] = []

    def reset(self, seed=None):
        self.used.append(self._init_states[self.init_state_id % len(self._init_states)])
        self.init_state_id += self._reset_stride
        return {
            "observation.state": np.full(8, float(self.used[-1])),
            "observation.images.image": np.zeros((2, 2, 3), dtype=np.uint8),
        }, {}


class _LocalVectorEnvLike:
    """LeRobot 0.7's LocalVectorEnv: the simulator sits in a private list, built on first reset."""

    num_envs = 1

    def __init__(self):
        self._envs: list[_InnerLibero] = []

    @property
    def unwrapped(self):
        return self

    def reset(self, seed=None):
        if not self._envs:
            self._envs.append(_InnerLibero())
        obs, _ = self._envs[0].reset(seed)
        batched = {key: np.asarray(value)[None] for key, value in obs.items()}
        return batched, {"is_success": np.array([False]), "task": ("pick the bowl",)}

    def step(self, actions):
        obs = {"observation.state": np.zeros((1, 8)),
               "observation.images.image": np.zeros((1, 2, 2, 3), dtype=np.uint8)}
        return obs, np.zeros(1), np.array([False]), np.array([False]), {
            "is_success": np.array([False]), "task": ("pick the bowl",)}


def test_libero_reaches_the_trial_inside_a_lazily_built_vector_env():
    # The 2026-12 runs: LeRobot 0.7 builds the LIBERO env inside LocalVectorEnv
    # on the first reset, under a private list. Setting the trial before that
    # reached nothing, and every episode started from initial state 0.
    made: list[_LocalVectorEnvLike] = []

    def factory(suite, task_id, **kwargs):
        made.append(_LocalVectorEnvLike())
        return made[-1]

    env = LiberoEnv("libero_spatial", factory=factory)
    for seed in (37, 117, 7, 307):  # task 7 each time; trials 3, 11, 0, 30
        obs = env.reset(seed=seed)
        assert env.last_init_state == seed // 10
        assert obs.state[0] == seed // 10
        assert obs.instruction == "pick the bowl"
    inner = made[0]._envs[0]
    assert len(made) == 1
    # One build reset (state 0, discarded), then exactly the trials asked for.
    assert inner.used == [0, 3, 11, 0, 30]


def test_libero_refuses_a_trial_past_the_initial_states():
    env = LiberoEnv("libero_spatial", factory=lambda *a, **k: _LocalVectorEnvLike())
    with pytest.raises(ValueError, match="initial states"):
        env.reset(seed=500)  # trial 50; LIBERO has 50 per task (0-49)


def test_libero_refuses_an_env_whose_initial_state_it_cannot_set():
    class _Opaque:  # e.g. an async vector env: the simulator lives in another process
        def reset(self, seed=None):
            return {"observation.state": np.zeros(8)}, {}

    env = LiberoEnv("libero_spatial", factory=lambda *a, **k: _Opaque())
    with pytest.raises(RuntimeError, match="initial state"):
        env.reset(seed=3)


def test_libero_rejects_an_unknown_suite():
    with pytest.raises(ValueError):
        LiberoEnv("libero_nope", factory=lambda *a, **k: None)
