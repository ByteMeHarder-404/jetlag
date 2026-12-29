"""LIBERO as a :class:`~jetlag.sim.env.ChunkEnv`.

LIBERO is ten (or ninety) tasks that share a robot and differ in the scene and
the instruction. One episode here is one trial of one task: seed ``s`` is task
``s % n_tasks`` and trial ``s // n_tasks``, so a range of seeds covers every
task the same number of times and two strategies on the same seed see the same
task and the same initial state.

The environment itself is LeRobot's. This module maps its observation (two
cameras, an 8-D end-effector state, a language instruction) into a jetlag
:class:`~jetlag.types.Observation` and reads success from ``info``. Building
the simulator needs LeRobot's LIBERO extra; the mapping and the seed rule do
not, and those are what the tests cover.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np

from ..types import Observation
from .env import ChunkEnv

__all__ = [
    "LiberoEnv",
    "LIBERO_SUITES",
    "LIBERO_MAX_STEPS",
    "LIBERO_RATE_HZ",
    "suite_index",
    "libero_observation",
    "quat_xyzw_to_axis_angle",
]

LIBERO_RATE_HZ = 20.0
"""robosuite's control rate, which is the rate LIBERO is evaluated at."""

# Horizons used by the published LIBERO evaluations (OpenVLA and the VLA
# evals that followed it): a short suite is a few hundred steps, the long
# suite is 520. Cutting a suite short changes the success rate.
LIBERO_MAX_STEPS: dict[str, int] = {
    "libero_spatial": 220,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 520,
    "libero_90": 400,
}

LIBERO_SUITES: dict[str, int] = {
    "libero_spatial": 10,
    "libero_object": 10,
    "libero_goal": 10,
    "libero_10": 10,
    "libero_90": 90,
}
"""Tasks per suite. ``libero_10`` is LIBERO-Long."""

# robosuite camera name -> the key LeRobot's LIBERO env publishes.
_CAMERA_KEYS = {
    "agentview_image": "observation.images.image",
    "robot0_eye_in_hand_image": "observation.images.image2",
}

Factory = Callable[..., Any]


def suite_index(seed: int, n_tasks: int) -> tuple[int, int]:
    """``(task_id, trial)`` for an episode seed.

    Seeds ``0 .. n_tasks * k - 1`` are ``k`` trials of every task. Trial ``t``
    of task ``i`` is seed ``t * n_tasks + i``.
    """
    if n_tasks < 1:
        raise ValueError("a suite needs at least one task")
    if seed < 0:
        raise ValueError(f"seed must be >= 0, got {seed}")
    return int(seed) % int(n_tasks), int(seed) // int(n_tasks)


def quat_xyzw_to_axis_angle(quat: np.ndarray) -> np.ndarray:
    """Quaternion ``xyzw`` to an axis-angle vector, as LIBERO packs its state.

    A zero rotation (``xyzw = 0,0,0,1``) is a zero vector. This is the
    conversion the LIBERO state uses: position (3), this vector (3), gripper (2).
    """
    quat = np.asarray(quat, dtype=float).reshape(4).copy()
    quat[3] = min(1.0, max(-1.0, float(quat[3])))
    den = math.sqrt(max(0.0, 1.0 - quat[3] ** 2))
    if math.isclose(den, 0.0):
        return np.zeros(3)
    return (quat[:3] * 2.0 * math.acos(quat[3])) / den


def _unbatch(value: Any) -> Any:
    """Drop a vector-env batch of 1. A state ``(8,)`` is left alone."""
    array = np.asarray(value)
    if array.ndim >= 2 and array.shape[0] == 1 and array.shape[-1] != 1:
        return array[0]
    if array.ndim >= 3 and array.shape[0] == 1:
        return array[0]
    return value


def _as_uint8_image(value: Any) -> np.ndarray:
    image = np.asarray(_unbatch(value))
    if image.ndim == 3 and image.shape[0] in (1, 3) and image.shape[-1] not in (1, 3):
        image = np.transpose(image, (1, 2, 0))
    if image.dtype != np.uint8:
        image = np.clip(np.rint(image * (255.0 if image.max() <= 1.5 else 1.0)), 0, 255)
        image = image.astype(np.uint8)
    return np.ascontiguousarray(image)


def libero_observation(raw: Any, tick: int, instruction: str | None = None) -> Observation:
    """Map a LIBERO observation dict to a jetlag observation.

    Accepts LeRobot's flat form (``observation.state``, ``observation.images.*``,
    optional ``task``) and the earlier ``pixels`` / ``robot_state`` form. Both
    cameras are kept: the first is ``Observation.image``, and every camera is
    in ``extra["images"]`` under its ``observation.images.*`` key.
    """
    if not isinstance(raw, Mapping):
        raise TypeError(f"LIBERO observation must be a mapping, got {type(raw).__name__}")

    images: dict[str, np.ndarray] = {}
    for key, value in raw.items():
        if isinstance(key, str) and key.startswith("observation.images."):
            images[key] = _as_uint8_image(value)
    pixels = raw.get("pixels")
    if isinstance(pixels, Mapping):
        for key, value in pixels.items():
            name = _CAMERA_KEYS.get(str(key), str(key))
            if not name.startswith("observation.images."):
                name = f"observation.images.{name}"
            images.setdefault(name, _as_uint8_image(value))

    if "observation.state" in raw:
        state = np.asarray(_unbatch(raw["observation.state"]), dtype=float).reshape(-1)
    elif "robot_state" in raw:
        state = _state_from_robot(raw["robot_state"])
    else:
        raise ValueError(
            "LIBERO observation has neither observation.state nor robot_state: "
            f"{sorted(raw)}"
        )

    text = instruction
    for key in ("task", "instruction"):
        if text:
            break
        value = raw.get(key)
        if isinstance(value, str):
            text = value
        elif isinstance(value, list | tuple) and value and isinstance(value[0], str):
            text = value[0]

    primary = images.get("observation.images.image")
    if primary is None and images:
        primary = next(iter(images.values()))
    return Observation(
        tick=int(tick), state=state, image=primary, instruction=text, extra={"images": images},
    )


def _state_from_robot(robot: Mapping[str, Any]) -> np.ndarray:
    """8-D state from the raw robot dict: position, axis-angle, gripper."""
    eef = robot.get("eef") or {}
    pos = np.asarray(_unbatch(eef.get("pos")), dtype=float).reshape(-1)
    quat = np.asarray(_unbatch(eef.get("quat")), dtype=float).reshape(-1)
    gripper = robot.get("gripper") or {}
    qpos = np.asarray(_unbatch(gripper.get("qpos")), dtype=float).reshape(-1)
    if pos.shape != (3,) or quat.shape != (4,) or qpos.shape[0] < 1:
        raise ValueError(
            f"robot_state is missing eef pos/quat or gripper qpos "
            f"(pos {pos.shape}, quat {quat.shape}, gripper {qpos.shape})"
        )
    return np.concatenate([pos, quat_xyzw_to_axis_angle(quat), qpos[:2]])


def _init_state_holders(env: Any) -> list[Any]:
    """Every object under ``env`` that carries LeRobot's ``init_state_id``.

    LeRobot 0.7 wraps the LIBERO env in a ``LocalVectorEnv``, which keeps it in
    a private ``_envs`` list and builds it on the first reset. Older versions
    and plain gym vector envs use ``env``, ``unwrapped`` or ``envs``.
    """
    found: list[Any] = []
    seen: set[int] = set()
    stack = [env]
    while stack:
        obj = stack.pop()
        if obj is None or id(obj) in seen or isinstance(obj, str | bytes | int | float):
            continue
        seen.add(id(obj))
        if hasattr(obj, "init_state_id"):
            found.append(obj)
        for attr in ("unwrapped", "env"):
            child = getattr(obj, attr, None)
            if child is not None and child is not obj:
                stack.append(child)
        for attr in ("envs", "_envs"):
            envs = getattr(obj, attr, None)
            if isinstance(envs, list | tuple):
                stack.extend(envs)
    return found


def _set_trial(env: Any, trial: int) -> list[Any]:
    """Point every reachable LIBERO env at this trial's initial state.

    LeRobot uses ``init_states[init_state_id]`` on the next reset and then
    advances it, so a new env always starts at trial 0 unless this is set
    first. Returns the objects that were set (empty if none was reachable).
    """
    holders = _init_state_holders(env)
    for obj in holders:
        states = getattr(obj, "_init_states", None)
        n_states = len(states) if states is not None and hasattr(states, "__len__") else 0
        if n_states and trial >= n_states:
            raise ValueError(
                f"trial {trial} is past this task's {n_states} initial states; "
                f"use seeds below {n_states} x the number of tasks"
            )
        obj.init_state_id = int(trial)
    return holders


def _used_init_state(holders: list[Any], trial: int) -> int:
    """The initial state the last reset used, read back from LeRobot's counter."""
    obj = holders[0]
    stride = getattr(obj, "_reset_stride", None)
    if stride is None:  # not LeRobot's env: no counter to read back
        return int(trial)
    return int(obj.init_state_id) - int(stride)


def _import_libero_integration() -> None:
    """Import the simulator module so its env type is registered.

    LeRobot 0.7 moved it from ``lerobot.envs.libero`` to
    ``lerobot.sim.integrations.libero``. Either import is enough; neither means
    the extra is not installed.
    """
    try:
        import lerobot.sim.integrations.libero  # noqa: F401, PLC0415
        return
    except ImportError:
        pass
    try:
        import lerobot.envs.libero  # noqa: F401, PLC0415
    except ImportError as exc:
        raise ImportError(
            "LiberoEnv needs LeRobot's LIBERO extra. Install with: pip install 'lerobot[libero]'"
        ) from exc


def lerobot_libero_factory(
    suite: str,
    task_id: int,
    *,
    control_mode: str,
    image_size: int,
    max_steps: int,
) -> Any:
    """One LIBERO task from LeRobot, as a vector env of size 1."""
    _import_libero_integration()
    try:
        from lerobot.envs.configs import LiberoEnvConfig  # noqa: PLC0415
        from lerobot.envs.factory import make_task_env  # noqa: PLC0415
    except ImportError as exc:
        raise ImportError(
            "LiberoEnv needs LeRobot's LIBERO extra. Install with: pip install 'lerobot[libero]'"
        ) from exc
    config = LiberoEnvConfig(
        task=suite,
        task_ids=[int(task_id)],
        fps=int(LIBERO_RATE_HZ),
        control_mode=control_mode,
        observation_height=int(image_size),
        observation_width=int(image_size),
        episode_length=int(max_steps),
        init_states=True,
    )
    return make_task_env(config, task_group=suite, task_id=int(task_id), n_envs=1)


class _Single:
    """``reset`` / ``step`` for either a plain env or a vector env of size 1."""

    def __init__(self, env: Any):
        self.env = env
        self.vector = hasattr(env, "num_envs")

    def reset(self, seed: int) -> tuple[Any, dict]:
        if self.vector:
            out = self.env.reset(seed=[seed])
        else:
            out = self.env.reset(seed=seed)
        if isinstance(out, tuple):
            obs, info = out
        else:
            obs, info = out, {}
        return _index0(obs), dict(_index0(info) or {})

    def step(self, action: np.ndarray) -> tuple[Any, bool, dict]:
        action = np.asarray(action, dtype=np.float32).ravel()
        if self.vector:
            obs, _reward, terminated, truncated, info = self.env.step(action[None])
            done = bool(np.asarray(terminated).ravel()[0] or np.asarray(truncated).ravel()[0])
            return _index0(obs), done, dict(_index0(info) or {})
        out = self.env.step(action)
        if len(out) == 5:
            obs, _reward, terminated, truncated, info = out
            done = bool(terminated or truncated)
        else:
            obs, _reward, done, info = out
            done = bool(done)
        return obs, done, dict(info)

    def close(self) -> None:
        close = getattr(self.env, "close", None)
        if close is not None:
            close()


def _index0(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _index0(item) for key, item in value.items()}
    array = np.asarray(value) if not isinstance(value, str | bytes) else None
    if (
        array is not None and array.ndim >= 1 and array.shape[0] == 1 and array.dtype != object
    ):
        item = array[0]
        if array.ndim == 1:
            return item.item() if array.dtype.kind in "biuf" else item
        return item
    scalar = isinstance(value, list | tuple) and len(value) == 1
    if scalar and not isinstance(value[0], int | float):
        return value[0]
    return value


class LiberoEnv(ChunkEnv):
    """One LIBERO suite.

    Args:
        suite: ``libero_spatial``, ``libero_object``, ``libero_goal``,
            ``libero_10`` (long) or ``libero_90``.
        control_mode: ``"relative"`` (the SmolVLA LIBERO finetune) or
            ``"absolute"``.
        image_size: Camera height and width before the policy's own resize.
            256 matches the SmolVLA LIBERO checkpoint's camera shape.
        max_steps: Override the suite's published horizon.
        factory: ``(suite, task_id) -> env``. The default calls LeRobot.
            Tests pass a fake.
    """

    def __init__(
        self,
        suite: str = "libero_spatial",
        *,
        control_mode: str = "relative",
        image_size: int = 256,
        max_steps: int | None = None,
        factory: Factory | None = None,
    ):
        if suite not in LIBERO_SUITES:
            raise ValueError(f"unknown LIBERO suite {suite!r}; choose from {tuple(LIBERO_SUITES)}")
        self.suite = suite
        self.n_tasks = LIBERO_SUITES[suite]
        self.control_mode = control_mode
        self.image_size = int(image_size)
        self.max_steps = int(max_steps or LIBERO_MAX_STEPS[suite])
        self.rate_hz = LIBERO_RATE_HZ
        self.action_dim = 7
        self._factory = factory or lerobot_libero_factory
        self._cache: dict[int, _Single] = {}
        self._task_id: int | None = None
        self._env: _Single | None = None
        self._instruction = ""
        self._tick = 0
        self._success = False
        self.last_init_state: int | None = None
        """The initial state (trial) the last reset actually used."""

    def _env_for(self, task_id: int) -> _Single:
        if task_id not in self._cache:
            raw = self._factory(
                self.suite, task_id, control_mode=self.control_mode,
                image_size=self.image_size, max_steps=self.max_steps,
            )
            self._cache[task_id] = _Single(raw)
        return self._cache[task_id]

    def reset(self, seed: int | None = None) -> Observation:
        if seed is None:
            raise ValueError("LiberoEnv.reset needs a seed: it selects the task and the trial")
        task_id, trial = suite_index(int(seed), self.n_tasks)
        self._env = self._env_for(task_id)
        self._task_id = task_id
        holders = _set_trial(self._env.env, trial)
        if not holders:
            # LeRobot builds the simulator on its first reset: build it, then
            # point it at the trial. Without this every episode is trial 0.
            self._env.reset(trial)
            holders = _set_trial(self._env.env, trial)
        if not holders:
            raise RuntimeError(
                "cannot select the LIBERO initial state: nothing under the env carries "
                "init_state_id, so every episode would start from the same state"
            )
        raw, info = self._env.reset(trial)
        used = _used_init_state(holders, trial)
        if used != trial:
            raise RuntimeError(f"seed {seed} asked for initial state {trial}; the env used {used}")
        self.last_init_state = used
        described = info.get("task") or getattr(self._env.env, "task_description", "") or ""
        self._instruction = str(described)
        self._tick = 0
        self._success = False
        return libero_observation(raw, self._tick, self._instruction or None)

    def step(self, action: np.ndarray) -> tuple[Observation, bool, dict[str, Any]]:
        if self._env is None:
            raise RuntimeError("reset() before step()")
        raw, ended, info = self._env.step(np.asarray(action, dtype=np.float32).reshape(7))
        self._tick += 1
        self._success = self._success or bool(info.get("is_success", info.get("success", False)))
        done = ended or self._tick >= self.max_steps
        text = info.get("task") if isinstance(info.get("task"), str) else self._instruction
        return libero_observation(raw, self._tick, text or None), done, info

    @property
    def success(self) -> bool:
        return self._success

    def close(self) -> None:
        for env in self._cache.values():
            env.close()
        self._cache.clear()
        self._env = None
