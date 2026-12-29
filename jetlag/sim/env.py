"""Environments the executor can be driven against.

Two live here: a thin wrapper over ``gym-aloha`` for the real benchmark, and a
dependency-free mock with the same shapes and interface. The mock is not a toy
convenience — it is what lets the whole benchmark harness be tested on a laptop
with no MuJoCo, so that the only thing untested before a Kaggle run is the
policy itself.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np

from ..types import Observation

__all__ = ["ChunkEnv", "AlohaEnv", "LazyFrame", "MockAlohaEnv", "PushTEnv", "ticks_for_ms"]


def ticks_for_ms(ms: float, rate_hz: float) -> int:
    """Control ticks corresponding to a wall-clock delay, rounded to nearest.

    Latency is a physical quantity but the executor counts ticks, and the two
    only line up through the control rate. At ALOHA's 50 Hz one tick is 20 ms,
    so a 100 ms round trip is 5 ticks.
    """
    return int(round(ms * rate_hz / 1000.0))


class LazyFrame:
    """A camera frame that is rendered only when something reads it.

    Stands in for ``Observation.image``. Anything that does
    ``np.asarray(obs.image)`` - the ACT backend, the PokeBot encoder, the video
    script - gets the frame, rendered then and cached. Anything that does not
    read it never pays for it. In the ALOHA benchmark the policy reads a frame
    on 4-20 ticks of 400, and rendering was 93% of an episode.

    **It refuses to render a stale frame.** Rendering reads the simulator's
    current state, so a frame read after the environment has stepped would
    silently show a later moment than its observation claims. That would be a
    wrong-but-plausible input, the worst kind, so it raises instead.
    """

    __slots__ = ("_render", "_tick", "_current_tick", "_frame", "shape", "dtype", "ndim")

    def __init__(self, render, tick: int, current_tick, shape=(480, 640, 3)):
        self._render = render
        self._tick = int(tick)
        self._current_tick = current_tick
        self._frame: np.ndarray | None = None
        self.shape = tuple(shape)
        self.dtype = np.dtype(np.uint8)
        self.ndim = len(self.shape)

    def materialize(self) -> np.ndarray:
        if self._frame is None:
            now = self._current_tick()
            if now != self._tick:
                raise RuntimeError(
                    f"frame for tick {self._tick} requested at tick {now}: the simulator "
                    "has moved on, so rendering now would show the wrong moment"
                )
            self._frame = np.asarray(self._render(), dtype=np.uint8)
        return self._frame

    def __array__(self, dtype=None, copy=None):
        frame = self.materialize()
        return frame if dtype is None else frame.astype(dtype)

    def __repr__(self) -> str:
        state = "rendered" if self._frame is not None else "not rendered"
        return f"LazyFrame(tick={self._tick}, {state})"


class ChunkEnv(ABC):
    """Minimal environment interface: reset, step, report success."""

    rate_hz: float
    action_dim: int
    max_steps: int

    @abstractmethod
    def reset(self, seed: int | None = None) -> Observation:
        """Start an episode and return the observation at tick 0."""

    @abstractmethod
    def step(self, action: np.ndarray) -> tuple[Observation, bool, dict[str, Any]]:
        """Apply one action. Returns the next observation, whether the episode
        is over, and an info dict."""

    @property
    @abstractmethod
    def success(self) -> bool:
        """Whether the task has been achieved in this episode so far."""

    def render(self) -> np.ndarray | None:
        """An RGB frame for video, or None if rendering is unavailable."""
        return None

    def close(self) -> None:
        pass


class AlohaEnv(ChunkEnv):
    """``gym_aloha/AlohaTransferCube-v0``: bimanual cube handover, 14-D joints.

    Episodes are 400 steps at 50 Hz, i.e. 8 seconds, against an ACT chunk of
    100 steps. Four chunks per episode means the stitching decisions are a
    large share of what happens, which is what makes this a useful benchmark
    rather than a formality.

    **400, not 300.** ``gym_aloha`` registers the task with
    ``max_episode_steps=300``, but LeRobot does not use that number: its
    ``AlohaEnvConfig`` sets ``episode_length = 400`` and passes it into
    ``gym.make`` as ``max_episode_steps``, so the published success rates were
    measured over 8-second episodes. Taking the registered 300 instead cost a
    real amount of success — 0.60 measured against the published 0.83 — because
    the policy was cut off mid-task, not because it was driven wrongly.

    Success in gym-aloha is a staged reward (approach, grasp, transfer, hold);
    the task counts as solved only at the maximum stage. The maximum is read
    from the environment where it exposes one, rather than hard-coded.

    Validated: open loop at 0 ms scores 81/100 against the published 0.83.
    Observation-key handling is deliberately tolerant.

    Args:
        task: Gym id. The bare ``AlohaTransferCube-v0`` is also accepted and
            gets the ``gym_aloha/`` prefix added.
        obs_type: gym-aloha observation mode; the default supplies both the
            camera and joint positions, which is what ACT needs.
        max_steps: Episode cap, in control ticks. Defaults to LeRobot's 400
            rather than gym-aloha's registered 300, so that numbers from here
            are comparable with the published ones.
        lazy_render: Render the ``top`` camera only when the observation's
            image is actually read, instead of three cameras on every tick.
            Outcomes are identical (``scripts/check_lazy_render.py``); an
            episode is roughly 10x cheaper.
    """

    #: LeRobot's ``AlohaEnvConfig.episode_length``. Changing this breaks
    #: comparability with every published ALOHA success rate.
    LEROBOT_EPISODE_LENGTH = 400

    def __init__(
        self,
        task: str = "gym_aloha/AlohaTransferCube-v0",
        obs_type: str = "pixels_agent_pos",
        max_steps: int | None = None,
        render_mode: str | None = None,
        lazy_render: bool = True,
    ):
        import gym_aloha  # noqa: F401, PLC0415 — registers the environments
        import gymnasium as gym  # noqa: PLC0415 — deliberately lazy

        if "/" not in task:
            task = f"gym_aloha/{task}"
        self.max_steps = int(max_steps or self.LEROBOT_EPISODE_LENGTH)
        # Passed to gym.make, not just enforced here: the registered default is
        # 300, and gymnasium's own TimeLimit wrapper would truncate the episode
        # at 300 before this class ever got to tick 400.
        kwargs: dict[str, Any] = {"obs_type": obs_type, "max_episode_steps": self.max_steps}
        if render_mode:
            kwargs["render_mode"] = render_mode
        self.env = gym.make(task, **kwargs)
        self.task = task
        self.lazy_render = bool(lazy_render) and "pixels" in obs_type
        if self.lazy_render:
            self._stop_eager_rendering()

        self.rate_hz = float(getattr(self.env.unwrapped, "fps", 50))
        self.action_dim = int(np.prod(self.env.action_space.shape or ()))
        self._max_reward = getattr(self.env.unwrapped, "max_reward", 4)
        self._best_reward = 0.0
        self._tick = 0

    _PLACEHOLDER = np.zeros((1, 1, 3), dtype=np.uint8)

    def _physics(self):
        return self.env.unwrapped._env.physics

    def _stop_eager_rendering(self) -> None:
        """Make gym-aloha's task skip its three renders per tick.

        ``TransferCubeTask.get_observation`` renders ``top``, ``angle`` and
        ``front_close`` at 480x640 on every step, and gym-aloha keeps only
        ``top``. Its own code is reused unchanged - qpos, qvel and env_state are
        still computed by gym-aloha - with ``physics.render`` swapped for a
        placeholder for the duration of the call. The real ``top`` frame is
        then rendered on demand by :class:`LazyFrame`, with the identical call.
        """
        task = self.env.unwrapped._env.task  # type: ignore[attr-defined]  # gym-aloha internal
        original = task.get_observation
        placeholder = self._PLACEHOLDER

        def get_observation_without_rendering(physics):
            physics.render = lambda *args, **kwargs: placeholder
            try:
                return original(physics)
            finally:
                del physics.render  # back to the class's method

        task.get_observation = get_observation_without_rendering

    def _render_top(self) -> np.ndarray:
        # The same call gym-aloha's task makes for the frame it keeps.
        return self._physics().render(height=480, width=640, camera_id="top")

    def _observation(self, raw: Any) -> Observation:
        """Pull state and image out of gym-aloha's nested observation dict."""
        state: np.ndarray | None = None
        image: Any = None  # an array, or a LazyFrame that renders on first use
        if isinstance(raw, dict):
            for key in ("agent_pos", "observation.state", "state", "qpos"):
                if key in raw:
                    state = np.asarray(raw[key], dtype=float).ravel()
                    break
            pixels = raw.get("pixels", raw.get("images"))
            if self.lazy_render:
                pixels = None
                image = LazyFrame(self._render_top, self._tick, lambda: self._tick)
            if isinstance(pixels, dict):
                image = np.asarray(pixels.get("top", next(iter(pixels.values()))))
            elif pixels is not None:
                image = np.asarray(pixels)
        else:
            state = np.asarray(raw, dtype=float).ravel()

        if state is None:
            raise KeyError(
                f"no proprioceptive state in observation keys {sorted(raw)}; "
                "pass obs_type='pixels_agent_pos'"
            )
        return Observation(tick=self._tick, state=state, image=image)

    def reset(self, seed: int | None = None) -> Observation:
        raw, _ = self.env.reset(seed=seed)
        self._best_reward = 0.0
        self._tick = 0
        return self._observation(raw)

    def step(self, action: np.ndarray) -> tuple[Observation, bool, dict[str, Any]]:
        action = np.asarray(action, dtype=np.float32).ravel()
        raw, reward, terminated, truncated, info = self.env.step(action)
        self._best_reward = max(self._best_reward, float(reward))
        self._tick += 1
        done = bool(terminated or truncated) or self._tick >= self.max_steps
        info = dict(info)
        info["best_reward"] = self._best_reward
        return self._observation(raw), done, info

    @property
    def success(self) -> bool:
        return self._best_reward >= self._max_reward

    def render(self) -> np.ndarray | None:
        try:
            frame = self.env.render()
        except Exception:
            return None
        return None if frame is None else np.asarray(frame)

    def close(self) -> None:
        self.env.close()


class PushTEnv(ChunkEnv):
    """``gym_pusht/PushT-v0``: push a T-shaped block into a target pose, 2-D.

    The second real benchmark, chosen to differ from ALOHA in every way that
    matters here: a different policy class (Diffusion Policy, which samples
    multimodal plans), a different task, a 2-D action (the pusher's target
    position, in pixels, 0-512) and a 10 Hz control rate, so one tick is
    100 ms rather than 20.

    Episodes are 300 steps (30 s), LeRobot's ``PushtEnvConfig.episode_length``
    and gym-pusht's registered limit. **Success** is gym-pusht's own rule: the
    block covers more than 95% of the goal region at some tick; the episode
    ends there. That is the definition behind the checkpoint's published
    65.4% (``eval_info.json``, 500 episodes).

    The 96x96 camera is rendered by gym-pusht on every step; at that size it
    costs little, so there is no lazy path here.
    """

    LEROBOT_EPISODE_LENGTH = 300

    def __init__(
        self,
        task: str = "gym_pusht/PushT-v0",
        obs_type: str = "pixels_agent_pos",
        max_steps: int | None = None,
    ):
        import gym_pusht  # noqa: F401, PLC0415 — registers the environment
        import gymnasium as gym  # noqa: PLC0415

        if "/" not in task:
            task = f"gym_pusht/{task}"
        self.max_steps = int(max_steps or self.LEROBOT_EPISODE_LENGTH)
        self.env = gym.make(task, obs_type=obs_type, max_episode_steps=self.max_steps)
        self.task = task
        self.rate_hz = float(self.env.unwrapped.metadata.get("render_fps", 10))
        self.action_dim = int(np.prod(self.env.action_space.shape or ()))
        self._tick = 0
        self._success = False
        self.coverage = 0.0

    def _observation(self, raw: Any) -> Observation:
        return Observation(
            tick=self._tick,
            state=np.asarray(raw["agent_pos"], dtype=float).ravel(),
            image=np.asarray(raw["pixels"], dtype=np.uint8),
        )

    def reset(self, seed: int | None = None) -> Observation:
        raw, _ = self.env.reset(seed=seed)
        self._tick = 0
        self._success = False
        self.coverage = 0.0
        return self._observation(raw)

    def step(self, action: np.ndarray) -> tuple[Observation, bool, dict[str, Any]]:
        action = np.asarray(action, dtype=np.float32).ravel()
        raw, _reward, terminated, truncated, info = self.env.step(action)
        self._tick += 1
        self.coverage = max(self.coverage, float(info.get("coverage", 0.0)))
        self._success = self._success or bool(info.get("is_success", False))
        done = bool(terminated or truncated) or self._tick >= self.max_steps
        return self._observation(raw), done, dict(info)

    @property
    def success(self) -> bool:
        return self._success

    def render(self) -> np.ndarray | None:
        try:
            frame = self.env.render()
        except Exception:
            return None
        return None if frame is None else np.asarray(frame)

    def close(self) -> None:
        self.env.close()


class MockAlohaEnv(ChunkEnv):
    """ALOHA's shapes and dynamics-free behaviour, with no MuJoCo required.

    The arm is modelled as a first-order tracker: joints move a fixed fraction
    of the way toward the commanded position each tick. That is enough to make
    the benchmark harness exercisable end to end — latency, stalls, success
    accounting, video frames — without pretending to be physics.

    Success is defined as holding the joint configuration close to a fixed
    target for a number of consecutive ticks, so a trajectory that is smooth
    and accurate succeeds and one that oscillates or lags does not.
    """

    def __init__(
        self,
        action_dim: int = 14,
        rate_hz: float = 50.0,
        max_steps: int = 300,
        image_size: tuple[int, int] = (96, 96),
        gain: float = 0.3,
        tolerance: float = 0.25,
        hold_ticks: int = 10,
        seed: int = 0,
    ):
        self.action_dim = int(action_dim)
        self.rate_hz = float(rate_hz)
        self.max_steps = int(max_steps)
        self.image_size = image_size
        self.gain = float(gain)
        self.tolerance = float(tolerance)
        self.hold_ticks = int(hold_ticks)
        self.seed = int(seed)
        self.target = self.target_for(seed, self.action_dim)
        self.state: np.ndarray = np.zeros(self.action_dim)
        self._tick = 0
        self._held = 0
        self._success = False

    @staticmethod
    def target_for(seed: int, action_dim: int = 14) -> np.ndarray:
        """The goal this environment draws for a given episode seed.

        Exposed so that a stand-in policy can be told where to go. A real
        policy infers the goal from the camera; this one cannot, and hiding
        that behind a shared RNG would quietly make most episodes fail for
        reasons unrelated to the strategy being measured.
        """
        return np.random.default_rng(int(seed)).normal(0.0, 1.0, int(action_dim))

    def reset(self, seed: int | None = None) -> Observation:
        if seed is not None:
            self.seed = int(seed)
            self.target = self.target_for(seed, self.action_dim)
        self.state = np.zeros(self.action_dim)
        self._tick = 0
        self._held = 0
        self._success = False
        return Observation(tick=0, state=self.state.copy(), image=self._image())

    def _image(self) -> np.ndarray:
        """A frame that depends on the state, so video and caching are exercised."""
        h, w = self.image_size
        frame = np.zeros((h, w, 3), dtype=np.uint8)
        x = int(np.clip((self.state[0] + 2.0) / 4.0, 0.0, 1.0) * (w - 1))
        y = int(np.clip((self.state[1] + 2.0) / 4.0, 0.0, 1.0) * (h - 1))
        frame[max(0, y - 3) : y + 4, max(0, x - 3) : x + 4] = (255, 120, 0)
        return frame

    def step(self, action: np.ndarray) -> tuple[Observation, bool, dict[str, Any]]:
        action = np.asarray(action, dtype=float).ravel()
        if action.shape != (self.action_dim,):
            raise ValueError(f"expected action of shape ({self.action_dim},), got {action.shape}")
        self.state = self.state + self.gain * (action - self.state)
        self._tick += 1

        if float(np.linalg.norm(self.state - self.target)) < self.tolerance:
            self._held += 1
            if self._held >= self.hold_ticks:
                self._success = True
        else:
            self._held = 0

        done = self._tick >= self.max_steps
        obs = Observation(tick=self._tick, state=self.state.copy(), image=self._image())
        return obs, done, {"held": self._held, "success": self._success}

    @property
    def success(self) -> bool:
        return self._success

    def render(self) -> np.ndarray | None:
        return self._image()
