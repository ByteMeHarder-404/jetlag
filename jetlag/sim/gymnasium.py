"""Any Gymnasium environment as a :class:`~jetlag.sim.env.ChunkEnv`.

The rollout loop only needs ``reset``, ``step`` and ``success``. Gymnasium
environments already have the first two, in their own observation layout and
with success reported in ``info`` rather than as a property. This adapter is
the translation: you say how an observation becomes a state and a camera
frame, and where the success flag lives.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import numpy as np

from ..types import Observation
from .env import ChunkEnv

__all__ = ["GymnasiumEnv"]

ObserveFn = Callable[[Any], Observation | Mapping[str, Any]]
SuccessFn = Callable[[Mapping[str, Any]], bool]


class GymnasiumEnv(ChunkEnv):
    """Wrap a Gymnasium environment, or any object with the same methods.

    Args:
        env: A Gymnasium environment, or a registered id (``gymnasium.make``).
            An object with ``reset(seed=)``, ``step`` and ``action_space`` is
            enough, which is what the tests use.
        rate_hz: Control rate. Gymnasium does not have one; the executor needs
            it to turn a latency in milliseconds into ticks.
        observe: ``gym_observation ->`` a jetlag :class:`~jetlag.types.Observation`,
            or a mapping with ``state`` and optional ``image``, ``instruction``
            and ``extra``. The tick is stamped here, so a returned observation's
            own tick is replaced.
        success_key: Key in ``info`` that means the task succeeded this step.
            ``None`` tries ``is_success``, then ``success``.
        success_fn: ``info -> bool``, used instead of ``success_key`` when given.
            Success latches for the episode: one true step is a successful episode.
        max_steps: Episode cap. Defaults to the environment's
            ``spec.max_episode_steps`` when it has one.
        make_kwargs: Passed to ``gymnasium.make`` when ``env`` is an id.
    """

    def __init__(
        self,
        env: Any,
        *,
        rate_hz: float,
        observe: ObserveFn,
        success_key: str | None = None,
        success_fn: SuccessFn | None = None,
        max_steps: int | None = None,
        make_kwargs: Mapping[str, Any] | None = None,
    ):
        if isinstance(env, str):
            import gymnasium as gym  # noqa: PLC0415

            env = gym.make(env, **dict(make_kwargs or {}))
        self.env = env
        self.rate_hz = float(rate_hz)
        self._observe = observe
        self.success_key = success_key
        self.success_fn = success_fn
        space = getattr(env, "action_space", None)
        shape = getattr(space, "shape", None)
        if not shape:
            raise ValueError("the environment needs an action_space with a shape")
        self.action_dim = int(np.prod(shape))
        if max_steps is None:
            spec = getattr(env, "spec", None)
            max_steps = getattr(spec, "max_episode_steps", None) if spec is not None else None
        if max_steps is None:
            raise ValueError("pass max_steps; this environment does not say how long an episode is")
        self.max_steps = int(max_steps)
        self._tick = 0
        self._success = False

    def _stamp(self, raw: Any) -> Observation:
        made = self._observe(raw)
        if isinstance(made, Observation):
            return Observation(
                tick=self._tick, state=np.asarray(made.state, dtype=float),
                image=made.image, instruction=made.instruction, extra=dict(made.extra),
            )
        if not isinstance(made, Mapping) or "state" not in made:
            raise TypeError("observe() must return an Observation or a mapping with 'state'")
        image = made.get("image")
        return Observation(
            tick=self._tick,
            state=np.asarray(made["state"], dtype=float).reshape(-1),
            image=None if image is None else np.asarray(image),
            instruction=made.get("instruction"),
            extra=dict(made.get("extra") or {}),
        )

    def _succeeded(self, info: Mapping[str, Any]) -> bool:
        if self.success_fn is not None:
            return bool(self.success_fn(info))
        if self.success_key is not None:
            return bool(info.get(self.success_key, False))
        for key in ("is_success", "success"):
            if key in info:
                return bool(info[key])
        return False

    def reset(self, seed: int | None = None) -> Observation:
        raw = self.env.reset(seed=seed)
        obs = raw[0] if isinstance(raw, tuple) else raw
        self._tick = 0
        self._success = False
        return self._stamp(obs)

    def step(self, action: np.ndarray) -> tuple[Observation, bool, dict[str, Any]]:
        action = np.asarray(action, dtype=np.float32).reshape(self.env.action_space.shape)
        out = self.env.step(action)
        if len(out) == 5:
            raw, _reward, terminated, truncated, info = out
            ended = bool(terminated or truncated)
        elif len(out) == 4:
            raw, _reward, ended, info = out
            ended = bool(ended)
        else:
            raise ValueError(f"step() returned {len(out)} values; expected 4 or 5")
        info = dict(info)
        self._tick += 1
        self._success = self._success or self._succeeded(info)
        done = ended or self._tick >= self.max_steps
        return self._stamp(raw), done, info

    @property
    def success(self) -> bool:
        return self._success

    def render(self) -> np.ndarray | None:
        render = getattr(self.env, "render", None)
        if render is None:
            return None
        frame = render()
        return None if frame is None else np.asarray(frame)

    def close(self) -> None:
        close = getattr(self.env, "close", None)
        if close is not None:
            close()
