"""Driving an executor for a fixed number of ticks.

Simulator-free, so it works with the scripted backend and with any environment
once one is wired in. The point is that the tick loop lives in exactly one
place: whatever the backend and strategy are, the clock advances the same way.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from ..executor.core import ExecutionLog, Executor
from ..types import Observation

__all__ = ["rollout", "rollout_env", "EpisodeResult"]

StateFn = Callable[[int, np.ndarray | None], np.ndarray]


def rollout(
    executor: Executor,
    n_ticks: int,
    state_fn: StateFn | None = None,
    instruction: str | None = None,
    start_tick: int = 0,
    reset: bool = True,
) -> ExecutionLog:
    """Run ``n_ticks`` control steps and return the log.

    Args:
        executor: The executor to drive.
        n_ticks: Number of control ticks.
        state_fn: ``(tick, last_action) -> state``. Defaults to echoing the last
            action as the state, which is what a perfectly tracking robot would
            report. Backends that ignore state (the scripted one) do not care.
        instruction: Passed through on every observation.
        start_tick: Tick to start from.
        reset: Reset the executor (and so the backend and strategy) first.
    """
    if reset:
        executor.reset()
    dim = int(getattr(executor.backend, "action_dim", 0))
    last: np.ndarray | None = None
    for i in range(n_ticks):
        t = start_tick + i
        if state_fn is not None:
            state = np.asarray(state_fn(t, last), dtype=float)
        else:
            state = last if last is not None else np.zeros(dim, dtype=float)
        last = executor.step(Observation(tick=t, state=state, instruction=instruction))
    return executor.log


@dataclass
class EpisodeResult:
    """One episode in an environment: what happened, and whether it worked."""

    log: ExecutionLog
    success: bool
    n_ticks: int
    seed: int | None = None
    frames: list[np.ndarray] = field(default_factory=list)
    info: dict = field(default_factory=dict)


def rollout_env(
    executor: Executor,
    env,
    seed: int | None = None,
    max_ticks: int | None = None,
    instruction: str | None = None,
    record_video: bool = False,
    stop_on_success: bool = False,
) -> EpisodeResult:
    """Drive an executor against a :class:`~jetlag.sim.env.ChunkEnv`.

    The environment keeps stepping whether or not a chunk has arrived, which is
    the point: inference latency is not a pause button, and a strategy that
    stalls loses ground in the world while it waits.

    Args:
        executor: The executor to drive. Reset before the episode.
        env: Environment implementing reset/step/success.
        seed: Episode seed, passed to the environment.
        max_ticks: Tick cap. Defaults to the environment's ``max_steps``.
        instruction: Passed through to the backend on every observation.
        record_video: Collect rendered frames. Memory-hungry; off by default.
        stop_on_success: End as soon as the task is achieved. Off by default,
            so that every strategy is measured over the same horizon.
    """
    executor.reset()
    obs = env.reset(seed=seed)
    limit = int(max_ticks) if max_ticks else int(getattr(env, "max_steps", 300))
    frames: list[np.ndarray] = []
    info: dict = {}
    ticks = 0

    for _ in range(limit):
        if instruction is not None and obs.instruction is None:
            obs = Observation(
                tick=obs.tick, state=obs.state, image=obs.image, instruction=instruction
            )
        action = executor.step(obs)
        obs, done, info = env.step(action)
        ticks += 1
        if record_video:
            frame = env.render()
            if frame is not None:
                frames.append(frame)
        if done or (stop_on_success and env.success):
            break

    return EpisodeResult(
        log=executor.log,
        success=bool(env.success),
        n_ticks=ticks,
        seed=seed,
        frames=frames,
        info=dict(info),
    )
