"""Core data types: observations and action chunks.

The executor is action-space agnostic. It treats a chunk as an ``H x D`` array of
future actions plus the tick it was computed from, and never needs to know what
the ``D`` dimensions mean. Anything that depends on their meaning (blending
quaternions, for example) lives in :mod:`jetlag.executor.pose`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

__all__ = ["Observation", "Chunk"]


@dataclass(frozen=True)
class Observation:
    """What a backend is given in order to predict a chunk.

    Attributes:
        tick: Control tick at which this observation was taken. The executor
            sets this; it is the clock everything else is aligned to.
        state: Proprioceptive state, shape ``(S,)``. Layout is backend-defined.
        image: Optional camera frame, ``(H, W, 3)`` uint8.
        instruction: Optional natural-language instruction.
        extra: Anything else a particular backend needs.
    """

    tick: int
    state: np.ndarray
    image: np.ndarray | None = None
    instruction: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Chunk:
    """A predicted sequence of future actions.

    The timing convention is the single most important thing in this library:

        ``actions[i]`` is the action intended for tick ``t_obs + i``.

    A chunk computed from the observation at tick 100 therefore describes ticks
    100..100+H-1, *including the ticks that elapse while it is being computed*.
    If it only arrives at tick 103, its first three entries are already stale
    and index 3 is the one to execute now. Strategies that ignore this are
    executing a plan for a moment that has passed.

    Attributes:
        actions: ``(H, D)`` array of future actions.
        t_obs: Tick of the observation this was computed from.
        t_arrive: Tick at which this chunk became available to the executor.
            Equal to ``t_obs`` only when inference is instantaneous.
        cid: Monotonic id, assigned by the executor. Used to detect switches.
        meta: Free-form, e.g. measured round-trip latency for an API backend.
    """

    actions: np.ndarray
    t_obs: int
    t_arrive: int = 0
    cid: int = -1
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.actions.ndim != 2:
            raise ValueError(
                f"chunk actions must be 2-D (H, D), got shape {self.actions.shape}"
            )

    @property
    def horizon(self) -> int:
        """Number of actions, ``H``."""
        return int(self.actions.shape[0])

    @property
    def action_dim(self) -> int:
        """Width of one action, ``D``."""
        return int(self.actions.shape[1])

    @property
    def t_end(self) -> int:
        """First tick *not* covered by this chunk."""
        return self.t_obs + self.horizon

    def covers(self, t: int) -> bool:
        """Whether this chunk has an action intended for tick ``t``."""
        return self.t_obs <= t < self.t_end

    def lead(self, t: int) -> int:
        """Index into ``actions`` for tick ``t``; how far ahead it was predicted."""
        return t - self.t_obs

    def at(self, t: int) -> np.ndarray:
        """The action intended for tick ``t``."""
        if not self.covers(t):
            raise IndexError(
                f"chunk {self.cid} covers ticks [{self.t_obs}, {self.t_end}), not {t}"
            )
        return self.actions[t - self.t_obs]

    def overlap(self, other: Chunk) -> tuple[int, int]:
        """Half-open tick range covered by both chunks; empty if ``lo >= hi``."""
        return max(self.t_obs, other.t_obs), min(self.t_end, other.t_end)
