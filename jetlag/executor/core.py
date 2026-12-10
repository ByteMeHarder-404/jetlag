"""The executor: the tick loop, the latency queue, and the log.

The executor owns the clock. Each tick it

1. delivers any chunk whose inference time has elapsed,
2. drops chunks that no longer cover the current tick,
3. asks the strategy whether to request a new chunk, and
4. asks the strategy for the one action to execute now.

Inference latency is simulated rather than real: when a request is issued the
backend is called immediately, but the resulting chunk is withheld until
``t + latency`` ticks. This gives exact, reproducible control over the delay,
which is the variable the whole benchmark sweeps. A real-robot deployment would
put the call on a worker thread instead; the strategy code would not change,
because strategies only ever see ``t_obs`` and ``t_arrive``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:  # strategies imports ExecutorContext from here, so only for hints
    from .strategies import Strategy

from ..backends.base import Backend
from ..types import Chunk, Observation
from .pose import ActionSpace, EuclideanSpace

__all__ = ["Executor", "ExecutorContext", "TickRecord", "ExecutionLog"]

Latency = int | Callable[[int], int]


@dataclass
class ExecutorContext:
    """What a strategy is allowed to know when it decides."""

    t: int
    chunks: list[Chunk]
    """Chunks that cover tick ``t``, oldest first."""
    last_action: np.ndarray | None
    space: ActionSpace
    pending: int
    """Requests in flight. A strategy should not queue a second one blindly."""
    horizon: int
    ticks_since_request: int
    """Ticks since the last request was *issued* (not since it arrived)."""


@dataclass
class TickRecord:
    """One executed tick, kept for the metrics."""

    t: int
    action: np.ndarray
    source: int | None
    """``cid`` of the chunk the action came from, or that dominated the blend."""
    switched: bool
    """True when ``source`` differs from the previous tick: a chunk boundary."""
    n_available: int
    requested: bool
    stalled: bool
    """True when no chunk covered this tick and the last action was held."""


@dataclass
class ExecutionLog:
    """Everything one episode did, in a form the metrics can consume."""

    records: list[TickRecord] = field(default_factory=list)
    chunks: list[Chunk] = field(default_factory=list)
    """Every chunk produced this episode, in request order."""
    rate_hz: float = 30.0

    @property
    def actions(self) -> np.ndarray:
        """``(T, D)`` array of executed actions."""
        if not self.records:
            return np.zeros((0, 0))
        return np.stack([r.action for r in self.records])

    @property
    def ticks(self) -> np.ndarray:
        return np.array([r.t for r in self.records])

    @property
    def switch_ticks(self) -> list[int]:
        """Ticks at which a different chunk took over."""
        return [r.t for r in self.records if r.switched]

    @property
    def stall_ticks(self) -> list[int]:
        return [r.t for r in self.records if r.stalled]

    @property
    def n_requests(self) -> int:
        return len(self.chunks)


class Executor:
    """Drives a chunk-predicting backend in closed loop under injected latency.

    Args:
        backend: The policy.
        strategy: When to re-query and how to stitch. See
            :mod:`jetlag.executor.strategies`.
        latency: Ticks between issuing a request and the chunk arriving. Either
            a constant or a callable ``(tick) -> ticks``, for replaying a
            measured latency distribution.
        space: Action space, for blending and averaging. Defaults to Euclidean.
        warm_start: If true, the very first request arrives instantly. This
            models a robot that is stationary before the episode begins and
            spares every strategy an undefined stall at tick 0. With it false,
            the executor holds ``initial_action`` (or zeros) until the first
            chunk lands.
        initial_action: What to hold before any chunk exists.
    """

    def __init__(
        self,
        backend: Backend,
        strategy: Strategy,
        latency: Latency = 0,
        space: ActionSpace | None = None,
        warm_start: bool = True,
        initial_action: np.ndarray | None = None,
    ):
        self.backend = backend
        self.strategy = strategy
        self.latency = latency
        self.space = space if space is not None else EuclideanSpace()
        self.warm_start = bool(warm_start)
        self.initial_action = (
            None if initial_action is None else np.asarray(initial_action, dtype=float)
        )
        self.log = ExecutionLog(rate_hz=getattr(backend, "rate_hz", 30.0))
        self._live: list[Chunk] = []
        self._pending: list[Chunk] = []
        self._next_cid = 0
        self._last_action: np.ndarray | None = None
        self._last_source: int | None = None
        self._last_request_tick: int | None = None
        self._started = False

    def reset(self) -> None:
        """Start a fresh episode. Also resets the backend and the strategy."""
        self.backend.reset()
        self.strategy.reset()
        self.log = ExecutionLog(rate_hz=getattr(self.backend, "rate_hz", 30.0))
        self._live = []
        self._pending = []
        self._next_cid = 0
        self._last_action = None
        self._last_source = None
        self._last_request_tick = None
        self._started = False

    def _latency_at(self, t: int) -> int:
        d = self.latency(t) if callable(self.latency) else self.latency
        if d < 0:
            raise ValueError(f"latency must be >= 0, got {d}")
        return int(d)

    def step(self, obs: Observation) -> np.ndarray:
        """Advance one control tick and return the action to execute now."""
        t = obs.tick
        # Every tick, not only on requests: history-conditioned policies need it.
        self.backend.observe(obs)

        # 1. Deliver chunks whose inference time has elapsed.
        self._live.extend(c for c in self._pending if c.t_arrive <= t)
        self._pending = [c for c in self._pending if c.t_arrive > t]

        # 2. Forget chunks that have run past their horizon.
        self._live = [c for c in self._live if c.covers(t)]
        self._live.sort(key=lambda c: (c.t_obs, c.cid))

        # 3. Decide whether to ask for a new chunk.
        ctx = self._context(t)
        requested = self.strategy.should_request(ctx)
        if requested:
            self._request(obs)
            # A warm start or zero latency means it is usable on this very tick.
            self._live.extend(c for c in self._pending if c.t_arrive <= t)
            self._pending = [c for c in self._pending if c.t_arrive > t]
            self._live.sort(key=lambda c: (c.t_obs, c.cid))
            ctx = self._context(t)

        # 4. Pick the action.
        stalled = False
        source: int | None
        if ctx.chunks:
            action, source = self.strategy.select(ctx)
            action = np.asarray(action, dtype=float)
        elif self._last_action is not None:
            action, source, stalled = self._last_action, self._last_source, True
        else:
            width = getattr(self.backend, "action_dim", 0)
            action = (
                self.initial_action
                if self.initial_action is not None
                else np.zeros(width, dtype=float)
            )
            source, stalled = None, True

        switched = (
            source is not None and self._last_source is not None and source != self._last_source
        )
        self.log.records.append(
            TickRecord(
                t=t,
                action=action.copy(),
                source=source,
                switched=switched,
                n_available=len(ctx.chunks),
                requested=requested,
                stalled=stalled,
            )
        )
        self._last_action = action
        if source is not None:
            self._last_source = source
        return action

    def _context(self, t: int) -> ExecutorContext:
        since = 10**9 if self._last_request_tick is None else t - self._last_request_tick
        return ExecutorContext(
            t=t,
            chunks=list(self._live),
            last_action=self._last_action,
            space=self.space,
            pending=len(self._pending),
            horizon=int(getattr(self.backend, "horizon", 0)),
            ticks_since_request=since,
        )

    def _request(self, obs: Observation) -> Chunk:
        """Call the backend and queue the result for delivery after the latency."""
        t = obs.tick
        d = 0 if (self.warm_start and not self._started) else self._latency_at(t)
        self._started = True
        actions = self.backend.predict(obs)
        chunk = Chunk(
            actions=np.asarray(actions, dtype=float),
            t_obs=t,
            t_arrive=t + d,
            cid=self._next_cid,
            meta={"latency_ticks": d},
        )
        self._next_cid += 1
        self._last_request_tick = t
        self._pending.append(chunk)
        self.log.chunks.append(chunk)
        return chunk
