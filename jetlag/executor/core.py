"""The executor: the tick loop, the latency queue, and the log.

The executor owns the clock. Each tick it

1. delivers any chunk whose inference time has elapsed,
2. drops chunks that no longer cover the current tick,
3. asks the strategy whether to request a new chunk, and
4. asks the strategy for the one action to execute now.

Inference latency is simulated rather than real: when a request is issued the
backend is called immediately, but the resulting chunk is withheld until its
latency has elapsed. This gives exact, reproducible control over the delay,
which is the variable the whole benchmark sweeps. Latency is given in
milliseconds and converted to control ticks at the control rate.

**Requests in flight.** What happens when a request is due while another is
still computing is a real design choice, set by ``inflight``:

* ``"wait"`` (default): no new request until the pending one has arrived. The
  effective replan interval becomes ``max(k, latency)``.
* ``"supersede"``: requests go out on the strategy's schedule even while others
  are pending, up to ``max_inflight`` at once. A chunk that arrives after one
  computed from a newer observation is dropped: the newest observation wins.
* ``"cancel"``: a new request cancels every pending one. Nothing stale ever
  arrives, but if latency exceeds the replan interval nothing arrives at all.

``servers`` says whether pending requests compute concurrently (``None``: a
server that batches, or several GPUs) or one at a time (``1``: one GPU; later
requests queue behind earlier ones). Cancelled and dropped requests are
counted as wasted.
"""

from __future__ import annotations

import time
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:  # strategies imports ExecutorContext from here, so only for hints
    from .strategies import Strategy

from ..backends.base import Backend
from ..latency import LatencyModel
from ..types import Chunk, Observation
from .pose import ActionSpace, EuclideanSpace

__all__ = ["Executor", "ExecutorContext", "TickRecord", "ExecutionLog", "INFLIGHT_POLICIES"]

Latency = int | Callable[[int], int]
LatencyMs = float | int | LatencyModel | Callable[[int], float]

INFLIGHT_POLICIES = ("wait", "supersede", "cancel")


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
    may_overlap: bool = False
    """Whether a request may be issued while others are pending (``inflight``
    is ``"supersede"`` with room left, or ``"cancel"``). With the default
    ``"wait"`` it is False, and a strategy should not request while pending."""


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
    """Every chunk requested this episode, in request order, including wasted ones."""
    rate_hz: float = 30.0
    cancelled: list[Chunk] = field(default_factory=list)
    """Requests cancelled before they arrived (``inflight="cancel"``)."""
    dropped: list[Chunk] = field(default_factory=list)
    """Chunks discarded on arrival because a newer one had already arrived."""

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

    @property
    def n_wasted(self) -> int:
        """Requests whose chunk never became usable: cancelled or dropped."""
        return len(self.cancelled) + len(self.dropped)


class Executor:
    """Drives a chunk-predicting backend in closed loop under injected latency.

    Args:
        backend: The policy.
        strategy: When to re-query and how to stitch. See
            :mod:`jetlag.executor.strategies`.
        latency: *Deprecated:* latency in control ticks, a constant or a
            callable ``(tick) -> ticks``. Use ``latency_ms``. A
            :class:`~jetlag.sim.LatencyModel` given here is treated as
            ``latency_ms``.
        space: Action space, for blending and averaging. Defaults to Euclidean.
        warm_start: If true, the very first request arrives instantly. This
            models a robot that is stationary before the episode begins and
            spares every strategy an undefined stall at tick 0. With it false,
            the executor holds ``initial_action`` (or zeros) until the first
            chunk lands.
        initial_action: What to hold before any chunk exists.
        latency_ms: Inference latency in milliseconds: a constant, a
            :class:`~jetlag.sim.LatencyModel`, or a callable ``(tick) -> ms``.
        rate_hz: Control rate used to convert milliseconds to ticks. Default:
            the backend's ``rate_hz``. A latency model with its own ``rate_hz``
            is converted at that rate.
        inflight: ``"wait"``, ``"supersede"`` or ``"cancel"``; see the module
            docstring.
        max_inflight: Most requests pending at once under ``"supersede"``
            (default 2).
        servers: ``None`` for concurrent computation of pending requests, or the
            number of requests that can compute at once; the rest queue.
        compute: ``"declared"`` (default) adds the strategy's ``overhead_ms`` to
            every request's latency. ``"measured"`` also adds the measured
            wall-clock time of each ``backend.predict`` call, for timing a method
            on your own hardware; results then depend on the machine and are not
            reproducible.
        clock: Time source for ``compute="measured"``, in seconds.
    """

    def __init__(
        self,
        backend: Backend,
        strategy: Strategy,
        latency: Latency = 0,
        space: ActionSpace | None = None,
        warm_start: bool = True,
        initial_action: np.ndarray | None = None,
        *,
        latency_ms: LatencyMs | None = None,
        rate_hz: float | None = None,
        inflight: str = "wait",
        max_inflight: int | None = None,
        servers: int | None = None,
        compute: str = "declared",
        clock: Callable[[], float] = time.perf_counter,
    ):
        self.backend = backend
        self.strategy = strategy
        self.space = space if space is not None else EuclideanSpace()
        self.warm_start = bool(warm_start)
        self.initial_action = (
            None if initial_action is None else np.asarray(initial_action, dtype=float)
        )
        self.rate_hz = float(rate_hz if rate_hz is not None
                             else getattr(backend, "rate_hz", 30.0))

        if latency_ms is not None and not (isinstance(latency, int) and latency == 0):
            raise ValueError("give latency_ms or latency (deprecated ticks), not both")
        self._ticks: Latency | None = None
        self._ms: LatencyMs | None = None
        if latency_ms is not None:
            self._ms = latency_ms
        elif isinstance(latency, LatencyModel):
            self._ms = latency
        else:
            if callable(latency) or latency != 0:
                warnings.warn(
                    "Executor(latency=<ticks>) is deprecated and will be removed in 0.5.0; "
                    "pass latency_ms (milliseconds) instead", DeprecationWarning, stacklevel=2)
            self._ticks = latency
        if isinstance(self._ms, int | float) and self._ms < 0:
            raise ValueError(f"latency_ms must be >= 0, got {self._ms}")

        if inflight not in INFLIGHT_POLICIES:
            raise ValueError(f"inflight must be one of {INFLIGHT_POLICIES}, got {inflight!r}")
        self.inflight = inflight
        self.max_inflight = int(max_inflight) if max_inflight is not None else (
            2 if inflight == "supersede" else 1)
        if self.max_inflight < 1:
            raise ValueError("max_inflight must be >= 1")
        if servers is not None and servers < 1:
            raise ValueError("servers must be >= 1 or None")
        self.servers = servers
        if compute not in ("declared", "measured"):
            raise ValueError("compute must be 'declared' or 'measured'")
        self.compute = compute
        self.clock = clock
        self._init_episode()

    @property
    def latency(self):
        """The latency as given: milliseconds (or a model) or, deprecated, ticks."""
        return self._ms if self._ms is not None else self._ticks

    def _init_episode(self) -> None:
        self.log = ExecutionLog(rate_hz=self.rate_hz)
        self._live: list[Chunk] = []
        self._pending: list[Chunk] = []
        self._next_cid = 0
        self._last_action: np.ndarray | None = None
        self._last_source: int | None = None
        self._last_request_tick: int | None = None
        self._started = False
        self._newest_arrived: int | None = None
        self._server_free = [0] * (self.servers or 0)

    def reset(self) -> None:
        """Start a fresh episode. Also resets the backend and the strategy."""
        self.backend.reset()
        self.strategy.reset()
        self._init_episode()

    # -- latency

    def _to_ticks(self, ms: float, model: object = None) -> int:
        rate = getattr(model, "rate_hz", None) or self.rate_hz
        return int(round(ms * rate / 1000.0))

    def _latency_ticks(self, t: int, measured_ms: float) -> tuple[int, float]:
        """(ticks, ms) for the request issued at ``t``, overhead included."""
        overhead = float(getattr(self.strategy, "overhead_ms", 0.0) or 0.0)
        if self.compute == "measured":
            overhead += measured_ms
        if self._ticks is not None:  # deprecated tick path
            d = self._ticks(t) if callable(self._ticks) else self._ticks
            if d < 0:
                raise ValueError(f"latency must be >= 0, got {d}")
            ticks = int(d) + (self._to_ticks(overhead) if overhead else 0)
            return ticks, ticks * 1000.0 / self.rate_hz
        spec = self._ms
        if isinstance(spec, LatencyModel):
            ms = spec.draw_ms(t)
        elif callable(spec):
            ms = float(spec(t))
        else:
            ms = float(spec or 0.0)
        if ms < 0:
            raise ValueError(f"latency must be >= 0, got {ms} ms")
        ms += overhead
        return self._to_ticks(ms, spec), ms

    # -- the loop

    def _deliver(self, t: int) -> None:
        arrived = sorted((c for c in self._pending if c.t_arrive <= t),
                         key=lambda c: (c.t_obs, c.cid), reverse=True)
        self._pending = [c for c in self._pending if c.t_arrive > t]
        for chunk in arrived:  # newest observation first
            # Only the overlapping policies drop late chunks. Under "wait" a strategy
            # that overlaps requests anyway keeps every chunk, as before 0.3.0.
            if (self.inflight != "wait" and self._newest_arrived is not None
                    and chunk.t_obs < self._newest_arrived):
                chunk.meta["dropped_at"] = t
                self.log.dropped.append(chunk)
                continue
            self._newest_arrived = chunk.t_obs
            self._live.append(chunk)

    def step(self, obs: Observation) -> np.ndarray:
        """Advance one control tick and return the action to execute now."""
        t = obs.tick
        # Every tick, not only on requests: history-conditioned policies need it.
        self.backend.observe(obs)

        # 1. Deliver chunks whose inference time has elapsed.
        self._deliver(t)

        # 2. Forget chunks that have run past their horizon.
        self._live = [c for c in self._live if c.covers(t)]
        self._live.sort(key=lambda c: (c.t_obs, c.cid))

        # 3. Decide whether to ask for a new chunk.
        ctx = self._context(t)
        requested = self.strategy.should_request(ctx)
        if requested:
            self._request(obs)
            # A warm start or zero latency means it is usable on this very tick.
            self._deliver(t)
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
        if self.inflight == "cancel":
            overlap = True
        elif self.inflight == "supersede":
            overlap = len(self._pending) < self.max_inflight
        else:
            overlap = False
        return ExecutorContext(
            t=t,
            chunks=list(self._live),
            last_action=self._last_action,
            space=self.space,
            pending=len(self._pending),
            horizon=int(getattr(self.backend, "horizon", 0)),
            ticks_since_request=since,
            may_overlap=overlap,
        )

    def _request(self, obs: Observation) -> Chunk:
        """Call the backend and queue the result for delivery after the latency."""
        t = obs.tick
        if self.inflight == "cancel" and self._pending:
            for chunk in self._pending:
                chunk.meta["cancelled_at"] = t
            self.log.cancelled.extend(self._pending)
            self._pending = []
            self._server_free = [min(f, t) for f in self._server_free]

        t0 = self.clock()
        actions = self.backend.predict(obs)
        measured_ms = (self.clock() - t0) * 1000.0

        warm = self.warm_start and not self._started
        if warm:
            d, ms = 0, 0.0
        else:
            d, ms = self._latency_ticks(t, measured_ms)
        self._started = True

        start = t
        if self._server_free:
            slot = int(np.argmin(self._server_free))
            start = max(t, self._server_free[slot])
            self._server_free[slot] = start + d
        chunk = Chunk(
            actions=np.asarray(actions, dtype=float),
            t_obs=t,
            t_arrive=start + d,
            cid=self._next_cid,
            meta={"latency_ticks": d, "latency_ms": ms, "queued_ticks": start - t,
                  "warm": warm},
        )
        self._next_cid += 1
        self._last_request_tick = t
        self._pending.append(chunk)
        self.log.chunks.append(chunk)
        return chunk
