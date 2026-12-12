"""The four chunk-stitching strategies.

Each strategy answers the two questions the library exists for: *when do I ask
for a new chunk*, and *what do I execute when the new one disagrees with the old
one*. They differ only in those answers, so the benchmark compares them fairly.

A note on latency that applies to all of them. A chunk computed from the
observation at tick ``t`` describes ticks ``t, t+1, ...``. If it arrives at
``t + d`` then its first ``d`` entries are for ticks that have already been
executed. Reading such a chunk from index 0 on arrival replays the past and is
the single most common bug in closed-loop chunk execution. Here it cannot
happen: every strategy indexes chunks by absolute tick via :meth:`Chunk.at`, so
alignment is structural rather than something each strategy remembers to do.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from ..types import Chunk
from .core import ExecutorContext

__all__ = [
    "Strategy",
    "OpenLoop",
    "RecedingHorizon",
    "TemporalEnsemble",
    "LatencyAwareBlend",
    "LeRobotAlignedMerge",
]


class Strategy(ABC):
    """When to re-query, and how to combine the chunks that are in hand."""

    name: str = "strategy"

    overhead_ms: float = 0.0
    """Compute this strategy adds to every request, in milliseconds, beyond the
    policy's own inference: extra samples, guidance steps, a search over
    candidates. The executor adds it to each request's latency, so a method that
    costs more time is measured with that time. Every built-in strategy is 0."""

    def reset(self) -> None:
        """Clear per-episode state. Default: nothing to do."""

    @abstractmethod
    def should_request(self, ctx: ExecutorContext) -> bool:
        """Whether to ask the backend for a new chunk on this tick."""

    @abstractmethod
    def select(self, ctx: ExecutorContext) -> tuple[np.ndarray, int]:
        """Return the action for tick ``ctx.t`` and the ``cid`` it came from.

        ``ctx.chunks`` is guaranteed non-empty and sorted oldest first.
        """

    @staticmethod
    def _newest(chunks: list[Chunk]) -> Chunk:
        """The most recently computed chunk, by observation tick then id."""
        return max(chunks, key=lambda c: (c.t_obs, c.cid))

    def __repr__(self) -> str:
        return f"{type(self).__name__}()"


class OpenLoop(Strategy):
    """Run a chunk to its end, then ask for the next one.

    The baseline, and the behaviour you get by default from most chunk policies.
    It touches the backend as little as possible, but it is blind: nothing that
    happens during the 1.3 seconds of a chunk can change what it does. Under
    latency it also *stalls*, holding the last action while it waits, because by
    construction it has nothing queued when the chunk runs out.
    """

    name = "open_loop"

    def should_request(self, ctx: ExecutorContext) -> bool:
        # Always waits for the pending request, whatever the executor's in-flight
        # policy: running a chunk to its end and then asking is what open loop is.
        if ctx.pending:
            return False
        if not ctx.chunks:
            return True
        # Ask once the chunk in hand no longer reaches the next tick.
        return not any(c.covers(ctx.t + 1) for c in ctx.chunks)

    def select(self, ctx: ExecutorContext) -> tuple[np.ndarray, int]:
        chunk = self._newest(ctx.chunks)
        return chunk.at(ctx.t), chunk.cid


class RecedingHorizon(Strategy):
    """Re-query every ``k`` ticks and execute the newest chunk; switch hard.

    The standard fix for open-loop blindness: throw away most of each chunk and
    replan often. It reacts to the world within ``k`` ticks instead of ``H``,
    at ``H/k`` times the inference cost. What it does not fix is the seam — at
    every switch the executed action jumps from the old plan to the new one,
    and that discontinuity is what the next two strategies attack.

    Args:
        k: Ticks between requests. Smaller is more reactive and more expensive.
        request_delay: Extra ticks to wait once a request is due, before
            sending it. An int is a fixed wait; a ``(low, high)`` pair draws a
            uniform integer wait per request, inclusive. The default 0 is the
            plain strategy. A random wait makes the timing of chunk arrivals
            irregular without making any chunk fresher. On ACT/ALOHA a 5-tick
            wait recovers most of receding horizon's loss at 400-600 ms
            (``docs/benchmarks.md``).
        seed: Seeds the random wait, so an episode is reproducible.
    """

    name = "receding_horizon"

    def __init__(
        self,
        k: int = 8,
        request_delay: int | tuple[int, int] = 0,
        seed: int | None = None,
    ):
        if k < 1:
            raise ValueError("k must be >= 1")
        self.k = int(k)
        if isinstance(request_delay, int):
            low = high = request_delay
        else:
            low, high = (int(v) for v in request_delay)
        if not 0 <= low <= high:
            raise ValueError("request_delay must be >= 0, and low <= high")
        self.request_delay = (low, high)
        self.seed = seed
        self._rng = np.random.default_rng([0 if seed is None else int(seed), 0xDE1A])
        self._due_since: int | None = None
        self._wait = 0

    def reset(self) -> None:
        self._rng = np.random.default_rng([0 if self.seed is None else int(self.seed), 0xDE1A])
        self._due_since = None
        self._wait = self._draw_wait()

    def _draw_wait(self) -> int:
        low, high = self.request_delay
        return low if low == high else int(self._rng.integers(low, high + 1))

    def should_request(self, ctx: ExecutorContext) -> bool:
        if ctx.pending and not ctx.may_overlap:
            return False
        if not ctx.chunks and not ctx.pending:
            return True
        # Due every k ticks since the last request was issued. With requests
        # allowed to overlap this holds even while waiting with no chunk in
        # hand, so a stall does not turn into a request on every tick.
        if ctx.ticks_since_request < self.k:
            return False
        # Due. Wait the drawn extra ticks, counted from the moment it became
        # due, then send. With the default zero wait this is the plain rule.
        if self._due_since is None:
            self._due_since = ctx.t
        if ctx.t - self._due_since >= self._wait:
            self._due_since = None
            self._wait = self._draw_wait()
            return True
        return False

    def select(self, ctx: ExecutorContext) -> tuple[np.ndarray, int]:
        chunk = self._newest(ctx.chunks)
        return chunk.at(ctx.t), chunk.cid

    def __repr__(self) -> str:
        return f"RecedingHorizon(k={self.k})"


class TemporalEnsemble(RecedingHorizon):
    """Average every chunk that covers the current tick.

    The idea is ACT's temporal ensembling, but **this is not ACT's exact rule**,
    and the difference is in the opposite direction from what the name suggests.
    ACT (and LeRobot's ``ACTTemporalEnsembler``, checked in lerobot 0.7.0)
    queries the policy every tick and weights the *oldest* prediction most,
    ``exp(-0.01 * i)`` with ``i = 0`` the oldest, citing evidence that favouring
    new predictions undoes the benefit of chunking. This strategy queries every
    ``k`` ticks and weights the *newest* most. Results labelled "temporal
    ensemble" in this project are for this variant.

    Several chunks predicted the action for tick ``t``, from different vantage
    points. Averaging them smooths the seam away: there is no switch, because
    the newest chunk's influence grows gradually as older ones expire.

    The weighting is exponential in chunk age, ``w = exp(-m * age_rank)``, with
    the newest chunk weighted 1. Positive ``m`` favours fresh predictions.

    **This is the strategy with a failure mode worth knowing.** Averaging
    assumes the chunks are noisy estimates of one intention. When the policy is
    genuinely multi-modal — going left or right around an obstacle, both valid —
    the mean of two chunks is a path through the obstacle. ``guard`` exists for
    that: when the newest chunk disagrees with the ensemble by more than the
    threshold, it is treated as a change of plan and followed alone.

    Args:
        k: Ticks between requests.
        m: Decay rate over chunk age. 0 averages all chunks equally.
        guard: Disagreement distance beyond which averaging is abandoned.
            ``None`` disables the guard: averaging always, as ACT does.
    """

    name = "temporal_ensemble"

    def __init__(
        self,
        k: int = 8,
        m: float = 0.1,
        guard: float | None = None,
        request_delay: int | tuple[int, int] = 0,
        seed: int | None = None,
    ):
        super().__init__(k=k, request_delay=request_delay, seed=seed)
        self.m = float(m)
        self.guard = guard
        self.n_guard_trips = 0

    def reset(self) -> None:
        super().reset()
        self.n_guard_trips = 0

    def select(self, ctx: ExecutorContext) -> tuple[np.ndarray, int]:
        chunks = sorted(ctx.chunks, key=lambda c: (c.t_obs, c.cid), reverse=True)
        newest = chunks[0]
        if len(chunks) == 1:
            return newest.at(ctx.t), newest.cid

        actions = np.stack([c.at(ctx.t) for c in chunks])
        weights = np.exp(-self.m * np.arange(len(chunks), dtype=float))
        blended = ctx.space.mean(actions, weights)

        if self.guard is not None:
            if ctx.space.distance(newest.at(ctx.t), blended) > self.guard:
                self.n_guard_trips += 1
                return newest.at(ctx.t), newest.cid
        return blended, newest.cid

    def __repr__(self) -> str:
        return f"TemporalEnsemble(k={self.k}, m={self.m}, guard={self.guard})"


class LatencyAwareBlend(RecedingHorizon):
    """Honour what has already been committed, then crossfade into the new plan.

    The idea behind real-time chunking, done on the client side. While a request
    is in flight the robot keeps executing the old chunk, so those ticks are
    *committed* — they have physically happened. A new chunk that disagrees with
    them cannot be adopted instantly without a jerk. So on arrival the executor
    crossfades from old to new over ``window`` ticks:

        ``a = (1 - w) * old + w * new``,  ``w`` going 0 to 1 across the window.

    This keeps the trajectory continuous without averaging whole plans together,
    so it is better behaved than ensembling when the policy is multi-modal: the
    blend is short and local rather than permanent.

    What it is *not* is true real-time chunking. Proper RTC constrains the
    committed prefix inside the denoising process, so the model itself produces
    a chunk that begins where the robot actually is. That needs access to the
    sampler, which a black-box API does not give. This is the approximation
    available from outside, and the benchmark is partly about how much is lost.

    Three details decide whether this helps or hurts, and all three were found
    by measurement rather than by reasoning:

    * **The fade is applied to a plan buffer, not to the previous chunk.** The
      strategy keeps the trajectory it is actually committed to, and each new
      chunk is faded *into that buffer*. Fading from the raw previous chunk
      instead breaks as soon as one fade is still running when the next chunk
      lands — which happens whenever ``window > k`` — because the robot is then
      midway between two plans while the strategy believes it is on one of
      them. Fading buffer-to-chunk makes overlapping fades compose correctly.
    * **The source is pinned when the fade starts.** Recomputing "the second
      newest chunk" every tick lets the source change mid-fade, injecting a
      fresh discontinuity into the very manoeuvre meant to remove one.
    * **The window is clamped to the overlap that remains.** The buffer ends at
      the old chunk's horizon. With ``H=16``, ``k=8`` and 5 ticks of latency, a
      new chunk arrives with only 3 ticks of overlap left, so a 6-tick fade
      cannot finish: the leftover jump lands wherever the buffer runs out,
      which is worse than a clean switch. The fade is compressed to fit, and
      falls back to a hard switch when no overlap remains at all.

    Args:
        k: Ticks between requests.
        window: Maximum crossfade length in ticks, shortened when the overlap
            is smaller. 0 reduces to a hard switch; too long and the robot
            keeps following a stale plan.
        ease: If true, use a smoothstep crossfade (zero slope at both ends)
            instead of a linear one, which removes the acceleration step at the
            start and end of the blend.
    """

    name = "latency_aware_blend"

    def __init__(
        self,
        k: int = 8,
        window: int = 6,
        ease: bool = True,
        request_delay: int | tuple[int, int] = 0,
        seed: int | None = None,
    ):
        super().__init__(k=k, request_delay=request_delay, seed=seed)
        if window < 0:
            raise ValueError("window must be >= 0")
        self.window = int(window)
        self.ease = bool(ease)
        self._active: int | None = None
        self._plan: Chunk | None = None
        self.n_truncated = 0
        """Fades that had to be compressed because the overlap was too short."""
        self.n_hard = 0
        """Takeovers with no overlap left to fade over: unavoidable hard switches."""

    def reset(self) -> None:
        super().reset()
        self._active = None
        self._plan = None
        self.n_truncated = 0
        self.n_hard = 0

    def _weight(self, elapsed: int, span: int | None = None) -> float:
        span = self.window if span is None else span
        if span <= 0:
            return 1.0
        w = min(1.0, (elapsed + 1) / (span + 1))
        return w * w * (3.0 - 2.0 * w) if self.ease else w

    def _merge(self, plan: Chunk, new: Chunk, t: int, space) -> Chunk:
        """Fade ``plan`` into ``new`` over the window, starting at tick ``t``.

        The result spans the new chunk and is what the robot is now committed
        to, so the next fade starts from the blended trajectory rather than
        from either chunk alone.
        """
        remaining = plan.t_end - 1 - t
        span = min(self.window, remaining)
        if remaining < self.window:
            self.n_truncated += 1
        if span <= 0:
            self.n_hard += 1
            return new

        merged = new.actions.copy()
        for i in range(new.horizon):
            tick = new.t_obs + i
            if tick < t or not plan.covers(tick):
                continue
            w = self._weight(tick - t, span)
            if w >= 1.0:
                break  # the fade is over; the rest of the new chunk stands
            merged[i] = space.blend(plan.at(tick), new.actions[i], w)
        return Chunk(
            actions=merged,
            t_obs=new.t_obs,
            t_arrive=new.t_arrive,
            cid=new.cid,
            meta=new.meta,
        )

    def select(self, ctx: ExecutorContext) -> tuple[np.ndarray, int]:
        t = ctx.t
        newest = self._newest(ctx.chunks)

        if self._active != newest.cid:  # a new plan has taken over
            if self._plan is not None and self._plan.covers(t):
                self._plan = self._merge(self._plan, newest, t, ctx.space)
            else:
                self._plan = newest
            self._active = newest.cid

        plan = self._plan if (self._plan is not None and self._plan.covers(t)) else newest
        return plan.at(t), newest.cid

    def __repr__(self) -> str:
        return f"LatencyAwareBlend(k={self.k}, window={self.window})"


class LeRobotAlignedMerge(RecedingHorizon):
    """LeRobot 0.7.0's ``chunk_merge="aligned"`` rule, ported to run in this harness.

    So that LeRobot's own settings can be measured under controlled latency.
    Ported from ``lerobot/inference/execution.py`` (``_accept_aligned``) in the
    0.7.0 wheel; it is a re-implementation of the rule, not their code, and it
    reproduces the merge only:

    * **Alignment.** The new chunk is trimmed by the actions executed since its
      observation, so its first usable action is the one for now. (This
      harness already does that for every strategy, via ``t_obs``.)
    * **Blend.** For the first ``blend_steps`` ticks of overlap with the
      committed queue, the new action is ``(1 - w) * queued + w * new`` on the
      chosen components, with a **constant** ``w = blend_weight``. After that,
      the new chunk alone. The result replaces the queue.

    What it does not reproduce is LeRobot's scheduling: LeRobot refills when the
    queue's remaining playback drops below ``refill_seconds``; here every
    strategy requests every ``k`` ticks, so that the merge rule is the only
    thing that differs between strategies. Also omitted: freshness limits and
    same-context checks, which never trigger in a simulated rollout.

    LeRobot's defaults for plain chunks are ``aligned`` with ``blend_steps=0``:
    a time-aligned hard switch, i.e. :class:`RecedingHorizon`. That equivalence
    is tested.

    Args:
        k: Ticks between requests.
        blend_steps: Ticks of overlap to blend over. 0 is a hard switch.
        blend_weight: Weight of the *incoming* chunk while blending, in (0, 1].
        components: Action indices to blend; ``None`` blends all of them.
            LeRobot requires an explicit list.
    """

    name = "lerobot_aligned"

    def __init__(
        self,
        k: int = 8,
        blend_steps: int = 0,
        blend_weight: float = 0.5,
        components: list[int] | None = None,
        request_delay: int | tuple[int, int] = 0,
        seed: int | None = None,
    ):
        super().__init__(k=k, request_delay=request_delay, seed=seed)
        if blend_steps < 0:
            raise ValueError("blend_steps must be >= 0")
        if not 0 < blend_weight <= 1:
            raise ValueError("blend_weight must be in (0, 1]")
        self.blend_steps = int(blend_steps)
        self.blend_weight = float(blend_weight)
        self.components = None if components is None else list(components)
        self._active: int | None = None
        self._plan: Chunk | None = None

    def reset(self) -> None:
        super().reset()
        self._active = None
        self._plan = None

    def _accept(self, plan: Chunk, new: Chunk, t: int) -> Chunk:
        if self.blend_steps == 0 or self.blend_weight >= 1:
            return new
        merged = new.actions.copy()
        cols = slice(None) if self.components is None else self.components
        w = self.blend_weight
        for j in range(self.blend_steps):
            tick = t + j
            i = tick - new.t_obs
            if i >= new.horizon or not plan.covers(tick):
                break  # overlap with the queued plan has run out
            merged[i, cols] = (1 - w) * plan.at(tick)[cols] + w * new.actions[i, cols]
        return Chunk(actions=merged, t_obs=new.t_obs, t_arrive=new.t_arrive, cid=new.cid,
                     meta=new.meta)

    def select(self, ctx: ExecutorContext) -> tuple[np.ndarray, int]:
        t = ctx.t
        newest = self._newest(ctx.chunks)
        if self._active != newest.cid:
            if self._plan is not None and self._plan.covers(t):
                self._plan = self._accept(self._plan, newest, t)
            else:
                self._plan = newest
            self._active = newest.cid
        plan = self._plan if (self._plan is not None and self._plan.covers(t)) else newest
        return plan.at(t), newest.cid

    def __repr__(self) -> str:
        return (f"LeRobotAlignedMerge(k={self.k}, blend_steps={self.blend_steps}, "
                f"blend_weight={self.blend_weight})")
