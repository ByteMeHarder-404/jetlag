"""Metrics for how well a trajectory was stitched together.

Four of the five need no notion of task success, which matters here: a backend
can be completely wrong about the task and these still say whether the executor
joined its chunks cleanly. That is what makes it possible to measure something
real with the PokeBot backend, which is not expected to solve a simulated task
at all.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .executor.core import ExecutionLog
from .executor.pose import ActionSpace, EuclideanSpace
from .types import Chunk

__all__ = [
    "boundary_jumps",
    "jerk",
    "chunk_disagreement",
    "tracking_error",
    "summarize",
    "StitchMetrics",
]


def boundary_jumps(
    log: ExecutionLog, space: ActionSpace | None = None, dims: Sequence[int] | None = None
) -> np.ndarray:
    """How far each chunk takeover departs from the motion already underway.

    The direct measure of the seam. The obvious definition — distance between
    the two actions either side of a switch — does not work, because a robot
    that is moving covers ground every tick whether or not anything went wrong.
    On a path stepping 0.05 units per tick, every seam scores at least 0.05 and
    a good strategy is indistinguishable from a bad one.

    So the jump is measured against the straight-line continuation of the
    previous two actions, ``2 * a[i-1] - a[i-2]``: what would come next if
    nothing changed. Constant-velocity motion scores zero, and only genuine
    discontinuity registers. What is left is curvature, which is small for any
    trajectory a robot can actually follow.

    Returns one value per switch (excluding any in the first two ticks, where
    there is nothing to extrapolate from). An empty array means no chunk ever
    took over mid-episode.

    Note for pose actions: the extrapolated quaternion is not a unit rotation
    and is renormalized before comparison, so the rotational part of this
    metric is an approximation. The positional part is exact.
    """
    space = space or EuclideanSpace()
    actions = log.actions
    if dims is not None:
        actions = actions[:, np.asarray(dims, dtype=int)]
    out = []
    for i, rec in enumerate(log.records):
        if rec.switched and i >= 2:
            continuation = 2.0 * actions[i - 1] - actions[i - 2]
            out.append(space.distance(actions[i], continuation))
    return np.array(out, dtype=float)


def jerk(actions: np.ndarray, rate_hz: float = 30.0, dims: Sequence[int] | None = None) -> float:
    """Root-mean-square third time-derivative of the executed trajectory.

    Smoothness of the whole episode rather than of the seams specifically. A
    discontinuity anywhere raises it, which makes it the right summary number:
    a strategy cannot win by hiding a jump between two chunk boundaries.
    Units are action units per second cubed. Needs at least 4 ticks.

    ``dims`` restricts the measurement to some action columns. This matters
    whenever the action vector mixes quantities of different character: a
    gripper channel that steps from open to closed contributes one enormous
    third difference, which buries every difference in how the *arm* moved.
    Measuring the position columns answers the question actually being asked.
    """
    actions = np.asarray(actions, dtype=float)
    if actions.ndim != 2 or actions.shape[0] < 4:
        return float("nan")
    if dims is not None:
        actions = actions[:, np.asarray(dims, dtype=int)]
    d3 = np.diff(actions, n=3, axis=0) * (rate_hz**3)
    return float(np.sqrt((d3**2).sum(axis=1).mean()))


def chunk_disagreement(
    chunks: list[Chunk], space: ActionSpace | None = None, max_lead: int | None = None
) -> np.ndarray:
    """How far consecutive chunks diverge, as a function of how far ahead you look.

    For each consecutive pair, the distance between their predictions for the
    same ticks, indexed by lead time within the *newer* chunk. Returns a
    ``(max_lead,)`` array of means, with NaN where no pair contributed.

    This is a property of the policy, not of the strategy, and it is the number
    that says how much of a chunk is worth trusting: where the curve turns up
    is where the model stops agreeing with its own earlier self. It needs no
    robot and no task, only recorded chunks.
    """
    space = space or EuclideanSpace()
    ordered = sorted(chunks, key=lambda c: (c.t_obs, c.cid))
    horizon = max((c.horizon for c in ordered), default=0)
    max_lead = horizon if max_lead is None else int(max_lead)
    sums = np.zeros(max_lead)
    counts = np.zeros(max_lead, dtype=int)

    for old, new in zip(ordered, ordered[1:], strict=False):
        lo, hi = new.overlap(old)
        for t in range(lo, hi):
            lead = new.lead(t)
            if 0 <= lead < max_lead:
                sums[lead] += space.distance(new.at(t), old.at(t))
                counts[lead] += 1

    out = np.full(max_lead, np.nan)
    np.divide(sums, counts, out=out, where=counts > 0)
    return out


def tracking_error(
    actions: np.ndarray, reference: np.ndarray, space: ActionSpace | None = None
) -> float:
    """Mean distance between the executed trajectory and a known ground truth.

    Only available with the scripted backend, where the intended path is known.
    Its role is to catch strategies that are smooth but wrong: blending too
    hard produces a beautifully low jerk while lagging behind the target.
    """
    space = space or EuclideanSpace()
    actions = np.asarray(actions, dtype=float)
    reference = np.asarray(reference, dtype=float)
    n = min(len(actions), len(reference))
    if n == 0:
        return float("nan")
    return float(np.mean([space.distance(actions[i], reference[i]) for i in range(n)]))


@dataclass
class StitchMetrics:
    """Summary of one episode."""

    n_ticks: int
    n_requests: int
    n_switches: int
    n_stalls: int
    jerk: float
    mean_boundary_jump: float
    max_boundary_jump: float
    tracking_error: float | None = None
    n_wasted: int = 0
    """Requests cancelled or dropped on arrival: compute that never moved the robot."""
    mean_action_age_ms: float = float("nan")
    """How old the executed plan is: mean over ticks of the time since the
    observation the acting chunk was computed from. Latency plus how far into
    a chunk the robot runs before replacing it."""
    effective_latency_ms: float = float("nan")
    """Mean time from observation to arrival over requests that arrived,
    including queueing and charged compute; the warm-start request excluded."""

    def as_dict(self) -> dict[str, float | int | None]:
        return self.__dict__.copy()


def summarize(
    log: ExecutionLog,
    space: ActionSpace | None = None,
    reference: np.ndarray | None = None,
    dims: Sequence[int] | None = None,
) -> StitchMetrics:
    """Collapse one episode's log into the numbers the benchmark plots.

    ``dims`` restricts the smoothness metrics to some action columns; see
    :func:`jerk` for why that is sometimes necessary.
    """
    space = space or EuclideanSpace()
    jumps = boundary_jumps(log, space, dims=dims)
    tick_ms = 1000.0 / log.rate_hz
    t_obs = {c.cid: c.t_obs for c in log.chunks}
    ages = [r.t - t_obs[r.source] for r in log.records
            if r.source is not None and r.source in t_obs]
    wasted = {c.cid for c in log.cancelled}
    waits = [c.t_arrive - c.t_obs for c in log.chunks
             if c.cid not in wasted and not c.meta.get("warm")]
    return StitchMetrics(
        n_ticks=len(log.records),
        n_requests=log.n_requests,
        n_switches=len(log.switch_ticks),
        n_stalls=len(log.stall_ticks),
        jerk=jerk(log.actions, log.rate_hz, dims=dims),
        mean_boundary_jump=float(jumps.mean()) if jumps.size else 0.0,
        max_boundary_jump=float(jumps.max()) if jumps.size else 0.0,
        tracking_error=(
            None if reference is None else tracking_error(log.actions, reference, space)
        ),
        n_wasted=log.n_wasted,
        mean_action_age_ms=float(np.mean(ages)) * tick_ms if ages else float("nan"),
        effective_latency_ms=float(np.mean(waits)) * tick_ms if waits else float("nan"),
    )
