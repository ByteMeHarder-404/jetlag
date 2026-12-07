"""Latency models: how long each inference request takes, in ticks.

The executor accepts ``latency`` as a constant or as a callable ``(tick) ->
ticks``, called once per request. These are such callables.

Real inference does not take a fixed time. GPU contention, batching and the
network all add variation, and a strategy tuned for the mean can fail on the
tail: a request that takes three times the mean outlives a chunk that would
have covered the mean comfortably, and the robot stalls.
"""

from __future__ import annotations

import math

import numpy as np

__all__ = ["LognormalLatency", "TraceLatency", "load_trace"]


class LognormalLatency:
    """Per-request latency drawn from a lognormal with a given mean and spread.

    Lognormal because latency is positive and right-skewed: most requests land
    near the typical time and a few take much longer, which is the shape
    measured for most inference services.

    **Paired across strategies.** The generator is seeded from the episode seed
    and the *n*-th request of an episode gets the *n*-th draw. Two strategies
    run on the same seed therefore face the same sequence of delays, so the
    difference between them is not partly luck of the draw. (The sequences are
    paired by request number, not by tick: strategies request at different
    ticks, and that difference is the thing being measured.)

    Args:
        mean_ms: Mean latency in milliseconds.
        cv: Coefficient of variation, standard deviation over mean. 0 gives a
            constant latency; 1 gives a heavy right tail (the 99th percentile is
            about 4.5x the mean).
        rate_hz: Control rate, to convert milliseconds to ticks.
        seed: Episode seed.
    """

    def __init__(self, mean_ms: float, cv: float, rate_hz: float, seed: int):
        if mean_ms < 0 or cv < 0:
            raise ValueError("mean_ms and cv must be >= 0")
        self.mean_ms = float(mean_ms)
        self.cv = float(cv)
        self.rate_hz = float(rate_hz)
        self.seed = int(seed)
        sigma2 = math.log1p(self.cv**2)
        self._sigma = math.sqrt(sigma2)
        self._mu = math.log(self.mean_ms) - sigma2 / 2 if self.mean_ms > 0 else 0.0
        # A fixed salt keeps this stream independent of any other generator an
        # experiment might seed from the same episode seed.
        self._rng = np.random.default_rng([self.seed, 0x1A7E])
        self.drawn_ms: list[float] = []

    def __call__(self, tick: int) -> int:
        if self.mean_ms == 0:
            ms = 0.0
        elif self.cv == 0:
            ms = self.mean_ms
        else:
            ms = float(self._rng.lognormal(self._mu, self._sigma))
        self.drawn_ms.append(ms)
        return int(round(ms * self.rate_hz / 1000.0))

    @property
    def realized_mean_ms(self) -> float:
        """Mean of the delays actually drawn this episode."""
        return float(np.mean(self.drawn_ms)) if self.drawn_ms else float("nan")

    def __repr__(self) -> str:
        return f"LognormalLatency(mean_ms={self.mean_ms:g}, cv={self.cv:g}, seed={self.seed})"


def load_trace(path) -> list[float]:
    """Read measured latencies in milliseconds from a file.

    Accepts plain text or CSV with one number per line, or a CSV with a header
    containing ``latency_ms``. Blank lines and ``#`` comments are skipped.
    """
    import csv  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415

    text = Path(path).read_text(encoding="utf-8").splitlines()
    rows = [line for line in text if line.strip() and not line.lstrip().startswith("#")]
    if not rows:
        raise ValueError(f"{path}: no latencies found")
    first = rows[0].split(",")
    if any(not _is_number(cell) for cell in first):
        reader = csv.DictReader(rows)
        if "latency_ms" not in (reader.fieldnames or []):
            raise ValueError(f"{path}: a CSV with a header needs a latency_ms column")
        values = [float(r["latency_ms"]) for r in reader]
    else:
        values = [float(line.split(",")[0]) for line in rows]
    if any(v < 0 or not math.isfinite(v) for v in values):
        raise ValueError(f"{path}: latencies must be finite and >= 0")
    return values


def _is_number(text: str) -> bool:
    try:
        float(text)
        return True
    except ValueError:
        return False


class TraceLatency:
    """Replay latencies measured on a real system.

    The most realistic latency model is the one your own system produced. Log the
    round-trip time of each inference request (LeRobot's latency tracker, a
    server log, a timer around your HTTP call) and replay it here.

    Two modes:

    * ``"sequential"`` (default) replays the trace in order, from a start point
      chosen by the episode seed, wrapping at the end. This keeps the trace's
      *correlation*: a slow stretch (thermal throttling, a busy GPU, a bad
      network minute) stays a stretch, which independent draws cannot model.
    * ``"bootstrap"`` draws each request's latency independently from the
      trace. Same distribution, correlation removed.

    Comparing the two tells you whether the slow stretches, rather than the
    distribution alone, are what hurts.

    Paired across strategies like :class:`LognormalLatency`: the n-th request
    of an episode gets the same value whatever the strategy.
    """

    def __init__(self, samples_ms, rate_hz: float, seed: int, mode: str = "sequential"):
        values = [float(v) for v in samples_ms]
        if not values:
            raise ValueError("an empty trace")
        if any(v < 0 or not math.isfinite(v) for v in values):
            raise ValueError("latencies must be finite and >= 0")
        if mode not in ("sequential", "bootstrap"):
            raise ValueError("mode must be 'sequential' or 'bootstrap'")
        self.samples_ms = values
        self.rate_hz = float(rate_hz)
        self.seed = int(seed)
        self.mode = mode
        self._rng = np.random.default_rng([self.seed, 0x7ACE])
        self._next = int(self._rng.integers(len(values)))
        self.drawn_ms: list[float] = []

    def __call__(self, tick: int) -> int:
        if self.mode == "sequential":
            ms = self.samples_ms[self._next % len(self.samples_ms)]
            self._next += 1
        else:
            ms = self.samples_ms[int(self._rng.integers(len(self.samples_ms)))]
        self.drawn_ms.append(ms)
        return int(round(ms * self.rate_hz / 1000.0))

    @property
    def realized_mean_ms(self) -> float:
        return float(np.mean(self.drawn_ms)) if self.drawn_ms else float("nan")

    def __repr__(self) -> str:
        return (f"TraceLatency({len(self.samples_ms)} samples, mean "
                f"{np.mean(self.samples_ms):.0f} ms, mode={self.mode!r}, seed={self.seed})")
