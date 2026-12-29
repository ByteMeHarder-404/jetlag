"""Latency models: how long each inference request takes, in milliseconds.

Pass a model to :class:`~jetlag.Executor` as ``latency_ms``. The executor calls
:meth:`LatencyModel.draw_ms` once per request and converts the result to
control ticks at its control rate.

Real inference does not take a fixed time. GPU contention, batching and the
network all add variation, and a strategy tuned for the mean can fail on the
tail: a request that takes three times the mean outlives a chunk that would
have covered the mean comfortably, and the robot stalls. Real latency is also
*correlated*: a busy GPU or a bad network minute makes several requests in a
row slow. Independent draws cannot represent that, so three of the models here
keep it:

* :class:`LognormalLatency` - independent draws, a mean and a spread.
* :class:`AR1Lognormal` - the same marginal distribution, with slow requests
  clustered (autoregressive log-latency).
* :class:`TwoStateLatency` - a normal regime and a slow one, switching at
  random: occasional slow spells.
* :class:`TraceLatency` - replay of latencies measured on a real system, in
  order, resampled independently, or resampled in blocks.

**Paired across strategies.** Every model is seeded from the episode seed and
the *n*-th request of an episode gets the *n*-th value, whatever the strategy.
Two strategies run on the same seed therefore face the same sequence of delays,
so the difference between them is not partly luck of the draw. (The sequences
are paired by request number, not by tick: strategies request at different
ticks, and that difference is the thing being measured.)
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod

import numpy as np

__all__ = [
    "LatencyModel",
    "LognormalLatency",
    "AR1Lognormal",
    "TwoStateLatency",
    "TraceLatency",
    "load_trace",
    "parse_model",
]


def _lognormal_params(mean_ms: float, cv: float) -> tuple[float, float]:
    """(mu, sigma) of the log, for a lognormal with this mean and std / mean."""
    sigma2 = math.log1p(cv**2)
    mu = math.log(mean_ms) - sigma2 / 2 if mean_ms > 0 else 0.0
    return mu, math.sqrt(sigma2)


class LatencyModel(ABC):
    """Per-request inference latency, in milliseconds.

    Subclasses implement :meth:`_draw`. Every draw is kept in ``drawn_ms``, so
    a run can report the latency it actually experienced.

    ``rate_hz`` is optional. When set, calling the model as ``model(tick)``
    returns whole control ticks at that rate (the interface before 0.3.0), and
    the executor converts at that rate too. When unset, the executor converts
    at its own control rate.
    """

    rate_hz: float | None = None

    def __init__(self) -> None:
        self.drawn_ms: list[float] = []

    @abstractmethod
    def _draw(self, tick: int) -> float:
        """The next request's latency in ms."""

    def draw_ms(self, tick: int) -> float:
        """Latency of the request issued at ``tick``, in milliseconds."""
        ms = float(self._draw(tick))
        if ms < 0 or not math.isfinite(ms):
            raise ValueError(f"{self!r} produced latency {ms}")
        self.drawn_ms.append(ms)
        return ms

    def __call__(self, tick: int) -> int:
        """Latency in ticks at ``rate_hz`` (needs ``rate_hz``)."""
        if self.rate_hz is None:
            raise ValueError(f"{type(self).__name__} has no rate_hz; pass it to the "
                             "Executor as latency_ms instead")
        return int(round(self.draw_ms(tick) * self.rate_hz / 1000.0))

    @property
    def realized_mean_ms(self) -> float:
        """Mean of the delays actually drawn this episode."""
        return float(np.mean(self.drawn_ms)) if self.drawn_ms else float("nan")

    def describe(self) -> str:
        """Short label for results files."""
        return repr(self)


class LognormalLatency(LatencyModel):
    """Independent lognormal latency with a given mean and spread.

    Lognormal because latency is positive and right-skewed: most requests land
    near the typical time and a few take much longer, which is the shape
    measured for most inference services.

    Args:
        mean_ms: Mean latency in milliseconds.
        cv: Coefficient of variation, standard deviation over mean. 0 gives a
            constant latency; 1 gives a heavy right tail (the 99th percentile is
            about 4.5x the mean).
        rate_hz: Optional control rate; see :class:`LatencyModel`.
        seed: Episode seed.
    """

    def __init__(self, mean_ms: float, cv: float, rate_hz: float | None = None,
                 seed: int = 0):
        super().__init__()
        if mean_ms < 0 or cv < 0:
            raise ValueError("mean_ms and cv must be >= 0")
        self.mean_ms = float(mean_ms)
        self.cv = float(cv)
        self.rate_hz = None if rate_hz is None else float(rate_hz)
        self.seed = int(seed)
        self._mu, self._sigma = _lognormal_params(self.mean_ms, self.cv)
        # A fixed salt keeps this stream independent of any other generator an
        # experiment might seed from the same episode seed.
        self._rng = np.random.default_rng([self.seed, 0x1A7E])

    def _draw(self, tick: int) -> float:
        if self.mean_ms == 0:
            return 0.0
        if self.cv == 0:
            return self.mean_ms
        return float(self._rng.lognormal(self._mu, self._sigma))

    def __repr__(self) -> str:
        return f"LognormalLatency(mean_ms={self.mean_ms:g}, cv={self.cv:g}, seed={self.seed})"

    def describe(self) -> str:
        return f"lognormal(mean={self.mean_ms:g},cv={self.cv:g})"


class AR1Lognormal(LatencyModel):
    """Lognormal latency whose slow requests come in runs.

    The log-latency follows a stationary AR(1) process with lag-one correlation
    ``rho``, scaled so that every request's latency, taken alone, has exactly
    the lognormal distribution of :class:`LognormalLatency` with the same mean
    and ``cv``. Only the ordering differs: with ``rho = 0.9`` a slow request is
    usually followed by another slow one. ``rho = 0`` is independent draws.

    Args:
        mean_ms: Mean latency in milliseconds.
        cv: Standard deviation over mean of a single request's latency.
        rho: Correlation between consecutive requests' log-latencies, in [0, 1).
        rate_hz: Optional control rate; see :class:`LatencyModel`.
        seed: Episode seed.
    """

    def __init__(self, mean_ms: float, cv: float, rho: float, rate_hz: float | None = None,
                 seed: int = 0):
        super().__init__()
        if mean_ms < 0 or cv < 0:
            raise ValueError("mean_ms and cv must be >= 0")
        if not 0 <= rho < 1:
            raise ValueError("rho must be in [0, 1)")
        self.mean_ms, self.cv, self.rho = float(mean_ms), float(cv), float(rho)
        self.rate_hz = None if rate_hz is None else float(rate_hz)
        self.seed = int(seed)
        self._mu, self._sigma = _lognormal_params(self.mean_ms, self.cv)
        self._rng = np.random.default_rng([self.seed, 0xA121])
        self._z: float | None = None

    def _draw(self, tick: int) -> float:
        if self.mean_ms == 0:
            return 0.0
        e = float(self._rng.standard_normal())
        # The first draw comes from the stationary distribution, so the process
        # does not need a burn-in and the marginal is exact from request one.
        self._z = e if self._z is None else self.rho * self._z + math.sqrt(1 - self.rho**2) * e
        return math.exp(self._mu + self._sigma * self._z)

    def __repr__(self) -> str:
        return (f"AR1Lognormal(mean_ms={self.mean_ms:g}, cv={self.cv:g}, rho={self.rho:g}, "
                f"seed={self.seed})")

    def describe(self) -> str:
        return f"ar1(mean={self.mean_ms:g},cv={self.cv:g},rho={self.rho:g})"


class TwoStateLatency(LatencyModel):
    """A normal regime and a slow one, switching at random between requests.

    Models the occasional slow spell - a busy shared GPU, garbage collection, a
    congested network - that the mean and spread of a single distribution hide.
    After each request the regime switches from normal to slow with
    probability ``p_slow`` and from slow back to normal with probability
    ``p_recover``, so slow spells last ``1 / p_recover`` requests on average and
    a fraction ``p_slow / (p_slow + p_recover)`` of requests are slow. The first
    request's regime is drawn from that long-run fraction.

    Args:
        normal_ms: Mean latency in the normal regime.
        slow_ms: Mean latency in the slow regime.
        p_slow: Per-request probability of entering the slow regime.
        p_recover: Per-request probability of leaving it.
        cv: Lognormal spread within each regime; 0 for exactly the two values.
        rate_hz: Optional control rate; see :class:`LatencyModel`.
        seed: Episode seed.
    """

    def __init__(self, normal_ms: float, slow_ms: float, p_slow: float = 0.05,
                 p_recover: float = 0.3, cv: float = 0.0, rate_hz: float | None = None,
                 seed: int = 0):
        super().__init__()
        if normal_ms < 0 or slow_ms < 0 or cv < 0:
            raise ValueError("latencies and cv must be >= 0")
        if not (0 < p_slow <= 1 and 0 < p_recover <= 1):
            raise ValueError("p_slow and p_recover must be in (0, 1]")
        self.normal_ms, self.slow_ms = float(normal_ms), float(slow_ms)
        self.p_slow, self.p_recover, self.cv = float(p_slow), float(p_recover), float(cv)
        self.rate_hz = None if rate_hz is None else float(rate_hz)
        self.seed = int(seed)
        self._rng = np.random.default_rng([self.seed, 0x2517])
        self._slow: bool | None = None
        self.states: list[bool] = []
        """Whether each request so far was drawn in the slow regime."""

    @property
    def slow_fraction(self) -> float:
        """Long-run fraction of requests in the slow regime."""
        return self.p_slow / (self.p_slow + self.p_recover)

    def _draw(self, tick: int) -> float:
        if self._slow is None:
            self._slow = bool(self._rng.random() < self.slow_fraction)
        else:
            flip = self.p_recover if self._slow else self.p_slow
            if self._rng.random() < flip:
                self._slow = not self._slow
        self.states.append(self._slow)
        mean = self.slow_ms if self._slow else self.normal_ms
        if mean == 0 or self.cv == 0:
            return mean
        mu, sigma = _lognormal_params(mean, self.cv)
        return float(self._rng.lognormal(mu, sigma))

    def __repr__(self) -> str:
        return (f"TwoStateLatency(normal_ms={self.normal_ms:g}, slow_ms={self.slow_ms:g}, "
                f"p_slow={self.p_slow:g}, p_recover={self.p_recover:g}, cv={self.cv:g}, "
                f"seed={self.seed})")

    def describe(self) -> str:
        return (f"two_state(normal={self.normal_ms:g},slow={self.slow_ms:g},"
                f"p_slow={self.p_slow:g},p_recover={self.p_recover:g},cv={self.cv:g})")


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


class TraceLatency(LatencyModel):
    """Replay latencies measured on a real system.

    The most realistic latency model is the one your own system produced. Measure
    it with ``jetlag measure`` (or log the round-trip time of each request
    yourself) and replay it here.

    Three modes:

    * ``"sequential"`` (default) replays the trace in order, from a start point
      chosen by the episode seed, wrapping at the end. Keeps the trace's
      correlation exactly, but every episode sees a shifted copy of one sequence.
    * ``"block"`` replays runs of ``block`` consecutive samples, each run from a
      random start (a moving-block bootstrap). Keeps correlation over spans up
      to ``block`` requests while giving each episode a different sequence.
    * ``"bootstrap"`` draws each request's latency independently from the
      trace. Same distribution, correlation removed.

    Comparing them tells you whether the slow stretches, rather than the
    distribution alone, are what hurts.
    """

    def __init__(self, samples_ms, rate_hz: float | None = None, seed: int = 0,
                 mode: str = "sequential", block: int = 10):
        super().__init__()
        values = [float(v) for v in samples_ms]
        if not values:
            raise ValueError("an empty trace")
        if any(v < 0 or not math.isfinite(v) for v in values):
            raise ValueError("latencies must be finite and >= 0")
        if mode not in ("sequential", "bootstrap", "block"):
            raise ValueError("mode must be 'sequential', 'block' or 'bootstrap'")
        if block < 1:
            raise ValueError("block must be >= 1")
        self.samples_ms = values
        self.rate_hz = None if rate_hz is None else float(rate_hz)
        self.seed = int(seed)
        self.mode = mode
        self.block = int(block)
        self._rng = np.random.default_rng([self.seed, 0x7ACE])
        self._next = int(self._rng.integers(len(values)))
        self._left = self.block

    def _draw(self, tick: int) -> float:
        n = len(self.samples_ms)
        if self.mode == "bootstrap":
            return self.samples_ms[int(self._rng.integers(n))]
        if self.mode == "block" and self._left == 0:
            self._next = int(self._rng.integers(n))
            self._left = self.block
        ms = self.samples_ms[self._next % n]
        self._next += 1
        self._left -= 1
        return ms

    def __repr__(self) -> str:
        extra = f", block={self.block}" if self.mode == "block" else ""
        return (f"TraceLatency({len(self.samples_ms)} samples, mean "
                f"{np.mean(self.samples_ms):.0f} ms, mode={self.mode!r}{extra}, seed={self.seed})")

    def describe(self) -> str:
        extra = f",block={self.block}" if self.mode == "block" else ""
        return f"trace(n={len(self.samples_ms)},mode={self.mode}{extra})"


def parse_model(spec: str, mean_ms: float | None = None, seed: int = 0,
                rate_hz: float | None = None) -> LatencyModel:
    """Build a latency model from a short text spec, as the command line takes it.

    ``kind:key=value,...``. ``mean`` (or ``normal`` for two-state) defaults to
    ``mean_ms``, so a spec can be applied across a latency grid::

        lognormal:cv=0.5
        ar1:cv=0.5,rho=0.8
        two_state:slow_x=4,p_slow=0.05,p_recover=0.3      # slow = 4 x normal
        two_state:normal=200,slow=900
        trace:path=latencies.csv,mode=block,block=20
        trace:builtin=act-aloha-t4,mode=sequential

    Constant latency needs no model: pass the number of milliseconds instead.
    ``builtin`` names a trace shipped with jetlag (see :mod:`jetlag.traces`);
    ``path`` names a file from ``jetlag measure``.
    """
    kind, _, rest = spec.partition(":")
    kind = kind.strip().lower().replace("-", "_")
    opts: dict[str, str] = {}
    for part in filter(None, (p.strip() for p in rest.split(","))):
        key, sep, value = part.partition("=")
        if not sep:
            raise ValueError(f"latency spec {spec!r}: expected key=value, got {part!r}")
        opts[key.strip()] = value.strip()

    def num(key: str, default: float | None = None) -> float:
        if key in opts:
            return float(opts.pop(key))
        if default is None:
            raise ValueError(f"latency spec {spec!r} needs {key}=")
        return float(default)

    model: LatencyModel
    if kind == "lognormal":
        model = LognormalLatency(num("mean", mean_ms), num("cv"), rate_hz, seed)
    elif kind == "ar1":
        model = AR1Lognormal(num("mean", mean_ms), num("cv"), num("rho"), rate_hz, seed)
    elif kind in ("two_state", "twostate"):
        normal = num("normal", mean_ms)
        slow = num("slow") if "slow" in opts else normal * num("slow_x", 4.0)
        model = TwoStateLatency(normal, slow, num("p_slow", 0.05), num("p_recover", 0.3),
                                num("cv", 0.0), rate_hz, seed)
    elif kind == "trace":
        if "builtin" in opts and "path" in opts:
            raise ValueError(f"latency spec {spec!r}: give path= or builtin=, not both")
        if "builtin" in opts:
            from .traces import load_builtin  # noqa: PLC0415

            samples = load_builtin(opts.pop("builtin"))
        elif "path" in opts:
            samples = load_trace(opts.pop("path"))
        else:
            raise ValueError(f"latency spec {spec!r} needs path= or builtin=")
        model = TraceLatency(samples, rate_hz, seed, mode=opts.pop("mode", "sequential"),
                             block=int(num("block", 10)))
    else:
        raise ValueError(f"unknown latency model {kind!r}; choose lognormal, ar1, two_state "
                         "or trace")
    if opts:
        raise ValueError(f"latency spec {spec!r}: unknown keys {sorted(opts)}")
    return model
