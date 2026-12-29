"""Measure a policy's inference latency on your own hardware.

    jetlag measure --preset pusht --n 200 --out pusht_trace.csv

times ``backend.predict`` on real observations, prints the distribution, and
writes a trace that the rest of jetlag reads directly::

    jetlag tune --preset pusht --target-trace pusht_trace.csv --trace-mode block
    TraceLatency(load_trace("pusht_trace.csv"), mode="block")

It also fits two parametric models to the trace: a lognormal with the same mean
and coefficient of variation, and an AR(1) lognormal that also keeps the
correlation between consecutive requests. Use the fitted spec to simulate the
same hardware at a different mean latency, for example a larger model.

What is timed is the call itself, from the observation going in to the chunk
coming out as an array, after a warm-up. Network transfer, image encoding on
a robot computer and queueing behind other work are not included: measure
those where they happen and add them, or record a trace on the real system.
"""

from __future__ import annotations

import argparse
import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .presets import PRESETS

__all__ = ["Measurement", "measure", "main"]


@dataclass
class Measurement:
    """Timed ``predict`` calls, in milliseconds, in the order they were made."""

    samples_ms: list[float]
    warmup: int = 0
    label: str = ""
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.samples_ms:
            raise ValueError("a measurement needs at least one sample")

    @property
    def n(self) -> int:
        return len(self.samples_ms)

    @property
    def mean_ms(self) -> float:
        return float(np.mean(self.samples_ms))

    @property
    def std_ms(self) -> float:
        return float(np.std(self.samples_ms, ddof=1)) if self.n > 1 else 0.0

    @property
    def cv(self) -> float:
        return self.std_ms / self.mean_ms if self.mean_ms > 0 else 0.0

    def percentile(self, q: float) -> float:
        return float(np.percentile(self.samples_ms, q))

    @property
    def lag1(self) -> float:
        """Correlation between consecutive calls' log-latencies.

        Near 0: each call is independent of the last. Near 1: slow calls come in
        runs (thermal throttling, a busy GPU, garbage collection), which a
        constant or independent-jitter model would understate.
        """
        if self.n < 3:
            return 0.0
        z = np.log(np.maximum(np.asarray(self.samples_ms, dtype=float), 1e-6))
        a, b = z[:-1] - z[:-1].mean(), z[1:] - z[1:].mean()
        denom = math.sqrt(float(a @ a) * float(b @ b))
        return float(a @ b) / denom if denom > 0 else 0.0

    def fit(self, mean_ms: float | None = None) -> dict[str, str]:
        """Latency specs, as accepted by :func:`jetlag.latency.parse_model`.

        Args:
            mean_ms: Keep the measured shape (coefficient of variation and
                correlation) but move the mean here, to simulate a slower or faster
                model on the same hardware. Default: the measured mean.
        """
        mean, cv = (self.mean_ms if mean_ms is None else float(mean_ms)), self.cv
        rho = min(max(self.lag1, 0.0), 0.99)
        return {
            "lognormal": f"lognormal:mean={mean:.4g},cv={cv:.3g}",
            "ar1": f"ar1:mean={mean:.4g},cv={cv:.3g},rho={rho:.3g}",
        }

    def summary(self) -> str:
        p = {q: self.percentile(q) for q in (5, 50, 90, 99)}
        lines = [
            f"{self.label + ': ' if self.label else ''}{self.n} calls after {self.warmup} warm-up",
            f"  mean {self.mean_ms:.2f} ms   sd {self.std_ms:.2f} ms   cv {self.cv:.3f}",
            f"  p5 {p[5]:.2f}   p50 {p[50]:.2f}   p90 {p[90]:.2f}   p99 {p[99]:.2f}   "
            f"max {max(self.samples_ms):.2f} ms",
            f"  lag-1 autocorrelation (log) {self.lag1:.3f}",
        ]
        fits = self.fit()
        lines += ["  fitted models:", f"    {fits['lognormal']}", f"    {fits['ar1']}"]
        return "\n".join(lines)

    def save(self, path) -> Path:
        """Write the trace as CSV with a ``latency_ms`` column, readable by
        :func:`jetlag.latency.load_trace`."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        head = [f"# jetlag measure: {self.label or 'backend'}; {self.n} calls after "
                f"{self.warmup} warm-up"]
        head += [f"# {k}: {v}" for k, v in self.meta.items()]
        body = ["latency_ms"] + [f"{x:.4f}" for x in self.samples_ms]
        path.write_text("\n".join(head + body) + "\n", encoding="utf-8", newline="\n")
        return path


def measure(
    backend,
    *,
    env=None,
    observation=None,
    n: int = 200,
    warmup: int = 10,
    seed: int = 0,
    steps_between: int = 1,
    clock: Callable[[], float] = time.perf_counter,
    label: str = "",
) -> Measurement:
    """Time ``n`` calls of ``backend.predict`` after ``warmup`` untimed ones.

    Args:
        backend: Anything with ``predict(observation) -> chunk``.
        env: A :class:`~jetlag.sim.ChunkEnv`. Observations then come from a real
            episode: after each call the environment is stepped with the first
            ``steps_between`` actions of the returned chunk, and reset with the
            next seed when the episode ends. Preferred: some policies run
            faster on repeated or blank inputs.
        observation: A fixed observation, used for every call when ``env`` is
            not given.
        n: Timed calls.
        warmup: Untimed calls first (compilation, caches, GPU clocks).
        seed: First episode seed when ``env`` is given.
        steps_between: Environment steps between calls.
        clock: Seconds, monotonic. Replace it to test.
        label: Recorded in the summary and the trace header.
    """
    if n < 1 or warmup < 0 or steps_between < 1:
        raise ValueError("need n >= 1, warmup >= 0 and steps_between >= 1")
    if env is None and observation is None:
        raise ValueError("give env (preferred) or a fixed observation")
    if hasattr(backend, "reset"):
        backend.reset()

    episode = seed
    obs = env.reset(seed=episode) if env is not None else observation

    samples: list[float] = []
    for i in range(warmup + n):
        t0 = clock()
        chunk = np.asarray(backend.predict(obs))  # an array: device work has finished
        elapsed_ms = (clock() - t0) * 1000.0
        if i >= warmup:
            samples.append(elapsed_ms)
        if env is not None:
            for j in range(steps_between):
                obs, done, _ = env.step(chunk[min(j, len(chunk) - 1)])
                if done:
                    episode += 1
                    if hasattr(backend, "reset"):
                        backend.reset()
                    obs = env.reset(seed=episode)
                    break
    meta = {"rate_hz": getattr(backend, "rate_hz", getattr(env, "rate_hz", "")),
            "horizon": getattr(backend, "horizon", "")}
    return Measurement(samples, warmup=warmup, label=label,
                       meta={k: v for k, v in meta.items() if v != ""})


def _load_backend(spec: str):
    import importlib  # noqa: PLC0415

    module_name, _, attr = spec.partition(":")
    if not attr:
        raise ValueError(f"backend spec {spec!r} must look like 'module:attr'")
    obj: Any = importlib.import_module(module_name)
    for part in attr.split("."):
        obj = getattr(obj, part)
    return obj() if callable(obj) and not hasattr(obj, "predict") else obj


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="jetlag measure",
        description="Time a policy's predict() on this machine and save a latency trace.")
    ap.add_argument("--preset", default="mock", choices=PRESETS,
                    help="environment (and default policy): " + ", ".join(PRESETS))
    ap.add_argument("--backend", default=None, metavar="MODULE:ATTR",
                    help="your policy instead of the preset's: a Backend, or a "
                         "callable returning one")
    ap.add_argument("--policy", default=None, help="checkpoint for the aloha/pusht/libero presets")
    ap.add_argument("--device", default=None)
    ap.add_argument("--n", type=int, default=200, help="timed calls (default 200)")
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps-between", type=int, default=1,
                    help="environment steps between calls (default 1)")
    ap.add_argument("--out", default=None, help="write the trace here (CSV)")
    ap.add_argument("--plot", default=None, metavar="IMAGE",
                    help="draw the distribution and call order here (needs matplotlib)")
    args = ap.parse_args(argv)

    from .presets import preset  # noqa: PLC0415

    built = preset(args.preset, policy=args.policy, device=args.device, verbose=False)
    backend = _load_backend(args.backend) if args.backend else built.backend_for(args.seed)
    label = args.backend or f"{args.preset} preset"
    result = measure(backend, env=built.env, n=args.n, warmup=args.warmup, seed=args.seed,
                     steps_between=args.steps_between, label=label)
    if args.device:
        result.meta["device"] = args.device
    print(result.summary())
    if args.out:
        path = result.save(args.out)
        print(f"\ntrace: {path}\n  use: jetlag tune --preset {args.preset} "
              f"--target-trace {path} --trace-mode block")
    if args.plot:
        from .plot import latency as plot_latency  # noqa: PLC0415

        plot_latency(result, args.plot)
        print(f"graph: {args.plot}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
